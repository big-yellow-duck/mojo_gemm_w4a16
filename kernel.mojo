from std.gpu import WARP_SIZE, barrier, block_idx, lane_id, thread_idx, warp_id
from std.gpu.memory import AddressSpace
from std.memory import bitcast, stack_allocation
from std.sys import llvm_intrinsic
from std.sys.info import simd_width_of
from std.utils import IndexList

from linalg.structuring import SMemArray
from layout import TensorLayout, TileTensor

from common import (
    AB,
    ASSUME_EVEN_N,
    ASSUME_EVEN_K,
    ASSUME_EVEN_MN,
    BK,
    BM,
    BN,
    BLOCK_SWIZZLE_SCALE,
    CD,
    DECODE_BLOCK_K,
    COMPUTE_WARPS,
    DECODE_THREADS,
    DEQUANT_B_IN_BF16,
    DECODE_M_ROWS,
    GROUP_SIZE,
    GROUP_SIZE_M,
    LOAD_B_BY_QPACK,
    MMA_K,
    MMA_M,
    MMA_N,
    NUM_STAGES,
    PRODUCTION_TOTAL_WARPS,
    QPACK_K_VECTOR_WIDTH,
    RING_PRODUCER_WARPS,
    RING_STARTUP_ALL_WARPS,
    SCALE_AFTER_GROUP,
    SMEM_PAD,
    USE_FP16,
    USE_QZEROS,
    USE_KPACKED_DOT2,
    USE_LDS_SWIZZLE,
    USE_RING_BONLY_SYNC_KERNEL,
    USE_WMMA16_KERNEL,
    WARPS_M,
    WARPS_N,
    ZERO_OFFSET,
    ZP_BIAS,
    dtype_acc,
    dtype_in,
    dtype_out,
    dtype_q,
)
from ring_buffer import (
    increment_counter_if_first_lane,
    stage_ptr,
    wait_for_counter,
    wait_for_ring_stage_stores,
)


comptime W4_PACK = 8
comptime W4_KPACK_COLS = 4
comptime W4_SIMD = min(W4_PACK, simd_width_of[dtype_in]())
comptime SMEM_VECTOR_WIDTH = simd_width_of[dtype_in]()


@always_inline
def wmma(
    a: SIMD[dtype_in, MMA_K],
    b: SIMD[dtype_in, MMA_K],
    c: SIMD[dtype_acc, CD],
) -> SIMD[dtype_acc, CD]:
    comptime if USE_FP16:
        return llvm_intrinsic[
            "llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16",
            SIMD[dtype_acc, CD],
        ](a, b, c)
    var ai = bitcast[DType.int16](a)
    var bi = bitcast[DType.int16](b)
    return llvm_intrinsic[
        "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16",
        SIMD[dtype_acc, CD],
    ](ai, bi, c)


@always_inline
def fdot2_bf16(
    a: SIMD[dtype_in, 2],
    b: SIMD[dtype_in, 2],
    c: Float32,
) -> Float32:
    comptime if USE_FP16:
        return (
            c
            + a[0].cast[dtype_acc]() * b[0].cast[dtype_acc]()
            + a[1].cast[dtype_acc]() * b[1].cast[dtype_acc]()
        )
    return llvm_intrinsic[
        "llvm.amdgcn.fdot2.f32.bf16",
        Float32,
    ](a, b, c, False)


@always_inline
def block_swizzle(
    block_idx: IndexList[2, ...], grid_dim: type_of(block_idx)
) -> type_of(block_idx):
    comptime if GROUP_SIZE_M > 0:
        return _grouped_m_swizzle[GROUP_SIZE_M](block_idx, grid_dim)
    comptime if BLOCK_SWIZZLE_SCALE > 0:
        return _block_swizzle_by_scale[BLOCK_SWIZZLE_SCALE](block_idx, grid_dim)
    return block_idx


@always_inline
def _grouped_m_swizzle[
    group_size_m: Int
](block_idx: IndexList[2, ...], grid_dim: type_of(block_idx)) -> type_of(
    block_idx
):
    var num_pid_m = Int(grid_dim.data[1])
    var num_pid_n = Int(grid_dim.data[0])
    var pid = Int(block_idx.data[1]) * num_pid_n + Int(block_idx.data[0])
    var pids_per_group = group_size_m * num_pid_n
    var group_id = pid // pids_per_group
    var first_pid_m = group_id * group_size_m
    var rem_m = num_pid_m - first_pid_m
    var actual_group_size_m = rem_m if rem_m < group_size_m else group_size_m
    var pid_in_group = pid % pids_per_group
    var pid_m = first_pid_m + (pid_in_group % actual_group_size_m)
    var pid_n = pid_in_group // actual_group_size_m
    return {pid_n, pid_m}


@always_inline
def _block_swizzle_by_scale[
    scale0: Int
](block_idx: IndexList[2, ...], grid_dim: type_of(block_idx)) -> type_of(
    block_idx
):
    var scale = Scalar[block_idx.element_type](scale0)
    var num_partitions = 1 << Int(scale)
    while (
        grid_dim.data[0] & Scalar[block_idx.element_type](num_partitions - 1)
    ) and scale > 0:
        scale -= 1
        num_partitions = 1 << Int(scale)

    var bx = block_idx.data[0] >> scale
    var by = (block_idx.data[1] << scale) + (
        block_idx.data[0]
        & Scalar[block_idx.element_type]((1 << Int(scale)) - 1)
    )
    bx = bx + by // grid_dim.data[1] * (grid_dim.data[0] >> scale)
    by = by % grid_dim.data[1]
    return {Int(bx), Int(by)}


@always_inline
def a_smem_col(row: Int, col: Int) -> Int:
    comptime if USE_LDS_SWIZZLE:
        var chunk = col // AB
        var lane = col % AB
        return (chunk ^ (row & 1)) * AB + lane
    return col


@always_inline
def b_smem_col(row: Int, col: Int) -> Int:
    comptime if USE_LDS_SWIZZLE:
        var chunk = col // AB
        var lane = col % AB
        return (chunk ^ (row & 1)) * AB + lane
    return col


@always_inline
def load_a_smem_tile[
    BR: Int,
    block_k: Int,
    loader_warps: Int,
    al: TensorLayout,
](
    smem: UnsafePointer[
        Scalar[dtype_in], MutAnyOrigin, address_space=AddressSpace.SHARED
    ],
    a: TileTensor[dtype_in, al, ImmutAnyOrigin],
    block_row_offset: Int,
    k_offset: Int,
    max_rows: Int,
    max_k: Int,
    tid: Int,
):
    comptime assert a.flat_rank == 2
    comptime VW = (
        min(block_k, AB) if USE_LDS_SWIZZLE else min(block_k, SMEM_VECTOR_WIDTH)
    )
    comptime TV = (BR * block_k) // VW
    comptime VPT = (TV + loader_warps * WARP_SIZE - 1) // (
        loader_warps * WARP_SIZE
    )
    comptime SS = block_k + SMEM_PAD

    comptime for i in range(VPT):
        var vec_idx = i * (loader_warps * WARP_SIZE) + tid
        if vec_idx < TV:
            var elem_idx = vec_idx * VW
            var row = elem_idx // block_k
            var col = elem_idx % block_k
            var global_row = block_row_offset + row
            var vec = SIMD[dtype_in, VW](0)
            if global_row < max_rows:
                comptime if ASSUME_EVEN_K:
                    vec = a.load_linear[width=VW](
                        IndexList[2](elems=(global_row, k_offset + col))
                    )
                else:
                    var in_bounds = k_offset + col + VW <= max_k
                    if in_bounds:
                        vec = a.load_linear[width=VW](
                            IndexList[2](elems=(global_row, k_offset + col))
                        )
                    else:
                        comptime for v in range(VW):
                            var global_k = k_offset + col + v
                            if global_k < max_k:
                                vec[v] = a[global_row, global_k]
            smem.store(row * SS + a_smem_col(row, col), vec)


@always_inline
def _dequant_w4[
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    q_origin: Origin,
    z_origin: Origin,
    s_origin: Origin,
](
    qweight: TileTensor[dtype_q, ql, q_origin],
    qzeros: TileTensor[dtype_q, zl, z_origin],
    scales: TileTensor[dtype_in, sl, s_origin],
    global_k: Int,
    global_n: Int,
) -> Scalar[dtype_in]:
    comptime assert qweight.flat_rank == 2
    comptime assert qzeros.flat_rank == 2
    comptime assert scales.flat_rank == 2
    var packed = qweight[global_k, global_n // 8]
    var shift = Int32((global_n & 7) * 4)
    var nibble = (packed >> shift) & Scalar[dtype_q](0xF)
    var zero = Float32(ZP_BIAS)
    comptime if USE_QZEROS:
        var zpacked = qzeros[global_k // GROUP_SIZE, global_n // 8]
        var znibble = (zpacked >> shift) & Scalar[dtype_q](0xF)
        zero = znibble.cast[dtype_acc]() + Float32(ZERO_OFFSET)
    var signed_w = nibble.cast[dtype_acc]() - zero
    var scale = scales[global_k // GROUP_SIZE, global_n].cast[dtype_acc]()
    return Scalar[dtype_in](signed_w * scale)


@always_inline
def _fill_qpack_values[
    KQ: Int,
    QV: Int,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    q_origin: Origin,
    z_origin: Origin,
    s_origin: Origin,
](
    mut values_by_k: InlineArray[SIMD[dtype_in, QV], KQ],
    qweight: TileTensor[dtype_q, ql, q_origin],
    qzeros: TileTensor[dtype_q, zl, z_origin],
    scales: TileTensor[dtype_in, sl, s_origin],
    global_k: Int,
    global_n_base: Int,
    group: Int,
    shifts: SIMD[dtype_q, QV],
    scale_vec: SIMD[dtype_in, QV],
    kv: Int,
):
    comptime assert qweight.flat_rank == 2
    comptime assert qzeros.flat_rank == 2
    comptime assert scales.flat_rank == 2
    var packed = rebind[Scalar[dtype_q]](
        qweight[global_k, global_n_base // W4_PACK]
    )
    var packed_vec = SIMD[dtype_q, QV](packed)
    var nibbles = (packed_vec >> shifts) & SIMD[dtype_q, QV](0xF)
    var zero_acc = SIMD[dtype_acc, QV](Float32(ZP_BIAS))
    comptime if USE_QZEROS:
        var zpacked = rebind[Scalar[dtype_q]](
            qzeros[group, global_n_base // W4_PACK]
        )
        var znibbles = (SIMD[dtype_q, QV](zpacked) >> shifts) & SIMD[
            dtype_q, QV
        ](0xF)
        zero_acc = znibbles.cast[dtype_acc]() + SIMD[dtype_acc, QV](
            Float32(ZERO_OFFSET)
        )
    comptime if SCALE_AFTER_GROUP:
        values_by_k[kv] = (nibbles.cast[dtype_acc]() - zero_acc).cast[
            dtype_in
        ]()
    elif DEQUANT_B_IN_BF16:
        var signed_w = (nibbles.cast[dtype_acc]() - zero_acc).cast[dtype_in]()
        values_by_k[kv] = signed_w * scale_vec
    else:
        var signed_w = nibbles.cast[dtype_acc]() - zero_acc
        values_by_k[kv] = (signed_w * scale_vec.cast[dtype_acc]()).cast[
            dtype_in
        ]()


@always_inline
def _fill_qpack_tail_values[
    KQ: Int,
    QV: Int,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    q_origin: Origin,
    z_origin: Origin,
    s_origin: Origin,
](
    mut values_by_k: InlineArray[SIMD[dtype_in, QV], KQ],
    qweight: TileTensor[dtype_q, ql, q_origin],
    qzeros: TileTensor[dtype_q, zl, z_origin],
    scales: TileTensor[dtype_in, sl, s_origin],
    global_k: Int,
    global_n_base: Int,
    max_n: Int,
    group: Int,
    kv: Int,
):
    comptime assert qweight.flat_rank == 2
    comptime assert qzeros.flat_rank == 2
    comptime assert scales.flat_rank == 2
    var packed = rebind[Scalar[dtype_q]](
        qweight[global_k, global_n_base // W4_PACK]
    )
    comptime for v in range(QV):
        var global_n = global_n_base + v
        if global_n < max_n:
            var shift = Int32((global_n & 7) * 4)
            var nibble = (packed >> shift) & Scalar[dtype_q](0xF)
            var zero = Float32(ZP_BIAS)
            comptime if USE_QZEROS:
                var zpacked = rebind[Scalar[dtype_q]](
                    qzeros[group, global_n // W4_PACK]
                )
                var znibble = (zpacked >> shift) & Scalar[dtype_q](0xF)
                zero = znibble.cast[dtype_acc]() + Float32(ZERO_OFFSET)
            comptime if SCALE_AFTER_GROUP:
                values_by_k[kv][v] = Scalar[dtype_in](
                    nibble.cast[dtype_acc]() - zero
                )
            elif DEQUANT_B_IN_BF16:
                var signed_w = Scalar[dtype_in](nibble.cast[dtype_acc]() - zero)
                var scale = scales[group, global_n]
                values_by_k[kv][v] = signed_w * scale
            else:
                var signed_w = nibble.cast[dtype_acc]() - zero
                var scale = scales[group, global_n].cast[dtype_acc]()
                values_by_k[kv][v] = Scalar[dtype_in](signed_w * scale)


@always_inline
def load_b_dequant_smem_tile[
    BR: Int,
    block_k: Int,
    loader_warps: Int,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    q_origin: Origin,
    z_origin: Origin,
    s_origin: Origin,
](
    smem: UnsafePointer[
        Scalar[dtype_in], MutAnyOrigin, address_space=AddressSpace.SHARED
    ],
    qweight: TileTensor[dtype_q, ql, q_origin],
    qzeros: TileTensor[dtype_q, zl, z_origin],
    scales: TileTensor[dtype_in, sl, s_origin],
    block_n_offset: Int,
    k_offset: Int,
    max_n: Int,
    max_k: Int,
    tid: Int,
):
    comptime VW = min(block_k, 8)
    comptime TV = (BR * block_k) // VW
    comptime VPT = (TV + loader_warps * WARP_SIZE - 1) // (
        loader_warps * WARP_SIZE
    )
    comptime SS = block_k + SMEM_PAD

    comptime for i in range(VPT):
        var vec_idx = i * (loader_warps * WARP_SIZE) + tid
        if vec_idx < TV:
            var elem_idx = vec_idx * VW
            var row = elem_idx // block_k
            var col = elem_idx % block_k
            var global_n = block_n_offset + row
            var vec = SIMD[dtype_in, VW](0)
            comptime if ASSUME_EVEN_N:
                comptime for v in range(VW):
                    var global_k = k_offset + col + v
                    comptime if ASSUME_EVEN_K:
                        vec[v] = _dequant_w4[
                            ql, zl, sl, q_origin, z_origin, s_origin
                        ](qweight, qzeros, scales, global_k, global_n)
                    else:
                        if global_k < max_k:
                            vec[v] = _dequant_w4[
                                ql, zl, sl, q_origin, z_origin, s_origin
                            ](qweight, qzeros, scales, global_k, global_n)
            else:
                if global_n < max_n:
                    comptime for v in range(VW):
                        var global_k = k_offset + col + v
                        comptime if ASSUME_EVEN_K:
                            vec[v] = _dequant_w4[
                                ql, zl, sl, q_origin, z_origin, s_origin
                            ](qweight, qzeros, scales, global_k, global_n)
                        else:
                            if global_k < max_k:
                                vec[v] = _dequant_w4[
                                    ql, zl, sl, q_origin, z_origin, s_origin
                                ](qweight, qzeros, scales, global_k, global_n)
            smem.store(row * SS + b_smem_col(row, col), vec)


@always_inline
def load_b_dequant_smem_tile_qpack[
    BR: Int,
    block_k: Int,
    loader_warps: Int,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    q_origin: Origin,
    z_origin: Origin,
    s_origin: Origin,
](
    smem: UnsafePointer[
        Scalar[dtype_in], MutAnyOrigin, address_space=AddressSpace.SHARED
    ],
    qweight: TileTensor[dtype_q, ql, q_origin],
    qzeros: TileTensor[dtype_q, zl, z_origin],
    scales: TileTensor[dtype_in, sl, s_origin],
    block_n_offset: Int,
    k_offset: Int,
    max_n: Int,
    max_k: Int,
    tid: Int,
):
    comptime assert qweight.flat_rank == 2
    comptime assert qzeros.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert BR % W4_PACK == 0
    comptime QV = W4_SIMD
    comptime assert W4_PACK % QV == 0
    comptime assert QPACK_K_VECTOR_WIDTH > 0
    comptime MAX_QPACK_K_VECTOR_WIDTH = AB if USE_LDS_SWIZZLE else MMA_K
    comptime assert QPACK_K_VECTOR_WIDTH <= MAX_QPACK_K_VECTOR_WIDTH
    comptime KQ = min(block_k, QPACK_K_VECTOR_WIDTH)
    comptime assert block_k % KQ == 0
    comptime TV = (BR // QV) * (block_k // KQ)
    comptime VPT = (TV + loader_warps * WARP_SIZE - 1) // (
        loader_warps * WARP_SIZE
    )
    comptime SS = block_k + SMEM_PAD

    comptime for i in range(VPT):
        var elem_idx = i * (loader_warps * WARP_SIZE) + tid
        if elem_idx < TV:
            var k_chunks = block_k // KQ
            var pack_row = elem_idx // k_chunks
            var col = (elem_idx % k_chunks) * KQ
            var global_n_base = block_n_offset + pack_row * QV
            var values_by_k = InlineArray[SIMD[dtype_in, QV], KQ](
                fill=SIMD[dtype_in, QV](0)
            )
            comptime if ASSUME_EVEN_N:
                var shifts = SIMD[dtype_q, QV](0)
                comptime for v in range(QV):
                    shifts[v] = Scalar[dtype_q](((global_n_base + v) & 7) * 4)

                # block_k is constrained to stay inside one quantization group.
                var group = k_offset // GROUP_SIZE
                var scale_vec = SIMD[dtype_in, QV](0)
                comptime if not SCALE_AFTER_GROUP:
                    scale_vec = scales.load_linear[width=QV](
                        IndexList[2](elems=(group, global_n_base))
                    )
                comptime for kv in range(KQ):
                    var global_k = k_offset + col + kv
                    comptime if ASSUME_EVEN_K:
                        _fill_qpack_values[
                            KQ, QV, ql, zl, sl, q_origin, z_origin, s_origin
                        ](
                            values_by_k,
                            qweight,
                            qzeros,
                            scales,
                            global_k,
                            global_n_base,
                            group,
                            shifts,
                            scale_vec,
                            kv,
                        )
                    else:
                        if global_k < max_k:
                            _fill_qpack_values[
                                KQ, QV, ql, zl, sl, q_origin, z_origin, s_origin
                            ](
                                values_by_k,
                                qweight,
                                qzeros,
                                scales,
                                global_k,
                                global_n_base,
                                group,
                                shifts,
                                scale_vec,
                                kv,
                            )
            else:
                if global_n_base < max_n:
                    var shifts = SIMD[dtype_q, QV](0)
                    comptime for v in range(QV):
                        shifts[v] = Scalar[dtype_q](
                            ((global_n_base + v) & 7) * 4
                        )

                    # block_k is constrained to stay inside one quantization group.
                    var group = k_offset // GROUP_SIZE
                    if global_n_base + QV <= max_n:
                        var scale_vec = SIMD[dtype_in, QV](0)
                        comptime if not SCALE_AFTER_GROUP:
                            scale_vec = scales.load_linear[width=QV](
                                IndexList[2](elems=(group, global_n_base))
                            )
                        comptime for kv in range(KQ):
                            var global_k = k_offset + col + kv
                            comptime if ASSUME_EVEN_K:
                                _fill_qpack_values[
                                    KQ,
                                    QV,
                                    ql,
                                    zl,
                                    sl,
                                    q_origin,
                                    z_origin,
                                    s_origin,
                                ](
                                    values_by_k,
                                    qweight,
                                    qzeros,
                                    scales,
                                    global_k,
                                    global_n_base,
                                    group,
                                    shifts,
                                    scale_vec,
                                    kv,
                                )
                            else:
                                if global_k < max_k:
                                    _fill_qpack_values[
                                        KQ,
                                        QV,
                                        ql,
                                        zl,
                                        sl,
                                        q_origin,
                                        z_origin,
                                        s_origin,
                                    ](
                                        values_by_k,
                                        qweight,
                                        qzeros,
                                        scales,
                                        global_k,
                                        global_n_base,
                                        group,
                                        shifts,
                                        scale_vec,
                                        kv,
                                    )
                    else:
                        comptime for kv in range(KQ):
                            var global_k = k_offset + col + kv
                            comptime if ASSUME_EVEN_K:
                                _fill_qpack_tail_values[
                                    KQ,
                                    QV,
                                    ql,
                                    zl,
                                    sl,
                                    q_origin,
                                    z_origin,
                                    s_origin,
                                ](
                                    values_by_k,
                                    qweight,
                                    qzeros,
                                    scales,
                                    global_k,
                                    global_n_base,
                                    max_n,
                                    group,
                                    kv,
                                )
                            else:
                                if global_k < max_k:
                                    _fill_qpack_tail_values[
                                        KQ,
                                        QV,
                                        ql,
                                        zl,
                                        sl,
                                        q_origin,
                                        z_origin,
                                        s_origin,
                                    ](
                                        values_by_k,
                                        qweight,
                                        qzeros,
                                        scales,
                                        global_k,
                                        global_n_base,
                                        max_n,
                                        group,
                                        kv,
                                    )
            comptime for v in range(QV):
                var values = SIMD[dtype_in, KQ](0)
                comptime for kv in range(KQ):
                    values[kv] = values_by_k[kv][v]
                smem.store(
                    (pack_row * QV + v) * SS
                    + b_smem_col(pack_row * QV + v, col),
                    values,
                )


@always_inline
def compute_stage[
    block_k: Int,
    SS: Int,
    warp_tile_m: Int,
    warp_tile_n: Int,
    num_c_tiles: Int,
](
    mut c_acc: InlineArray[SIMD[dtype_acc, CD], num_c_tiles],
    a_smem: UnsafePointer[
        Scalar[dtype_in], MutAnyOrigin, address_space=AddressSpace.SHARED
    ],
    b_smem: UnsafePointer[
        Scalar[dtype_in], MutAnyOrigin, address_space=AddressSpace.SHARED
    ],
    warp_m_idx: Int,
    warp_n_idx: Int,
    lid: Int,
):
    var elem_lane = lid % 16

    comptime for k_inner in range(block_k // MMA_K):
        comptime k_base = k_inner * MMA_K

        var a_frag = InlineArray[SIMD[dtype_in, MMA_K], warp_tile_m](
            fill=SIMD[dtype_in, MMA_K](0)
        )
        comptime for wm in range(warp_tile_m):
            var a_src_row = warp_m_idx * warp_tile_m * 16 + wm * 16 + elem_lane
            var a_row = a_src_row * SS
            comptime if USE_LDS_SWIZZLE:
                var a_lo = bitcast[dtype_in](
                    a_smem.load[width=AB](a_row + a_smem_col(a_src_row, k_base))
                )
                var a_hi = bitcast[dtype_in](
                    a_smem.load[width=AB](
                        a_row + a_smem_col(a_src_row, k_base + AB)
                    )
                )
                comptime for v in range(AB):
                    a_frag[wm][v] = a_lo[v]
                    a_frag[wm][v + AB] = a_hi[v]
            else:
                a_frag[wm] = bitcast[dtype_in](
                    a_smem.load[width=MMA_K](a_row + k_base)
                )

        var b_frag = InlineArray[SIMD[dtype_in, MMA_K], warp_tile_n](
            fill=SIMD[dtype_in, MMA_K](0)
        )
        comptime for wn in range(warp_tile_n):
            var b_src_row = warp_n_idx * warp_tile_n * 16 + wn * 16 + elem_lane
            var b_row = b_src_row * SS
            comptime if USE_LDS_SWIZZLE:
                var b_lo = bitcast[dtype_in](
                    b_smem.load[width=AB](b_row + b_smem_col(b_src_row, k_base))
                )
                var b_hi = bitcast[dtype_in](
                    b_smem.load[width=AB](
                        b_row + b_smem_col(b_src_row, k_base + AB)
                    )
                )
                comptime for v in range(AB):
                    b_frag[wn][v] = b_lo[v]
                    b_frag[wn][v + AB] = b_hi[v]
            else:
                b_frag[wn] = bitcast[dtype_in](
                    b_smem.load[width=MMA_K](b_row + k_base)
                )

        comptime for wm in range(warp_tile_m):
            comptime for wn in range(warp_tile_n):
                var c_idx = wm * warp_tile_n + wn
                c_acc[c_idx] = wmma(a_frag[wm], b_frag[wn], c_acc[c_idx])


@always_inline
def compute_stage_direct_a[
    block_k: Int,
    SS: Int,
    warp_tile_m: Int,
    warp_tile_n: Int,
    num_c_tiles: Int,
    al: TensorLayout,
    a_origin: Origin,
](
    mut c_acc: InlineArray[SIMD[dtype_acc, CD], num_c_tiles],
    a: TileTensor[dtype_in, al, a_origin],
    b_smem: UnsafePointer[
        Scalar[dtype_in], MutAnyOrigin, address_space=AddressSpace.SHARED
    ],
    block_m_offset: Int,
    k_offset: Int,
    max_m: Int,
    max_k: Int,
    warp_m_idx: Int,
    warp_n_idx: Int,
    lid: Int,
):
    comptime assert a.flat_rank == 2
    var elem_lane = lid % 16

    comptime for k_inner in range(block_k // MMA_K):
        comptime k_base = k_inner * MMA_K

        var a_frag = InlineArray[SIMD[dtype_in, MMA_K], warp_tile_m](
            fill=SIMD[dtype_in, MMA_K](0)
        )
        comptime for wm in range(warp_tile_m):
            var global_m = (
                block_m_offset
                + warp_m_idx * warp_tile_m * 16
                + wm * 16
                + elem_lane
            )
            if global_m < max_m:
                comptime if ASSUME_EVEN_K:
                    a_frag[wm] = bitcast[dtype_in](
                        a.load_linear[width=MMA_K](
                            IndexList[2](elems=(global_m, k_offset + k_base))
                        )
                    )
                else:
                    if k_offset + k_base + MMA_K <= max_k:
                        a_frag[wm] = bitcast[dtype_in](
                            a.load_linear[width=MMA_K](
                                IndexList[2](
                                    elems=(global_m, k_offset + k_base)
                                )
                            )
                        )
                    else:
                        var a_vec = SIMD[dtype_in, MMA_K](0)
                        comptime for v in range(MMA_K):
                            var global_k = k_offset + k_base + v
                            if global_k < max_k:
                                a_vec[v] = a[global_m, global_k]
                        a_frag[wm] = bitcast[dtype_in](a_vec)

        var b_frag = InlineArray[SIMD[dtype_in, MMA_K], warp_tile_n](
            fill=SIMD[dtype_in, MMA_K](0)
        )
        comptime for wn in range(warp_tile_n):
            var b_src_row = warp_n_idx * warp_tile_n * 16 + wn * 16 + elem_lane
            var b_row = b_src_row * SS
            comptime if USE_LDS_SWIZZLE:
                var b_lo = bitcast[dtype_in](
                    b_smem.load[width=AB](b_row + b_smem_col(b_src_row, k_base))
                )
                var b_hi = bitcast[dtype_in](
                    b_smem.load[width=AB](
                        b_row + b_smem_col(b_src_row, k_base + AB)
                    )
                )
                comptime for v in range(AB):
                    b_frag[wn][v] = b_lo[v]
                    b_frag[wn][v + AB] = b_hi[v]
            else:
                b_frag[wn] = bitcast[dtype_in](
                    b_smem.load[width=MMA_K](b_row + k_base)
                )

        comptime for wm in range(warp_tile_m):
            comptime for wn in range(warp_tile_n):
                var c_idx = wm * warp_tile_n + wn
                c_acc[c_idx] = wmma(a_frag[wm], b_frag[wn], c_acc[c_idx])


@always_inline
def accumulate_scaled_group[
    sl: TensorLayout,
    warp_tile_m: Int,
    warp_tile_n: Int,
    num_c_tiles: Int,
    s_origin: Origin,
](
    mut c_acc: InlineArray[SIMD[dtype_acc, CD], num_c_tiles],
    mut group_acc: InlineArray[SIMD[dtype_acc, CD], num_c_tiles],
    scales: TileTensor[dtype_in, sl, s_origin],
    block_n_offset: Int,
    group_id: Int,
    warp_n_idx: Int,
    lane_col: Int,
    n: Int,
):
    comptime assert scales.flat_rank == 2
    comptime for wn in range(warp_tile_n):
        var global_col = (
            block_n_offset + warp_n_idx * warp_tile_n * 16 + wn * 16 + lane_col
        )
        var scale = Scalar[dtype_acc](0)
        if global_col < n:
            scale = scales[group_id, global_col].cast[dtype_acc]()
        comptime for wm in range(warp_tile_m):
            var c_idx = wm * warp_tile_n + wn
            c_acc[c_idx] += group_acc[c_idx] * scale
            group_acc[c_idx] = SIMD[dtype_acc, CD](0)


@always_inline
def store_accum[
    cl: TensorLayout,
    warp_tile_m: Int,
    warp_tile_n: Int,
    num_c_tiles: Int,
](
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    c_acc: InlineArray[SIMD[dtype_acc, CD], num_c_tiles],
    block_m_offset: Int,
    block_n_offset: Int,
    warp_m_idx: Int,
    warp_n_idx: Int,
    lane_row_offset: Int,
    lane_col: Int,
    m: Int,
    n: Int,
):
    comptime assert c.flat_rank == 2
    comptime for wm in range(warp_tile_m):
        comptime for wn in range(warp_tile_n):
            var c_idx = wm * warp_tile_n + wn
            comptime for v in range(CD):
                var global_row = (
                    block_m_offset
                    + warp_m_idx * warp_tile_m * 16
                    + wm * 16
                    + v * 2
                    + lane_row_offset
                )
                var global_col = (
                    block_n_offset
                    + warp_n_idx * warp_tile_n * 16
                    + wn * 16
                    + lane_col
                )
                comptime if ASSUME_EVEN_MN:
                    c[global_row, global_col] = c_acc[c_idx][v].cast[
                        dtype_out
                    ]()
                elif ASSUME_EVEN_N:
                    if global_row < m:
                        c[global_row, global_col] = c_acc[c_idx][v].cast[
                            dtype_out
                        ]()
                else:
                    if global_row < m and global_col < n:
                        c[global_row, global_col] = c_acc[c_idx][v].cast[
                            dtype_out
                        ]()


@always_inline
def store_accum_partial[
    pl: TensorLayout,
    warp_tile_m: Int,
    warp_tile_n: Int,
    num_c_tiles: Int,
](
    partial: TileTensor[mut=True, dtype_acc, pl, MutAnyOrigin],
    c_acc: InlineArray[SIMD[dtype_acc, CD], num_c_tiles],
    split: Int,
    block_m_offset: Int,
    block_n_offset: Int,
    warp_m_idx: Int,
    warp_n_idx: Int,
    lane_row_offset: Int,
    lane_col: Int,
    m: Int,
    n: Int,
):
    comptime assert partial.flat_rank == 3
    comptime for wm in range(warp_tile_m):
        comptime for wn in range(warp_tile_n):
            var c_idx = wm * warp_tile_n + wn
            comptime for v in range(CD):
                var global_row = (
                    block_m_offset
                    + warp_m_idx * warp_tile_m * 16
                    + wm * 16
                    + v * 2
                    + lane_row_offset
                )
                var global_col = (
                    block_n_offset
                    + warp_n_idx * warp_tile_n * 16
                    + wn * 16
                    + lane_col
                )
                comptime if ASSUME_EVEN_MN:
                    partial[split, global_row, global_col] = c_acc[c_idx][v]
                elif ASSUME_EVEN_N:
                    if global_row < m:
                        partial[split, global_row, global_col] = c_acc[c_idx][v]
                else:
                    if global_row < m and global_col < n:
                        partial[split, global_row, global_col] = c_acc[c_idx][v]


def gemm_w4a16_decode_kernel[
    al: TensorLayout,
    ql: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
](
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutAnyOrigin],
    qweight: TileTensor[dtype_q, ql, ImmutAnyOrigin],
    scales: TileTensor[dtype_in, sl, ImmutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert a.flat_rank == 2
    comptime assert qweight.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert c.flat_rank == 2
    comptime assert GROUP_SIZE % 2 == 0

    var row = Int(block_idx.y)
    var packed_n = Int(block_idx.x) * DECODE_THREADS + Int(thread_idx.x)
    var col_base = packed_n * W4_PACK
    if row >= m or col_base >= n:
        return

    var shifts = SIMD[dtype_q, W4_PACK](0)
    comptime for v in range(W4_PACK):
        shifts[v] = Scalar[dtype_q](v * 4)

    var acc = SIMD[dtype_acc, W4_PACK](0)
    var group_count = k // GROUP_SIZE
    for group in range(group_count):
        var group_acc = SIMD[dtype_acc, W4_PACK](0)
        var group_k = group * GROUP_SIZE
        comptime for local_k in range(0, GROUP_SIZE, 2):
            var global_k = group_k + local_k
            var packed0 = rebind[Scalar[dtype_q]](qweight[global_k, packed_n])
            var packed1 = rebind[Scalar[dtype_q]](
                qweight[global_k + 1, packed_n]
            )
            var nibbles0 = (SIMD[dtype_q, W4_PACK](packed0) >> shifts) & SIMD[
                dtype_q, W4_PACK
            ](0xF)
            var nibbles1 = (SIMD[dtype_q, W4_PACK](packed1) >> shifts) & SIMD[
                dtype_q, W4_PACK
            ](0xF)
            var w0 = nibbles0.cast[dtype_acc]() - SIMD[dtype_acc, W4_PACK](
                Float32(ZP_BIAS)
            )
            var w1 = nibbles1.cast[dtype_acc]() - SIMD[dtype_acc, W4_PACK](
                Float32(ZP_BIAS)
            )
            var a0 = a[row, global_k].cast[dtype_acc]()
            var a1 = a[row, global_k + 1].cast[dtype_acc]()
            group_acc += w0 * a0 + w1 * a1
        var scale_vec = scales.load_linear[width=W4_PACK](
            IndexList[2](elems=(group, col_base))
        )
        acc += group_acc * scale_vec.cast[dtype_acc]()
    var out_vec = acc.cast[dtype_out]()
    comptime for v in range(W4_PACK):
        c[row, col_base + v] = out_vec[v]


def gemm_w4a16_decode_splitk_kernel[
    al: TensorLayout,
    ql: TensorLayout,
    sl: TensorLayout,
    pl: TensorLayout,
](
    partial: TileTensor[mut=True, dtype_acc, pl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutAnyOrigin],
    qweight: TileTensor[dtype_q, ql, ImmutAnyOrigin],
    scales: TileTensor[dtype_in, sl, ImmutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert partial.flat_rank == 3
    comptime assert a.flat_rank == 2
    comptime assert qweight.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert GROUP_SIZE % 2 == 0
    comptime assert DECODE_BLOCK_K % 2 == 0

    var split = Int(block_idx.z)
    var row_base = Int(block_idx.y) * DECODE_M_ROWS
    var packed_n = Int(block_idx.x) * DECODE_THREADS + Int(thread_idx.x)
    var col_base = packed_n * W4_PACK
    if row_base >= m or col_base >= n:
        return

    var k_begin = split * DECODE_BLOCK_K
    if k_begin >= k:
        return
    var k_end = k_begin + DECODE_BLOCK_K
    if k_end > k:
        k_end = k

    var shifts = SIMD[dtype_q, W4_PACK](0)
    comptime for v in range(W4_PACK):
        shifts[v] = Scalar[dtype_q](v * 4)

    var acc_by_m = InlineArray[SIMD[dtype_acc, W4_PACK], DECODE_M_ROWS](
        fill=SIMD[dtype_acc, W4_PACK](0)
    )
    var first_group = k_begin // GROUP_SIZE
    var last_group = (k_end + GROUP_SIZE - 1) // GROUP_SIZE
    for group in range(first_group, last_group):
        var group_start = group * GROUP_SIZE
        if group_start < k_begin:
            group_start = k_begin
        var group_end = (group + 1) * GROUP_SIZE
        if group_end > k_end:
            group_end = k_end

        var group_acc_by_m = InlineArray[
            SIMD[dtype_acc, W4_PACK], DECODE_M_ROWS
        ](fill=SIMD[dtype_acc, W4_PACK](0))
        for kk in range(group_start, group_end, 2):
            var packed0 = rebind[Scalar[dtype_q]](qweight[kk, packed_n])
            var packed1 = rebind[Scalar[dtype_q]](qweight[kk + 1, packed_n])
            var nibbles0 = (SIMD[dtype_q, W4_PACK](packed0) >> shifts) & SIMD[
                dtype_q, W4_PACK
            ](0xF)
            var nibbles1 = (SIMD[dtype_q, W4_PACK](packed1) >> shifts) & SIMD[
                dtype_q, W4_PACK
            ](0xF)
            var w0 = nibbles0.cast[dtype_acc]() - SIMD[dtype_acc, W4_PACK](
                Float32(ZP_BIAS)
            )
            var w1 = nibbles1.cast[dtype_acc]() - SIMD[dtype_acc, W4_PACK](
                Float32(ZP_BIAS)
            )
            comptime for mr in range(DECODE_M_ROWS):
                var row = row_base + mr
                if row < m:
                    var a0 = a[row, kk].cast[dtype_acc]()
                    var a1 = a[row, kk + 1].cast[dtype_acc]()
                    group_acc_by_m[mr] += w0 * a0 + w1 * a1

        var scale_vec = scales.load_linear[width=W4_PACK](
            IndexList[2](elems=(group, col_base))
        )
        comptime for mr in range(DECODE_M_ROWS):
            acc_by_m[mr] += group_acc_by_m[mr] * scale_vec.cast[dtype_acc]()

    comptime for mr in range(DECODE_M_ROWS):
        var row = row_base + mr
        if row < m:
            comptime for v in range(W4_PACK):
                partial[split, row, col_base + v] = acc_by_m[mr][v]


def gemm_w4a16_decode_reduce_kernel[
    pl: TensorLayout,
    cl: TensorLayout,
](
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    partial: TileTensor[dtype_acc, pl, ImmutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert partial.flat_rank == 3
    comptime assert c.flat_rank == 2

    var row_base = Int(block_idx.y) * DECODE_M_ROWS
    var packed_n = Int(block_idx.x) * DECODE_THREADS + Int(thread_idx.x)
    var col_base = packed_n * W4_PACK
    if row_base >= m or col_base >= n:
        return

    var split_count = (k + DECODE_BLOCK_K - 1) // DECODE_BLOCK_K
    comptime for mr in range(DECODE_M_ROWS):
        var row = row_base + mr
        if row < m:
            var acc = SIMD[dtype_acc, W4_PACK](0)
            for split in range(split_count):
                comptime for v in range(W4_PACK):
                    acc[v] += partial[split, row, col_base + v]

            var out_vec = acc.cast[dtype_out]()
            comptime for v in range(W4_PACK):
                c[row, col_base + v] = out_vec[v]


def gemm_w4a16_decode_kpacked_splitk_kernel[
    al: TensorLayout,
    qkl: TensorLayout,
    sl: TensorLayout,
    pl: TensorLayout,
](
    partial: TileTensor[mut=True, dtype_acc, pl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutAnyOrigin],
    qweight_kpacked: TileTensor[dtype_q, qkl, ImmutAnyOrigin],
    scales: TileTensor[dtype_in, sl, ImmutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert partial.flat_rank == 3
    comptime assert a.flat_rank == 2
    comptime assert qweight_kpacked.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert DECODE_BLOCK_K % 8 == 0

    var split = Int(block_idx.z)
    var row_base = Int(block_idx.y) * DECODE_M_ROWS
    var col_base = (
        Int(block_idx.x) * DECODE_THREADS + Int(thread_idx.x)
    ) * W4_KPACK_COLS
    if row_base >= m or col_base >= n:
        return

    var k_begin = split * DECODE_BLOCK_K
    if k_begin >= k:
        return
    var k_end = k_begin + DECODE_BLOCK_K
    if k_end > k:
        k_end = k

    var acc_by_m = InlineArray[SIMD[dtype_acc, W4_KPACK_COLS], DECODE_M_ROWS](
        fill=SIMD[dtype_acc, W4_KPACK_COLS](0)
    )
    var first_group = k_begin // GROUP_SIZE
    var last_group = (k_end + GROUP_SIZE - 1) // GROUP_SIZE
    for group in range(first_group, last_group):
        var group_start = group * GROUP_SIZE
        if group_start < k_begin:
            group_start = k_begin
        var group_end = (group + 1) * GROUP_SIZE
        if group_end > k_end:
            group_end = k_end

        var group_acc_by_m = InlineArray[
            SIMD[dtype_acc, W4_KPACK_COLS], DECODE_M_ROWS
        ](fill=SIMD[dtype_acc, W4_KPACK_COLS](0))
        for kk in range(group_start, group_end, W4_PACK):
            var qvec = qweight_kpacked.load_linear[width=W4_KPACK_COLS](
                IndexList[2](elems=(kk // W4_PACK, col_base))
            )
            comptime if USE_KPACKED_DOT2:
                comptime ONE_BITS = 0x3C00 if USE_FP16 else 0x3F80
                var ones_pair = bitcast[dtype_in](
                    SIMD[DType.int16, 2](ONE_BITS)
                )
                comptime for mr in range(DECODE_M_ROWS):
                    var row = row_base + mr
                    if row < m:
                        var a_pairs = InlineArray[
                            SIMD[dtype_in, 2], W4_PACK // 2
                        ](fill=SIMD[dtype_in, 2](0))
                        var sum_a: Float32 = 0.0
                        comptime for pair_idx in range(W4_PACK // 2):
                            var a_pair = SIMD[dtype_in, 2](0)
                            a_pair[0] = rebind[Scalar[dtype_in]](
                                a[row, kk + pair_idx * 2]
                            )
                            a_pair[1] = rebind[Scalar[dtype_in]](
                                a[row, kk + pair_idx * 2 + 1]
                            )
                            a_pairs[pair_idx] = a_pair
                            sum_a = fdot2_bf16(a_pair, ones_pair, sum_a)

                        comptime for col in range(W4_KPACK_COLS):
                            var qword = qvec[col]
                            var partial_dot: Float32 = 0.0
                            comptime for pair_idx in range(W4_PACK // 2):
                                var qbits = SIMD[DType.int16, 2](0)
                                var q0 = (
                                    qword >> Scalar[dtype_q](pair_idx * 8)
                                ) & Scalar[dtype_q](0xF)
                                var q1 = (
                                    qword >> Scalar[dtype_q](pair_idx * 8 + 4)
                                ) & Scalar[dtype_q](0xF)
                                qbits[0] = q0.cast[DType.int16]() | Scalar[
                                    DType.int16
                                ](0x4300)
                                qbits[1] = q1.cast[DType.int16]() | Scalar[
                                    DType.int16
                                ](0x4300)
                                var q_pair = bitcast[dtype_in](qbits)
                                partial_dot = fdot2_bf16(
                                    a_pairs[pair_idx], q_pair, partial_dot
                                )
                            group_acc_by_m[mr][col] += partial_dot - (
                                Float32(128 + ZP_BIAS) * sum_a
                            )
            else:
                comptime for ki in range(W4_PACK):
                    var nibbles = (qvec >> Scalar[dtype_q](ki * 4)) & SIMD[
                        dtype_q, W4_KPACK_COLS
                    ](0xF)
                    var w = nibbles.cast[dtype_acc]() - SIMD[
                        dtype_acc, W4_KPACK_COLS
                    ](Float32(ZP_BIAS))
                    comptime for mr in range(DECODE_M_ROWS):
                        var row = row_base + mr
                        if row < m:
                            var av = a[row, kk + ki].cast[dtype_acc]()
                            group_acc_by_m[mr] += w * av

        var scale_vec = scales.load_linear[width=W4_KPACK_COLS](
            IndexList[2](elems=(group, col_base))
        )
        comptime for mr in range(DECODE_M_ROWS):
            acc_by_m[mr] += group_acc_by_m[mr] * scale_vec.cast[dtype_acc]()

    comptime for mr in range(DECODE_M_ROWS):
        var row = row_base + mr
        if row < m:
            comptime for v in range(W4_KPACK_COLS):
                partial[split, row, col_base + v] = acc_by_m[mr][v]


def gemm_w4a16_decode_kpacked_reduce_kernel[
    pl: TensorLayout,
    cl: TensorLayout,
](
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    partial: TileTensor[dtype_acc, pl, ImmutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert partial.flat_rank == 3
    comptime assert c.flat_rank == 2

    var row_base = Int(block_idx.y) * DECODE_M_ROWS
    var col_base = (
        Int(block_idx.x) * DECODE_THREADS + Int(thread_idx.x)
    ) * W4_KPACK_COLS
    if row_base >= m or col_base >= n:
        return

    var split_count = (k + DECODE_BLOCK_K - 1) // DECODE_BLOCK_K
    comptime for mr in range(DECODE_M_ROWS):
        var row = row_base + mr
        if row < m:
            var acc = SIMD[dtype_acc, W4_KPACK_COLS](0)
            for split in range(split_count):
                comptime for v in range(W4_KPACK_COLS):
                    acc[v] += partial[split, row, col_base + v]

            var out_vec = acc.cast[dtype_out]()
            comptime for v in range(W4_KPACK_COLS):
                c[row, col_base + v] = out_vec[v]


def gemm_w4a16_wmma16_splitk_kernel[
    al: TensorLayout,
    qkl: TensorLayout,
    sl: TensorLayout,
    pl: TensorLayout,
](
    partial: TileTensor[mut=True, dtype_acc, pl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutAnyOrigin],
    qweight_kpacked: TileTensor[dtype_q, qkl, ImmutAnyOrigin],
    scales: TileTensor[dtype_in, sl, ImmutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert partial.flat_rank == 3
    comptime assert a.flat_rank == 2
    comptime assert qweight_kpacked.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert DECODE_BLOCK_K % MMA_K == 0
    comptime assert GROUP_SIZE % MMA_K == 0

    var lane = Int(thread_idx.x)
    var lane_lo = lane & 15
    var lane_hi = lane >> 4
    var block_m_offset = Int(block_idx.y) * MMA_M
    var block_n_offset = Int(block_idx.x) * MMA_N
    var split = Int(block_idx.z)
    if block_m_offset >= m or block_n_offset >= n:
        return

    var k_begin = split * DECODE_BLOCK_K
    if k_begin >= k:
        return
    var k_end = k_begin + DECODE_BLOCK_K
    if k_end > k:
        k_end = k

    var b_lds = stack_allocation[
        MMA_K * MMA_N,
        dtype_in,
        address_space=AddressSpace.SHARED,
    ]()
    var c_acc = SIMD[dtype_acc, CD](0)

    for k_tile in range(k_begin, k_end, MMA_K):
        var actual_n = block_n_offset + lane_lo
        if actual_n < n:
            var qk_row = k_tile // W4_PACK + lane_hi
            var qa = rebind[Scalar[dtype_q]](qweight_kpacked[qk_row, actual_n])
            var group = k_tile // GROUP_SIZE
            var scale = scales[group, actual_n].cast[dtype_acc]()
            var k_base = lane_hi * W4_PACK
            comptime for ki in range(W4_PACK):
                var nibble = (qa >> Scalar[dtype_q](ki * 4)) & Scalar[dtype_q](
                    0xF
                )
                var b_val = (
                    nibble.cast[dtype_acc]()
                    - Scalar[dtype_acc](Float32(ZP_BIAS))
                ) * scale
                b_lds.store(
                    (k_base + ki) * MMA_N + lane_lo, b_val.cast[dtype_in]()
                )

        wait_for_ring_stage_stores()

        var a_frag = SIMD[dtype_in, MMA_K](0)
        var global_m = block_m_offset + lane_lo
        if global_m < m:
            var a_vec = a.load_linear[width=MMA_K](
                IndexList[2](elems=(global_m, k_tile))
            )
            a_frag = bitcast[dtype_in](a_vec)

        var b_frag = SIMD[dtype_in, MMA_K](0)
        comptime for i in range(MMA_K):
            var b_scalar = b_lds.load[width=1](i * MMA_N + lane_lo)
            b_frag[i] = bitcast[dtype_in](b_scalar)[0]

        c_acc = wmma(a_frag, b_frag, c_acc)
        wait_for_ring_stage_stores()

    var global_n = block_n_offset + lane_lo
    if global_n < n:
        comptime for i in range(CD):
            var global_m = block_m_offset + i * 2 + lane_hi
            if global_m < m:
                partial[split, global_m, global_n] = c_acc[i]


def gemm_w4a16_ring_bonly_kernel[
    al: TensorLayout,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
    a_origin: Origin,
    q_origin: Origin,
    z_origin: Origin,
    s_origin: Origin,
    block_m: Int = BM,
    block_n: Int = BN,
    block_k: Int = BK,
    num_stages: Int = NUM_STAGES,
](
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, a_origin],
    qweight: TileTensor[dtype_q, ql, q_origin],
    qzeros: TileTensor[dtype_q, zl, z_origin],
    scales: TileTensor[dtype_in, sl, s_origin],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert c.flat_rank == 2
    comptime assert a.flat_rank == 2
    comptime assert qweight.flat_rank == 2
    comptime assert qzeros.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert block_m % (WARPS_M * MMA_M) == 0
    comptime assert block_n % (WARPS_N * MMA_N) == 0
    comptime assert block_k % MMA_K == 0
    comptime assert block_k <= GROUP_SIZE
    comptime assert GROUP_SIZE % block_k == 0
    comptime assert num_stages > 0
    comptime SS = block_k + SMEM_PAD
    comptime B_STAGE_STRIDE = block_n * SS
    comptime warp_tile_m = block_m // WARPS_M // MMA_M
    comptime warp_tile_n = block_n // WARPS_N // MMA_N
    comptime num_c_tiles = warp_tile_m * warp_tile_n

    var grid_dim = IndexList[2](
        (n + block_n - 1) // block_n, (m + block_m - 1) // block_m
    )
    var block_xy = block_swizzle(
        IndexList[2](elems=(Int(block_idx.x), Int(block_idx.y))), grid_dim
    )
    var block_n_offset = Int(block_xy[0]) * block_n
    var block_m_offset = Int(block_xy[1]) * block_m
    var wid = Int(warp_id())
    var lid = Int(lane_id())
    var compute_wid = wid - RING_PRODUCER_WARPS

    var b_smem = stack_allocation[
        B_STAGE_STRIDE * num_stages,
        dtype_in,
        address_space=AddressSpace.SHARED,
    ]()
    var counters = SMemArray[Int32, num_stages].stack_allocation[alignment=32]()
    var producer_arrivals = SMemArray[Int32, num_stages].stack_allocation[
        alignment=32
    ]()

    comptime for stage in range(num_stages):
        counters[stage][] = 0
        producer_arrivals[stage][] = 0

    var num_k_tiles = (k + block_k - 1) // block_k
    if num_k_tiles == 0:
        return

    comptime if RING_STARTUP_ALL_WARPS:
        comptime if LOAD_B_BY_QPACK:
            load_b_dequant_smem_tile_qpack[
                block_n,
                block_k,
                PRODUCTION_TOTAL_WARPS,
                ql,
                zl,
                sl,
                q_origin,
                z_origin,
                s_origin,
            ](
                stage_ptr[B_STAGE_STRIDE](b_smem, 0),
                qweight,
                qzeros,
                scales,
                block_n_offset,
                0,
                n,
                k,
                Int(thread_idx.x),
            )
        else:
            load_b_dequant_smem_tile[
                block_n,
                block_k,
                PRODUCTION_TOTAL_WARPS,
                ql,
                zl,
                sl,
                q_origin,
                z_origin,
                s_origin,
            ](
                stage_ptr[B_STAGE_STRIDE](b_smem, 0),
                qweight,
                qzeros,
                scales,
                block_n_offset,
                0,
                n,
                k,
                Int(thread_idx.x),
            )
        wait_for_ring_stage_stores()
        barrier()
        if Int(thread_idx.x) == 0:
            counters[0][] = 1
        barrier()

    if wid < RING_PRODUCER_WARPS:
        var consume_phases = InlineArray[Int32, num_stages](fill=0)
        var publish_phases = InlineArray[Int32, num_stages](fill=0)
        consume_phases[0] = Int32(1 + COMPUTE_WARPS)

        comptime if not RING_STARTUP_ALL_WARPS:
            var b_stage = stage_ptr[B_STAGE_STRIDE](b_smem, 0)
            comptime if LOAD_B_BY_QPACK:
                load_b_dequant_smem_tile_qpack[
                    block_n,
                    block_k,
                    RING_PRODUCER_WARPS,
                    ql,
                    zl,
                    sl,
                    q_origin,
                    z_origin,
                    s_origin,
                ](
                    b_stage,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    0,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            else:
                load_b_dequant_smem_tile[
                    block_n,
                    block_k,
                    RING_PRODUCER_WARPS,
                    ql,
                    zl,
                    sl,
                    q_origin,
                    z_origin,
                    s_origin,
                ](
                    b_stage,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    0,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            wait_for_ring_stage_stores()
            increment_counter_if_first_lane(producer_arrivals[0])
            if wid == 0:
                wait_for_counter(
                    producer_arrivals[0], Int32(RING_PRODUCER_WARPS)
                )
                publish_phases[0] = Int32(RING_PRODUCER_WARPS)
                increment_counter_if_first_lane(counters[0])

        for local_tile in range(1, num_k_tiles):
            var stage = local_tile % num_stages
            wait_for_counter(counters[stage], consume_phases[stage])
            consume_phases[stage] += Int32(1 + COMPUTE_WARPS)

            var k_offset = local_tile * block_k
            var b_stage = stage_ptr[B_STAGE_STRIDE](b_smem, stage)
            comptime if LOAD_B_BY_QPACK:
                load_b_dequant_smem_tile_qpack[
                    block_n,
                    block_k,
                    RING_PRODUCER_WARPS,
                    ql,
                    zl,
                    sl,
                    q_origin,
                    z_origin,
                    s_origin,
                ](
                    b_stage,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    k_offset,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            else:
                load_b_dequant_smem_tile[
                    block_n,
                    block_k,
                    RING_PRODUCER_WARPS,
                    ql,
                    zl,
                    sl,
                    q_origin,
                    z_origin,
                    s_origin,
                ](
                    b_stage,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    k_offset,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            wait_for_ring_stage_stores()
            increment_counter_if_first_lane(producer_arrivals[stage])
            if wid == 0:
                wait_for_counter(
                    producer_arrivals[stage],
                    publish_phases[stage] + Int32(RING_PRODUCER_WARPS),
                )
                publish_phases[stage] += Int32(RING_PRODUCER_WARPS)
                increment_counter_if_first_lane(counters[stage])
        return

    if compute_wid < 0 or compute_wid >= COMPUTE_WARPS:
        return

    var warp_m_idx, warp_n_idx = divmod(compute_wid, WARPS_N)
    var c_acc = InlineArray[SIMD[dtype_acc, CD], num_c_tiles](
        fill=SIMD[dtype_acc, CD](0)
    )
    var phases = InlineArray[Int32, num_stages](fill=1)
    var lane_row_offset, lane_col = divmod(lid, 16)

    comptime if SCALE_AFTER_GROUP:
        var group_acc = InlineArray[SIMD[dtype_acc, CD], num_c_tiles](
            fill=SIMD[dtype_acc, CD](0)
        )
        for local_tile in range(num_k_tiles):
            var stage = local_tile % num_stages
            wait_for_counter(counters[stage], phases[stage])
            phases[stage] += Int32(1 + COMPUTE_WARPS)

            var k_offset = local_tile * block_k
            var b_stage = stage_ptr[B_STAGE_STRIDE](b_smem, stage)
            compute_stage_direct_a[
                block_k,
                SS,
                warp_tile_m,
                warp_tile_n,
                num_c_tiles,
                al,
                a_origin,
            ](
                group_acc,
                a,
                b_stage,
                block_m_offset,
                k_offset,
                m,
                k,
                warp_m_idx,
                warp_n_idx,
                lid,
            )
            increment_counter_if_first_lane(counters[stage])

            if (
                (local_tile + 1) * block_k
            ) % GROUP_SIZE == 0 or local_tile + 1 == num_k_tiles:
                var group_id = (local_tile * block_k) // GROUP_SIZE
                accumulate_scaled_group[
                    sl, warp_tile_m, warp_tile_n, num_c_tiles, s_origin
                ](
                    c_acc,
                    group_acc,
                    scales,
                    block_n_offset,
                    group_id,
                    warp_n_idx,
                    lane_col,
                    n,
                )
    else:
        for local_tile in range(num_k_tiles):
            var stage = local_tile % num_stages
            wait_for_counter(counters[stage], phases[stage])
            phases[stage] += Int32(1 + COMPUTE_WARPS)

            var k_offset = local_tile * block_k
            var b_stage = stage_ptr[B_STAGE_STRIDE](b_smem, stage)
            compute_stage_direct_a[
                block_k,
                SS,
                warp_tile_m,
                warp_tile_n,
                num_c_tiles,
                al,
                a_origin,
            ](
                c_acc,
                a,
                b_stage,
                block_m_offset,
                k_offset,
                m,
                k,
                warp_m_idx,
                warp_n_idx,
                lid,
            )
            increment_counter_if_first_lane(counters[stage])

    store_accum[cl, warp_tile_m, warp_tile_n, num_c_tiles](
        c,
        c_acc,
        block_m_offset,
        block_n_offset,
        warp_m_idx,
        warp_n_idx,
        lane_row_offset,
        lane_col,
        m,
        n,
    )


def gemm_w4a16_ring_bonly_sync_kernel[
    al: TensorLayout,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
    a_origin: Origin,
    q_origin: Origin,
    z_origin: Origin,
    s_origin: Origin,
    block_m: Int = BM,
    block_n: Int = BN,
    block_k: Int = BK,
](
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, a_origin],
    qweight: TileTensor[dtype_q, ql, q_origin],
    qzeros: TileTensor[dtype_q, zl, z_origin],
    scales: TileTensor[dtype_in, sl, s_origin],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert c.flat_rank == 2
    comptime assert a.flat_rank == 2
    comptime assert qweight.flat_rank == 2
    comptime assert qzeros.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert block_m % (WARPS_M * MMA_M) == 0
    comptime assert block_n % (WARPS_N * MMA_N) == 0
    comptime assert block_k % MMA_K == 0
    comptime assert block_k <= GROUP_SIZE
    comptime assert GROUP_SIZE % block_k == 0
    comptime SS = block_k + SMEM_PAD
    comptime B_STAGE_STRIDE = block_n * SS
    comptime warp_tile_m = block_m // WARPS_M // MMA_M
    comptime warp_tile_n = block_n // WARPS_N // MMA_N
    comptime num_c_tiles = warp_tile_m * warp_tile_n

    var grid_dim = IndexList[2](
        (n + block_n - 1) // block_n, (m + block_m - 1) // block_m
    )
    var block_xy = block_swizzle(
        IndexList[2](elems=(Int(block_idx.x), Int(block_idx.y))), grid_dim
    )
    var block_n_offset = Int(block_xy[0]) * block_n
    var block_m_offset = Int(block_xy[1]) * block_m
    var wid = Int(warp_id())
    var lid = Int(lane_id())
    if wid >= COMPUTE_WARPS:
        return

    var b_smem = stack_allocation[
        B_STAGE_STRIDE,
        dtype_in,
        address_space=AddressSpace.SHARED,
    ]()
    var warp_m_idx, warp_n_idx = divmod(wid, WARPS_N)
    var c_acc = InlineArray[SIMD[dtype_acc, CD], num_c_tiles](
        fill=SIMD[dtype_acc, CD](0)
    )
    var lane_row_offset, lane_col = divmod(lid, 16)
    var num_k_tiles = (k + block_k - 1) // block_k

    comptime if SCALE_AFTER_GROUP:
        var group_acc = InlineArray[SIMD[dtype_acc, CD], num_c_tiles](
            fill=SIMD[dtype_acc, CD](0)
        )
        for local_tile in range(num_k_tiles):
            var k_offset = local_tile * block_k
            comptime if LOAD_B_BY_QPACK:
                load_b_dequant_smem_tile_qpack[
                    block_n,
                    block_k,
                    COMPUTE_WARPS,
                    ql,
                    zl,
                    sl,
                    q_origin,
                    z_origin,
                    s_origin,
                ](
                    b_smem,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    k_offset,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            else:
                load_b_dequant_smem_tile[
                    block_n,
                    block_k,
                    COMPUTE_WARPS,
                    ql,
                    zl,
                    sl,
                    q_origin,
                    z_origin,
                    s_origin,
                ](
                    b_smem,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    k_offset,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            wait_for_ring_stage_stores()
            barrier()
            compute_stage_direct_a[
                block_k,
                SS,
                warp_tile_m,
                warp_tile_n,
                num_c_tiles,
                al,
                a_origin,
            ](
                group_acc,
                a,
                b_smem,
                block_m_offset,
                k_offset,
                m,
                k,
                warp_m_idx,
                warp_n_idx,
                lid,
            )
            barrier()
            if (
                (local_tile + 1) * block_k
            ) % GROUP_SIZE == 0 or local_tile + 1 == num_k_tiles:
                var group_id = (local_tile * block_k) // GROUP_SIZE
                accumulate_scaled_group[
                    sl, warp_tile_m, warp_tile_n, num_c_tiles, s_origin
                ](
                    c_acc,
                    group_acc,
                    scales,
                    block_n_offset,
                    group_id,
                    warp_n_idx,
                    lane_col,
                    n,
                )
    else:
        for local_tile in range(num_k_tiles):
            var k_offset = local_tile * block_k
            comptime if LOAD_B_BY_QPACK:
                load_b_dequant_smem_tile_qpack[
                    block_n,
                    block_k,
                    COMPUTE_WARPS,
                    ql,
                    zl,
                    sl,
                    q_origin,
                    z_origin,
                    s_origin,
                ](
                    b_smem,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    k_offset,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            else:
                load_b_dequant_smem_tile[
                    block_n,
                    block_k,
                    COMPUTE_WARPS,
                    ql,
                    zl,
                    sl,
                    q_origin,
                    z_origin,
                    s_origin,
                ](
                    b_smem,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    k_offset,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            wait_for_ring_stage_stores()
            barrier()
            compute_stage_direct_a[
                block_k,
                SS,
                warp_tile_m,
                warp_tile_n,
                num_c_tiles,
                al,
                a_origin,
            ](
                c_acc,
                a,
                b_smem,
                block_m_offset,
                k_offset,
                m,
                k,
                warp_m_idx,
                warp_n_idx,
                lid,
            )
            barrier()

    store_accum[cl, warp_tile_m, warp_tile_n, num_c_tiles](
        c,
        c_acc,
        block_m_offset,
        block_n_offset,
        warp_m_idx,
        warp_n_idx,
        lane_row_offset,
        lane_col,
        m,
        n,
    )


def gemm_w4a16_kernel[
    al: TensorLayout,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
    block_m: Int = BM,
    block_n: Int = BN,
    block_k: Int = BK,
    num_stages: Int = NUM_STAGES,
](
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutAnyOrigin],
    qweight: TileTensor[dtype_q, ql, ImmutAnyOrigin],
    qzeros: TileTensor[dtype_q, zl, ImmutAnyOrigin],
    scales: TileTensor[dtype_in, sl, ImmutAnyOrigin],
    m: Int,
    n: Int,
    k: Int,
):
    comptime assert qzeros.flat_rank == 2
    comptime assert block_m % (WARPS_M * MMA_M) == 0
    comptime assert block_n % (WARPS_N * MMA_N) == 0
    comptime assert block_k % MMA_K == 0
    comptime assert block_k <= GROUP_SIZE
    comptime assert GROUP_SIZE % block_k == 0
    comptime assert num_stages > 0
    comptime SS = block_k + SMEM_PAD
    comptime A_STAGE_STRIDE = block_m * SS
    comptime B_STAGE_STRIDE = block_n * SS
    comptime warp_tile_m = block_m // WARPS_M // MMA_M
    comptime warp_tile_n = block_n // WARPS_N // MMA_N
    comptime num_c_tiles = warp_tile_m * warp_tile_n

    var grid_dim = IndexList[2](
        (n + block_n - 1) // block_n, (m + block_m - 1) // block_m
    )
    var block_xy = block_swizzle(
        IndexList[2](elems=(Int(block_idx.x), Int(block_idx.y))), grid_dim
    )
    var block_n_offset = Int(block_xy[0]) * block_n
    var block_m_offset = Int(block_xy[1]) * block_m
    var wid = Int(warp_id())
    var lid = Int(lane_id())
    var compute_wid = wid - RING_PRODUCER_WARPS

    var a_smem = stack_allocation[
        A_STAGE_STRIDE * num_stages,
        dtype_in,
        address_space=AddressSpace.SHARED,
    ]()
    var b_smem = stack_allocation[
        B_STAGE_STRIDE * num_stages,
        dtype_in,
        address_space=AddressSpace.SHARED,
    ]()
    var counters = SMemArray[Int32, num_stages].stack_allocation[alignment=32]()
    var producer_arrivals = SMemArray[Int32, num_stages].stack_allocation[
        alignment=32
    ]()

    comptime for stage in range(num_stages):
        counters[stage][] = 0
        producer_arrivals[stage][] = 0

    var num_k_tiles = (k + block_k - 1) // block_k
    if num_k_tiles == 0:
        return

    comptime if RING_STARTUP_ALL_WARPS:
        load_a_smem_tile[block_m, block_k, PRODUCTION_TOTAL_WARPS, al](
            stage_ptr[A_STAGE_STRIDE](a_smem, 0),
            a,
            block_m_offset,
            0,
            m,
            k,
            Int(thread_idx.x),
        )
        comptime if LOAD_B_BY_QPACK:
            load_b_dequant_smem_tile_qpack[
                block_n,
                block_k,
                PRODUCTION_TOTAL_WARPS,
                ql,
                zl,
                sl,
                ImmutAnyOrigin,
                ImmutAnyOrigin,
                ImmutAnyOrigin,
            ](
                stage_ptr[B_STAGE_STRIDE](b_smem, 0),
                qweight,
                qzeros,
                scales,
                block_n_offset,
                0,
                n,
                k,
                Int(thread_idx.x),
            )
        else:
            load_b_dequant_smem_tile[
                block_n,
                block_k,
                PRODUCTION_TOTAL_WARPS,
                ql,
                zl,
                sl,
                ImmutAnyOrigin,
                ImmutAnyOrigin,
                ImmutAnyOrigin,
            ](
                stage_ptr[B_STAGE_STRIDE](b_smem, 0),
                qweight,
                qzeros,
                scales,
                block_n_offset,
                0,
                n,
                k,
                Int(thread_idx.x),
            )
        wait_for_ring_stage_stores()
        barrier()
        if Int(thread_idx.x) == 0:
            counters[0][] = 1
        barrier()

    if wid < RING_PRODUCER_WARPS:
        var consume_phases = InlineArray[Int32, num_stages](fill=0)
        var publish_phases = InlineArray[Int32, num_stages](fill=0)
        consume_phases[0] = Int32(1 + COMPUTE_WARPS)

        comptime if not RING_STARTUP_ALL_WARPS:
            var a_stage = stage_ptr[A_STAGE_STRIDE](a_smem, 0)
            var b_stage = stage_ptr[B_STAGE_STRIDE](b_smem, 0)
            load_a_smem_tile[block_m, block_k, RING_PRODUCER_WARPS, al](
                a_stage, a, block_m_offset, 0, m, k, Int(thread_idx.x)
            )
            comptime if LOAD_B_BY_QPACK:
                load_b_dequant_smem_tile_qpack[
                    block_n,
                    block_k,
                    RING_PRODUCER_WARPS,
                    ql,
                    zl,
                    sl,
                    ImmutAnyOrigin,
                    ImmutAnyOrigin,
                    ImmutAnyOrigin,
                ](
                    b_stage,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    0,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            else:
                load_b_dequant_smem_tile[
                    block_n,
                    block_k,
                    RING_PRODUCER_WARPS,
                    ql,
                    zl,
                    sl,
                    ImmutAnyOrigin,
                    ImmutAnyOrigin,
                    ImmutAnyOrigin,
                ](
                    b_stage,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    0,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            wait_for_ring_stage_stores()
            increment_counter_if_first_lane(producer_arrivals[0])
            if wid == 0:
                wait_for_counter(
                    producer_arrivals[0], Int32(RING_PRODUCER_WARPS)
                )
                publish_phases[0] = Int32(RING_PRODUCER_WARPS)
                increment_counter_if_first_lane(counters[0])

        for local_tile in range(1, num_k_tiles):
            var stage = local_tile % num_stages
            wait_for_counter(counters[stage], consume_phases[stage])
            consume_phases[stage] += Int32(1 + COMPUTE_WARPS)

            var k_offset = local_tile * block_k
            var a_stage = stage_ptr[A_STAGE_STRIDE](a_smem, stage)
            var b_stage = stage_ptr[B_STAGE_STRIDE](b_smem, stage)
            load_a_smem_tile[block_m, block_k, RING_PRODUCER_WARPS, al](
                a_stage,
                a,
                block_m_offset,
                k_offset,
                m,
                k,
                Int(thread_idx.x),
            )
            comptime if LOAD_B_BY_QPACK:
                load_b_dequant_smem_tile_qpack[
                    block_n,
                    block_k,
                    RING_PRODUCER_WARPS,
                    ql,
                    zl,
                    sl,
                    ImmutAnyOrigin,
                    ImmutAnyOrigin,
                    ImmutAnyOrigin,
                ](
                    b_stage,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    k_offset,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            else:
                load_b_dequant_smem_tile[
                    block_n,
                    block_k,
                    RING_PRODUCER_WARPS,
                    ql,
                    zl,
                    sl,
                    ImmutAnyOrigin,
                    ImmutAnyOrigin,
                    ImmutAnyOrigin,
                ](
                    b_stage,
                    qweight,
                    qzeros,
                    scales,
                    block_n_offset,
                    k_offset,
                    n,
                    k,
                    Int(thread_idx.x),
                )
            wait_for_ring_stage_stores()
            increment_counter_if_first_lane(producer_arrivals[stage])
            if wid == 0:
                wait_for_counter(
                    producer_arrivals[stage],
                    publish_phases[stage] + Int32(RING_PRODUCER_WARPS),
                )
                publish_phases[stage] += Int32(RING_PRODUCER_WARPS)
                increment_counter_if_first_lane(counters[stage])
        return

    if compute_wid < 0 or compute_wid >= COMPUTE_WARPS:
        return

    var warp_m_idx, warp_n_idx = divmod(compute_wid, WARPS_N)
    var c_acc = InlineArray[SIMD[dtype_acc, CD], num_c_tiles](
        fill=SIMD[dtype_acc, CD](0)
    )
    var phases = InlineArray[Int32, num_stages](fill=1)
    var lane_row_offset, lane_col = divmod(lid, 16)

    comptime if SCALE_AFTER_GROUP:
        var group_acc = InlineArray[SIMD[dtype_acc, CD], num_c_tiles](
            fill=SIMD[dtype_acc, CD](0)
        )
        for local_tile in range(num_k_tiles):
            var stage = local_tile % num_stages
            wait_for_counter(counters[stage], phases[stage])
            phases[stage] += Int32(1 + COMPUTE_WARPS)

            var a_stage = stage_ptr[A_STAGE_STRIDE](a_smem, stage)
            var b_stage = stage_ptr[B_STAGE_STRIDE](b_smem, stage)
            compute_stage[block_k, SS, warp_tile_m, warp_tile_n, num_c_tiles](
                group_acc, a_stage, b_stage, warp_m_idx, warp_n_idx, lid
            )
            increment_counter_if_first_lane(counters[stage])

            if (
                (local_tile + 1) * block_k
            ) % GROUP_SIZE == 0 or local_tile + 1 == num_k_tiles:
                var group_id = (local_tile * block_k) // GROUP_SIZE
                accumulate_scaled_group[
                    sl, warp_tile_m, warp_tile_n, num_c_tiles, ImmutAnyOrigin
                ](
                    c_acc,
                    group_acc,
                    scales,
                    block_n_offset,
                    group_id,
                    warp_n_idx,
                    lane_col,
                    n,
                )
    else:
        for local_tile in range(num_k_tiles):
            var stage = local_tile % num_stages
            wait_for_counter(counters[stage], phases[stage])
            phases[stage] += Int32(1 + COMPUTE_WARPS)

            var a_stage = stage_ptr[A_STAGE_STRIDE](a_smem, stage)
            var b_stage = stage_ptr[B_STAGE_STRIDE](b_smem, stage)
            compute_stage[block_k, SS, warp_tile_m, warp_tile_n, num_c_tiles](
                c_acc, a_stage, b_stage, warp_m_idx, warp_n_idx, lid
            )
            increment_counter_if_first_lane(counters[stage])

    store_accum[cl, warp_tile_m, warp_tile_n, num_c_tiles](
        c,
        c_acc,
        block_m_offset,
        block_n_offset,
        warp_m_idx,
        warp_n_idx,
        lane_row_offset,
        lane_col,
        m,
        n,
    )
