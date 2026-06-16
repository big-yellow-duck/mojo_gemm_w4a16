import compiler

from extensibility import InputTensor, OutputTensor
from std.gpu.host import DeviceContext, DeviceStream
from std.math import ceildiv
from std.memory import UnsafePointer

from layout import TensorLayout, TileTensor

from .common import (
    BM,
    BN,
    COMPUTE_WARPS,
    DECODE_BLOCK_K,
    DECODE_M_ROWS,
    DECODE_THREADS,
    GROUP_SIZE,
    PartialLayout,
    PRODUCTION_TOTAL_THREADS,
    QWeightKPackedLayout,
    USE_KPACKED_DECODE_KERNEL,
    USE_RING_BONLY_KERNEL,
    USE_RING_BONLY_SYNC_KERNEL,
    USE_WMMA16_KERNEL,
    dtype_acc,
    dtype_in,
    dtype_out,
    dtype_q,
    partial_layout,
)
from .kernel import (
    gemm_w4a16_decode_kpacked_reduce_kernel,
    gemm_w4a16_decode_kpacked_splitk_kernel,
    gemm_w4a16_ring_bonly_kernel,
    gemm_w4a16_ring_bonly_sync_kernel,
    gemm_w4a16_wmma16_splitk_kernel,
)


@always_inline
def _launch_ring_bonly_context[
    al: TensorLayout,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
](
    ctx: DeviceContext,
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutExternalOrigin],
    qweight: TileTensor[dtype_q, ql, ImmutExternalOrigin],
    qzeros: TileTensor[dtype_q, zl, ImmutExternalOrigin],
    scales: TileTensor[dtype_in, sl, ImmutExternalOrigin],
    m: Int,
    n: Int,
    k: Int,
) raises:
    comptime kernel = gemm_w4a16_ring_bonly_kernel[
        al, ql, zl, sl, cl, ImmutExternalOrigin, ImmutExternalOrigin,
        ImmutExternalOrigin, ImmutExternalOrigin,
    ]
    ctx.enqueue_function[kernel, kernel](
        c,
        a,
        qweight,
        qzeros,
        scales,
        m,
        n,
        k,
        grid_dim=(ceildiv(n, BN), ceildiv(m, BM)),
        block_dim=(PRODUCTION_TOTAL_THREADS, 1),
    )


@always_inline
def _launch_ring_bonly_stream[
    al: TensorLayout,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
](
    ctx: DeviceContext,
    stream: DeviceStream,
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutExternalOrigin],
    qweight: TileTensor[dtype_q, ql, ImmutExternalOrigin],
    qzeros: TileTensor[dtype_q, zl, ImmutExternalOrigin],
    scales: TileTensor[dtype_in, sl, ImmutExternalOrigin],
    m: Int,
    n: Int,
    k: Int,
) raises:
    comptime kernel = gemm_w4a16_ring_bonly_kernel[
        al, ql, zl, sl, cl, ImmutExternalOrigin, ImmutExternalOrigin,
        ImmutExternalOrigin, ImmutExternalOrigin,
    ]
    var compiled_kernel = ctx.compile_function[kernel]()
    stream.enqueue_function(
        compiled_kernel,
        c,
        a,
        qweight,
        qzeros,
        scales,
        m,
        n,
        k,
        grid_dim=(ceildiv(n, BN), ceildiv(m, BM)),
        block_dim=(PRODUCTION_TOTAL_THREADS, 1),
    )


@always_inline
def _launch_ring_bonly_external_stream[
    stream_origin: Origin[mut=True],
    al: TensorLayout,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
](
    ctx: DeviceContext,
    external_stream: UnsafePointer[mut=True, NoneType, stream_origin],
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutExternalOrigin],
    qweight: TileTensor[dtype_q, ql, ImmutExternalOrigin],
    qzeros: TileTensor[dtype_q, zl, ImmutExternalOrigin],
    scales: TileTensor[dtype_in, sl, ImmutExternalOrigin],
    m: Int,
    n: Int,
    k: Int,
) raises:
    var stream = ctx.create_external_stream(
        Optional[UnsafePointer[mut=True, NoneType, stream_origin]](
            external_stream
        )
    )
    _launch_ring_bonly_stream(
        ctx, stream, c, a, qweight, qzeros, scales, m, n, k
    )


@always_inline
def _launch_ring_bonly_sync_context[
    al: TensorLayout,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
](
    ctx: DeviceContext,
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutExternalOrigin],
    qweight: TileTensor[dtype_q, ql, ImmutExternalOrigin],
    qzeros: TileTensor[dtype_q, zl, ImmutExternalOrigin],
    scales: TileTensor[dtype_in, sl, ImmutExternalOrigin],
    m: Int,
    n: Int,
    k: Int,
) raises:
    comptime kernel = gemm_w4a16_ring_bonly_sync_kernel[
        al, ql, zl, sl, cl, ImmutExternalOrigin, ImmutExternalOrigin,
        ImmutExternalOrigin, ImmutExternalOrigin,
    ]
    ctx.enqueue_function[kernel, kernel](
        c,
        a,
        qweight,
        qzeros,
        scales,
        m,
        n,
        k,
        grid_dim=(ceildiv(n, BN), ceildiv(m, BM)),
        block_dim=(COMPUTE_WARPS * 32, 1),
    )


@always_inline
def _launch_ring_bonly_sync_stream[
    al: TensorLayout,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
](
    ctx: DeviceContext,
    stream: DeviceStream,
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutExternalOrigin],
    qweight: TileTensor[dtype_q, ql, ImmutExternalOrigin],
    qzeros: TileTensor[dtype_q, zl, ImmutExternalOrigin],
    scales: TileTensor[dtype_in, sl, ImmutExternalOrigin],
    m: Int,
    n: Int,
    k: Int,
) raises:
    comptime kernel = gemm_w4a16_ring_bonly_sync_kernel[
        al, ql, zl, sl, cl, ImmutExternalOrigin, ImmutExternalOrigin,
        ImmutExternalOrigin, ImmutExternalOrigin,
    ]
    var compiled_kernel = ctx.compile_function[kernel]()
    stream.enqueue_function(
        compiled_kernel,
        c,
        a,
        qweight,
        qzeros,
        scales,
        m,
        n,
        k,
        grid_dim=(ceildiv(n, BN), ceildiv(m, BM)),
        block_dim=(COMPUTE_WARPS * 32, 1),
    )


@always_inline
def _launch_ring_bonly_sync_external_stream[
    stream_origin: Origin[mut=True],
    al: TensorLayout,
    ql: TensorLayout,
    zl: TensorLayout,
    sl: TensorLayout,
    cl: TensorLayout,
](
    ctx: DeviceContext,
    external_stream: UnsafePointer[mut=True, NoneType, stream_origin],
    c: TileTensor[mut=True, dtype_out, cl, MutAnyOrigin],
    a: TileTensor[dtype_in, al, ImmutExternalOrigin],
    qweight: TileTensor[dtype_q, ql, ImmutExternalOrigin],
    qzeros: TileTensor[dtype_q, zl, ImmutExternalOrigin],
    scales: TileTensor[dtype_in, sl, ImmutExternalOrigin],
    m: Int,
    n: Int,
    k: Int,
) raises:
    var stream = ctx.create_external_stream(
        Optional[UnsafePointer[mut=True, NoneType, stream_origin]](
            external_stream
        )
    )
    _launch_ring_bonly_sync_stream(
        ctx, stream, c, a, qweight, qzeros, scales, m, n, k
    )


@compiler.register("gemm_w4a16")
struct GemmW4A16:
    @staticmethod
    def execute[
        target: StaticString,
    ](
        c: OutputTensor[dtype=dtype_out, rank=2, ...],
        a: InputTensor[dtype=dtype_in, rank=2, ...],
        qweight: InputTensor[dtype=DType.int32, rank=2, ...],
        qzeros: InputTensor[dtype=DType.int32, rank=2, ...],
        scales: InputTensor[dtype=dtype_in, rank=2, ...],
        ctx: DeviceContext,
    ) raises:
        comptime if target != "gpu":
            raise Error("gemm_w4a16 custom op requires a GPU target")

        var m = a.dim_size[0]()
        var k = a.dim_size[1]()
        var n = scales.dim_size[1]()

        if c.dim_size[0]() != m or c.dim_size[1]() != n:
            raise Error("output must have shape [M, N]")
        if qweight.dim_size[0]() != k or qweight.dim_size[1]() * 8 != n:
            raise Error("qweight must have shape [K, N / 8]")
        if (
            qzeros.dim_size[0]() != k // GROUP_SIZE
            or qzeros.dim_size[1]() * 8 != n
        ):
            raise Error("qzeros must have shape [K / GROUP_SIZE, N / 8]")

        var c_tt = c.to_tile_tensor[DType.int64]()
        var a_mut_tt = a.to_tile_tensor[DType.int64]()
        var qweight_mut_tt = qweight.to_tile_tensor[DType.int64]()
        var qzeros_mut_tt = qzeros.to_tile_tensor[DType.int64]()
        var scales_mut_tt = scales.to_tile_tensor[DType.int64]()
        var a_tt: a_mut_tt.Immut = a_mut_tt
        var qweight_tt: qweight_mut_tt.Immut = qweight_mut_tt
        var qzeros_tt: qzeros_mut_tt.Immut = qzeros_mut_tt
        var scales_tt: scales_mut_tt.Immut = scales_mut_tt

        comptime if USE_RING_BONLY_KERNEL:
            _launch_ring_bonly_context(
                ctx, c_tt, a_tt, qweight_tt, qzeros_tt, scales_tt, m, n, k
            )
        elif USE_RING_BONLY_SYNC_KERNEL:
            _launch_ring_bonly_sync_context(
                ctx, c_tt, a_tt, qweight_tt, qzeros_tt, scales_tt, m, n, k
            )
        else:
            raise Error(
                "this PyTorch op package currently supports ring B-only "
                "winner configs only"
            )
