import extensibility as compiler

from std.gpu.host import DeviceContext
from std.gpu.host.info import is_gpu
from std.math import ceildiv

from extensibility import InputTensor, OutputTensor

from mojo_fp16.common import BM, BN, PRODUCTION_TOTAL_THREADS
from mojo_fp16.kernels.ring_b_staged import gemm_w4a16_ring_b_staged_kernel


@compiler.register("gemm_w4a16_fp16")
struct GemmW4A16FP16:
    @staticmethod
    @always_inline
    def execute[
        target: StaticString,
        _trace_name: StaticString,
    ](
        c: OutputTensor[dtype=DType.float16, rank=2, ...],
        a: InputTensor[dtype=DType.float16, rank=2, ...],
        qweight: InputTensor[dtype=DType.int32, rank=2, ...],
        qzeros: InputTensor[dtype=DType.int32, rank=2, ...],
        scales: InputTensor[dtype=DType.float16, rank=2, ...],
        ctx: DeviceContext,
    ) raises:
        comptime assert is_gpu[target](), "gemm_w4a16_fp16 requires a GPU target"

        var m = a.dim_size(0)
        var k = a.dim_size(1)
        var n = scales.dim_size(1)

        comptime kernel = gemm_w4a16_ring_b_staged_kernel[
            type_of(a.to_tile_tensor[DType.int64]()).LayoutType,
            type_of(qweight.to_tile_tensor[DType.int64]()).LayoutType,
            type_of(qzeros.to_tile_tensor[DType.int64]()).LayoutType,
            type_of(scales.to_tile_tensor[DType.int64]()).LayoutType,
            type_of(c.to_tile_tensor[DType.int64]()).LayoutType,
            type_of(a.to_tile_tensor[DType.int64]()).origin,
            type_of(qweight.to_tile_tensor[DType.int64]()).origin,
            type_of(qzeros.to_tile_tensor[DType.int64]()).origin,
            type_of(scales.to_tile_tensor[DType.int64]()).origin,
        ]

        ctx.enqueue_function[kernel](
            c.to_tile_tensor[DType.int64](),
            a.to_tile_tensor[DType.int64](),
            qweight.to_tile_tensor[DType.int64](),
            qzeros.to_tile_tensor[DType.int64](),
            scales.to_tile_tensor[DType.int64](),
            m,
            n,
            k,
            grid_dim=(ceildiv(n, BN), ceildiv(m, BM)),
            block_dim=(PRODUCTION_TOTAL_THREADS, 1),
        )
