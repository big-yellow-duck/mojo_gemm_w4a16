# Mojo W4A16 GEMM

A fused **W4A16 GEMM** (4-bit weight, 16-bit activation) kernel for AMD **RDNA 3.5**
(`gfx1151`) GPUs, written in [Mojo](https://docs.modular.com/mojo/) on top of the
Modular MAX standard library. It computes

```
C = A @ dequant(W)
```

where `A` and `C` are bf16/fp16 and `W` is a per-group-quantized int4 weight tensor.
Dequantization, the scaled matmul, and the WMMA accumulate are all fused into a
single kernel launch, using RDNA 3 `wmma` / `fdot2` intrinsics and a producer/consumer
ring of shared-memory tiles for the hot loop.

The kernel exposes a PyTorch custom op so it drops into `torch.compile` graphs.

## Repository layout

| File | Role |
| --- | --- |
| [kernel.mojo](kernel.mojo) | The W4A16 GEMM kernels (ring-buffer producer/consumer variants, plus decode/split-K references). |
| [ring_buffer.mojo](ring_buffer.mojo) | Shared-memory ring-buffer primitives (counters, stage pointers, LDS fences). |
| [common.mojo](common.mojo) | Compile-time config resolution, tile layouts, problem setup, and a reference dequant for validation. |
| [config_defaults.mojo](config_defaults.mojo) | Default values for every compile-time tuning parameter. |
| [torch_op_template.mojo](torch_op_template.mojo) | Mojo template for the `gemm_w4a16` PyTorch custom op; specialized per tuned config. |
| [torch_api.py](torch_api.py) | Python API: loads the tuned policy, selects the nearest config, compiles the op, and launches it. |
| [smoke_torch_api.py](smoke_torch_api.py) | Minimal end-to-end usage example. |
| [tuned_configs.yaml](tuned_configs.yaml) | Default tuned policy (config selected per `M`). |
| [benchmark_w4a16.py](benchmark_w4a16.py) | Benchmark and autotune harness; also provides the config classes the API depends on. |
| [benchmark_runner.mojo](benchmark_runner.mojo) | Single-config Mojo benchmark driver used by the harness. |
| [tuning_sweep.yaml](tuning_sweep.yaml) | Candidate sweep consumed by the autotuner. |

## Requirements
- **rocm pytorch container** all these was developed in ` rocm/vllm:rocm7.13.0_gfx1151_ubuntu24.04_py3.13_pytorch_2.10.0_vllm_0.19.1`
- **Modular Mojo / MAX** toolchain (`mojo`, and the bundled Python that has
  `max` installed). The harness defaults to `/opt/python/bin/mojo`.
- A **ROCm** PyTorch build.
- An **RDNA 3.5 / RDNA 3** GPU (e.g. 7xxx dedicated gpu or radeon 7xx,8xx laptop variant should work). tested on gfx1151.
  

## Tensor formats

| Tensor | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `a` | `[M, K]` | `bfloat16` or `float16` | Activations. |
| `qweight` | `[K, N / 8]` | `int32` | 8 uint4 weights packed little-endian into each int32. |
| `scales` | `[K / group_size, N]` | same as `a` | Per-group scale factors. |
| `qzeros` | `[K / group_size, N / 8]` | `int32` | Optional; 8 uint4 zeros packed per int32. |
| output | `[M, N]` | same as `a` | Returned by the API. |

`K` must be divisible by `group_size` (default `128`), and `N` by `8`. When
`qzeros` is omitted (symmetric quantization), `zp_bias` defaults to `8`.

## Using the kernel

### Quick one-shot

```python
from torch_api import w4a16_gemm

out = w4a16_gemm(a, qweight, scales)          # symmetric (qzeros = 8)
out = w4a16_gemm(a, qweight, scales, qzeros)  # asymmetric
```

`w4a16_gemm()` selects the nearest tuned config for the input shapes, compiles
the specialized Mojo op on first use (cached under `.torch_ops_cache/`), and
runs it through `torch.compile`.


`runner(a, qweight, scales, qzeros)` is available for the non-capture case.

### Smoke test

```bash
/opt/python/bin/python smoke_torch_api.py --m 80 --n 5120 --k 5120
# SMOKE_OK shape=(80, 5120) dtype=torch.bfloat16 finite=True ...
```

## Tuning policy

`tuned_configs.yaml` holds the shipped policy its currently tuned to serve this model [cyankiwi/Qwen3.5-9B-AWQ-4bit](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit) . The API
picks the entry nearest to the requested `M` (respecting `group_size`); each
entry pins tile sizes, warp layout, ring stages, and vectorization so the
compiled kernel has no runtime branches on the hot path.

> The shipped PyTorch op currently instantiates the **ring B-only** winner
> configs (`USE_RING_BONLY_KERNEL` / `USE_RING_BONLY_SYNC_KERNEL`). Other kernel
> variants in [kernel.mojo](kernel.mojo) are reachable through the benchmark
> harness but are not wired into the public op.

## Benchmarking and re-tuning 

Run a single config:

```bash
/opt/python/bin/python benchmark_w4a16.py \
    --use-ring-bonly-kernel 1 --m 128 --n 5120 --k 5120 \
    --bm 128 --bn 64 --bk 32 --verify
```

Replay an existing policy (nearest config per shape):

```bash
/opt/python/bin/python benchmark_w4a16.py \
    --tuned-config tuned_configs.yaml \
    --m 128 --n 5120 --k 5120
```

Autotune a new policy from the candidate sweep:

```bash
/opt/python/bin/python benchmark_w4a16.py \
    --tune \
    --configs tuning_sweep.yaml \
    --output tuned_configs.yaml \
    --target-accelerator gfx1151
```

The harness caches compiled `benchmark_runner` binaries under `.build_cache/`
and supports `--build-only` / `--run-only` phases and `--use-build-cache` so
large sweeps can be split into a compile pass and a measurement pass.

## Note
- This is still in development. benchmarks on gfx1151 are quite promising. timing can be found in the [tuned_configs.yaml](tuned_configs.yaml)

## Disclosure 
AI agents are heavily used in experimenting differnet kernel variants.