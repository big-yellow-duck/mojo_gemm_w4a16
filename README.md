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

This is the **standalone** repo, kept in sync with the same kernel source in
`vllm/csrc/rocm/mojo_gemm_w4a16/` for direct vLLM integration.

## HIP stream shim

Mojo's GPU runtime does not expose HIP stream handles to host code, which creates
a problem for PyTorch integrations that need to control which stream operations
execute on. This matters for:

- **torch.compile / Inductor graphs**: the Inductor JIT traces operations onto a
  specific HIP stream and expects all GPU work to land on that stream.
- **CUDA/HIP graph capture**: `torch.cuda.graph` records a graph on the current
  stream; every operation inside the capture region must submit to that same
  stream or graph replay produces wrong results.

`hip_launch_shim.cpp` bridges this gap. It is a small PyTorch C++ extension that:

1. Uses `dlopen` to load the Mojo-generated shared library at runtime.
2. Looks up exported native symbols (`mojo_w4a16_runner_create`,
   `mojo_w4a16_runner_launch`) that accept a raw HIP stream pointer.
3. Passes the stream pointer from `torch.cuda.current_stream()` through to the
   Mojo kernel, pinning all work to the stream PyTorch expects.

The shim is built once and cached, then reused for every subsequent launch.
The standalone `torch_api.py` routes through `runtime.py`, materializes a
specialized Mojo shared library, and launches it on PyTorch's current HIP stream.

## Requirements

- **ROCm PyTorch container**: developed in `rocm/vllm:rocm7.13.0_gfx1151_ubuntu24.04_py3.13_pytorch_2.10.0_vllm_0.19.1`
- **Modular Mojo / MAX** toolchain (`mojo`, and the bundled Python that has
  `max` installed). The harness defaults to `/opt/python/bin/mojo`.
- A **ROCm** PyTorch build.
- An **RDNA 3.5 / RDNA 3** GPU (e.g. 7xxx dedicated GPU or Radeon 7xx/8xx laptop variant). Tested on gfx1151.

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

`w4a16_gemm()` selects the nearest tuned config for the input shapes from
`policies/`, compiles the specialized Mojo shared library on first use (cached
under `~/.cache/mojo_gemm_w4a16/`), and launches it through the HIP stream shim.

### Prepared runner for CUDA graph capture

```python
from torch_api import prepare_w4a16_gemm_runner

runner = prepare_w4a16_gemm_runner(a, qweight, scales, qzeros)
runner.warmup(a, qweight, scales, qzeros)
# During capture:
runner(out, a, qweight, scales, qzeros)
```

### Smoke test

```bash
/opt/python/bin/python smoke_torch_api.py --m 80 --n 5120 --k 5120
# SMOKE_OK shape=(80, 5120) dtype=torch.bfloat16 finite=True ...
```

## JSON policy format

Each policy file in `policies/` is keyed by `N`, `K`, `group_size`,
`device_name`, `dtype`, and `op`:

```
N=5120,K=5120,group=128,device_name=AMD_Radeon_8060S,dtype=bf16_w4a16,op=awq_gemm.json
```

Inside, configs map M buckets to explicit tile/warp/split-K fields:

```json
{
  "metadata": {"schema": "mojo-w4a16-policy-v3", "n": 5120, "k": 5120, "group": 128, ...},
  "defaults": {"block_swizzle_scale": 0, "smem_pad": 8, ...},
  "configs": {
    "1": {"variant": "kpacked_dot2", "tile_M": 16, "tile_N": 32, "tile_K": 32, ...},
    "128": {"variant": "ring_bonly", "tile_M": 128, "tile_N": 64, "tile_K": 64, ...}
  }
}
```

## Tuning and re-tuning

### Single config

```bash
/opt/python/bin/python benchmark_w4a16.py \
    --use-ring-bonly-kernel 1 --m 128 --n 5120 --k 5120 \
    --bm 128 --bn 64 --bk 32 --verify
```

### Replay an existing policy

```bash
/opt/python/bin/python benchmark_w4a16.py \
    --tuned-config tuned_configs.json
```

### Autotune from explicit MNK shapes

```bash
/opt/python/bin/python benchmark_w4a16.py \
    --tune \
    --n 5120 --k 5120 --group-size 128 \
    --save-dir policies/ \
    --target-accelerator gfx1151 \
    --m-buckets 1,2,4,8,16,32,64,128,256,512,1024,2048
```

### Autotune from a local sweep file

```bash
/opt/python/bin/python benchmark_w4a16.py \
    --tune \
    --configs tuning_sweep.json \
    --save-dir policies/ \
    --target-accelerator gfx1151
```

### Add explicit shape families

```bash
/opt/python/bin/python benchmark_w4a16.py \
    --tune \
    --shape-family 4096,12288,32 \
    --shape-family 5120,5120,128 \
    --save-dir policies/ \
    --target-accelerator gfx1151 \
    --m-buckets 1,2,4,8,16,32,64,128,256,512,1024,2048
```

The harness caches compiled `benchmark_runner` binaries under `.build_cache/`
and supports `--build-only` / `--run-only` phases and `--use-build-cache` so
large sweeps can be split into a compile pass and a measurement pass.

## Disclosure

AI agents were heavily used in experimenting with different kernel variants.
