#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from max.experimental.torch import CustomOpLibrary

try:
    from .benchmark_w4a16 import (
        RunConfig,
        generic_safe_config,
        load_tuned_configs,
        select_nearest_tuned_config,
    )
except ImportError:
    from benchmark_w4a16 import (
        RunConfig,
        generic_safe_config,
        load_tuned_configs,
        select_nearest_tuned_config,
    )


KERNEL_DIR = Path(__file__).resolve().parent
SOURCE_DIR = KERNEL_DIR
DEFAULT_TUNED_CONFIG = KERNEL_DIR / "tuned_configs.yaml"
TEMPLATE = SOURCE_DIR / "torch_op_template.mojo"
CACHE_ROOT = KERNEL_DIR / ".torch_ops_cache"
_SYMMETRIC_QZEROS_CACHE: set[tuple[int, tuple[int, ...], tuple[int, ...], int]] = set()


@dataclass(frozen=True)
class TorchW4A16Config:
    run_config: RunConfig
    use_fp16: bool = False
    use_qzeros: bool = False
    zero_offset: int = 0

    @property
    def key(self) -> str:
        cfg = self.run_config
        mode = "ring_bonly" if cfg.use_ring_bonly_kernel else "ring_bonly_sync"
        return (
            f"{mode}_m{cfg.m}_n{cfg.n}_k{cfg.k}"
            f"_bm{cfg.bm}_bn{cfg.bn}_bk{cfg.bk}"
            f"_wm{cfg.warps_m}_wn{cfg.warps_n}"
            f"_prod{cfg.ring_producer_warps}_st{cfg.ring_stages}"
            f"_qv{cfg.qpack_k_vector_width}_pad{cfg.smem_pad}"
            f"_fp16{int(self.use_fp16)}"
            f"_qz{int(self.use_qzeros)}_zo{self.zero_offset}"
        )

    @classmethod
    def from_run_config(cls, cfg: RunConfig) -> "TorchW4A16Config":
        if not (cfg.use_ring_bonly_kernel or cfg.use_ring_bonly_sync_kernel):
            raise ValueError(
                "torch_api currently supports ring B-only winner configs only; "
                f"got shape={cfg.shape}"
            )
        return cls(cfg)


def _bool(value: bool) -> str:
    return "True" if value else "False"


def _packed_uniform_nibble(nibble: int) -> int:
    packed = 0
    for shift in range(0, 32, 4):
        packed |= (nibble & 0xF) << shift
    if packed >= 1 << 31:
        packed -= 1 << 32
    return packed


def _qzeros_are_symmetric(
    qzeros: torch.Tensor,
    *,
    zp_bias: int,
    use_v2_format: bool,
) -> bool:
    expected_nibble = zp_bias if use_v2_format else zp_bias - 1
    if expected_nibble < 0 or expected_nibble > 15:
        return False
    expected_word = _packed_uniform_nibble(expected_nibble)
    key = (
        qzeros.data_ptr(),
        tuple(qzeros.shape),
        tuple(qzeros.stride()),
        expected_word,
    )
    if key in _SYMMETRIC_QZEROS_CACHE:
        return True
    if bool(torch.all(qzeros == expected_word).item()):
        _SYMMETRIC_QZEROS_CACHE.add(key)
        return True
    return False


def _config_defaults_source(config: TorchW4A16Config) -> str:
    cfg = config.run_config
    return f"""comptime DEFAULT_MAX_M = {cfg.m}
comptime DEFAULT_MAX_N = {cfg.n}
comptime DEFAULT_MAX_K = {cfg.k}
comptime DEFAULT_USE_FP16 = {_bool(config.use_fp16)}

comptime DEFAULT_BM = {cfg.bm}
comptime DEFAULT_BN = {cfg.bn}
comptime DEFAULT_BK = {cfg.bk}
comptime DEFAULT_GROUP_SIZE = {cfg.group_size}
comptime DEFAULT_ZP_BIAS = 8
comptime DEFAULT_USE_QZEROS = {_bool(config.use_qzeros)}
comptime DEFAULT_ZERO_OFFSET = {config.zero_offset}
comptime DEFAULT_SMEM_PAD = {cfg.smem_pad}

comptime DEFAULT_RING_PRODUCER_WARPS = {cfg.ring_producer_warps}
comptime DEFAULT_NUM_STAGES = {cfg.ring_stages}
comptime DEFAULT_BLOCK_SWIZZLE_SCALE = {cfg.block_swizzle_scale}
comptime DEFAULT_GROUP_SIZE_M = {cfg.group_size_m}
comptime DEFAULT_USE_LDS_SWIZZLE = {_bool(cfg.use_lds_swizzle)}
comptime DEFAULT_RING_STARTUP_ALL_WARPS = {_bool(cfg.ring_startup_all_warps)}
comptime DEFAULT_LOAD_B_BY_QPACK = {_bool(cfg.load_b_by_qpack)}
comptime DEFAULT_QPACK_K_VECTOR_WIDTH = {cfg.qpack_k_vector_width}
comptime DEFAULT_DEQUANT_B_IN_BF16 = {_bool(cfg.dequant_b_in_bf16)}
comptime DEFAULT_SCALE_AFTER_GROUP = {_bool(cfg.scale_after_group)}
comptime DEFAULT_ASSUME_EVEN_K = {_bool(cfg.k % cfg.bk == 0)}
comptime DEFAULT_ASSUME_EVEN_MN = {_bool(cfg.m % cfg.bm == 0 and cfg.n % cfg.bn == 0)}
comptime DEFAULT_ASSUME_EVEN_N = {_bool(cfg.assume_even_n)}

comptime DEFAULT_USE_DECODE_KERNEL = False
comptime DEFAULT_USE_SPLITK_DECODE_KERNEL = False
comptime DEFAULT_USE_KPACKED_DECODE_KERNEL = False
comptime DEFAULT_USE_KPACKED_DOT2 = False
comptime DEFAULT_USE_WMMA16_KERNEL = False
comptime DEFAULT_USE_RING_BONLY_KERNEL = {_bool(cfg.use_ring_bonly_kernel)}
comptime DEFAULT_USE_RING_BONLY_SYNC_KERNEL = {_bool(cfg.use_ring_bonly_sync_kernel)}

comptime DEFAULT_DECODE_THREADS = {cfg.decode_threads}
comptime DEFAULT_DECODE_BLOCK_K = {cfg.decode_block_k}
comptime DEFAULT_DECODE_M_ROWS = {cfg.decode_m_rows}

comptime DEFAULT_WARPS_M = {cfg.warps_m}
comptime DEFAULT_WARPS_N = {cfg.warps_n}

comptime DEFAULT_WARMUP_ITERS = 0
comptime DEFAULT_BENCH_ITERS = 1
"""


def _package_module_source(name: str) -> str:
    text = (SOURCE_DIR / name).read_text()
    if name == "common.mojo":
        text = text.replace("from config_defaults import (", "from .config_defaults import (")
    elif name == "kernel.mojo":
        text = text.replace("from common import (", "from .common import (")
        text = text.replace("from ring_buffer import (", "from .ring_buffer import (")
    elif name == "ring_buffer.mojo":
        text = text.replace("from common import dtype_in", "from .common import dtype_in")
    return text


def _torch_op_template_source(config: TorchW4A16Config) -> str:
    dtype = "DType.float16" if config.use_fp16 else "DType.bfloat16"
    return (
        TEMPLATE.read_text()
        .replace("TileTensor[mut=True, dtype_out", f"TileTensor[mut=True, {dtype}")
        .replace("TileTensor[dtype_in", f"TileTensor[{dtype}")
        .replace("dtype=dtype_out", f"dtype={dtype}")
        .replace("dtype=dtype_in", f"dtype={dtype}")
    )


def _ensure_package(config: TorchW4A16Config) -> Path:
    pkg = CACHE_ROOT / config.key
    pkg.mkdir(parents=True, exist_ok=True)

    init_path = pkg / "__init__.mojo"
    template = _torch_op_template_source(config)
    if not init_path.exists() or init_path.read_text() != template:
        init_path.write_text(template)

    (pkg / "config_defaults.mojo").write_text(
        _config_defaults_source(config)
    )
    for name in ("common.mojo", "kernel.mojo", "ring_buffer.mojo"):
        (pkg / name).write_text(_package_module_source(name))
    return pkg


def _load_tuned_configs(path: Path = DEFAULT_TUNED_CONFIG) -> list[TorchW4A16Config]:
    configs: list[TorchW4A16Config] = []
    for item in load_tuned_configs(path, verify=False):
        try:
            configs.append(TorchW4A16Config.from_run_config(item))
        except ValueError:
            continue
    return configs


def select_ring_bonly_config(
    m: int,
    n: int,
    k: int,
    group_size: int | None = None,
    tuned_config: Path = DEFAULT_TUNED_CONFIG,
) -> TorchW4A16Config:
    cfg = select_nearest_tuned_config(
        [config.run_config for config in _load_tuned_configs(tuned_config)],
        m,
        n,
        k,
        group_size,
    )
    if cfg is not None:
        return TorchW4A16Config.from_run_config(cfg)
    return TorchW4A16Config.from_run_config(
        generic_safe_config(m, n, k, group_size or 128)
    )


def _validate_inputs(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    zp_bias: int,
) -> None:
    if a.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("a must be torch.bfloat16 or torch.float16")
    if scales.dtype != a.dtype:
        raise TypeError("scales must have the same dtype as a")
    if qweight.dtype != torch.int32:
        raise TypeError("qweight must be torch.int32 with 8 uint4 values per int32")
    if a.ndim != 2 or qweight.ndim != 2 or scales.ndim != 2:
        raise ValueError("expected a [M,K], qweight [K,N/8], scales [K/G,N]")
    if qweight.shape[0] != a.shape[1]:
        raise ValueError("qweight.shape[0] must equal A K dimension")
    if qweight.shape[1] * 8 != scales.shape[1]:
        raise ValueError("qweight.shape[1] * 8 must equal scales N dimension")
    if a.shape[1] % scales.shape[0]:
        raise ValueError("A K dimension must be divisible by scales.shape[0]")
    if qzeros is not None:
        if qzeros.dtype != torch.int32:
            raise TypeError("qzeros must be torch.int32")
        if qzeros.shape != (scales.shape[0], scales.shape[1] // 8):
            raise ValueError("qzeros must have shape [K / group_size, N / 8]")
    elif zp_bias != 8:
        raise NotImplementedError(
            "experiment Mojo W4A16 direct path currently supports zp_bias=8"
        )


def select_torch_config_for_tensors(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    tuned_config: Path = DEFAULT_TUNED_CONFIG,
    zp_bias: int = 8,
    use_v2_format: bool = False,
) -> TorchW4A16Config:
    _validate_inputs(a, qweight, scales, qzeros, zp_bias)
    symmetric_qzeros = qzeros is None or _qzeros_are_symmetric(
        qzeros, zp_bias=zp_bias, use_v2_format=use_v2_format
    )
    use_qzeros = qzeros is not None and not symmetric_qzeros
    zero_offset = 0 if use_v2_format else 1
    group_size = int(a.shape[1] // scales.shape[0])
    config = select_ring_bonly_config(
        int(a.shape[0]),
        int(scales.shape[1]),
        int(a.shape[1]),
        group_size,
        tuned_config,
    )
    return TorchW4A16Config(
        config.run_config,
        use_fp16=a.dtype == torch.float16,
        use_qzeros=use_qzeros,
        zero_offset=zero_offset if use_qzeros else 0,
    )


@lru_cache(maxsize=64)
def _custom_op(config: TorchW4A16Config):
    pkg = _ensure_package(config)
    return CustomOpLibrary(pkg).gemm_w4a16


def _run_custom_op(
    config: TorchW4A16Config,
    a: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty(
        (a.shape[0], scales.shape[1]),
        device=a.device,
        dtype=a.dtype,
    )
    _custom_op(config)(out, a, qweight, qzeros, scales)
    return out


@dataclass
class PreparedW4A16Gemm:
    """Frozen W4A16 op selection for compile/cuda-graph capture.

    All policy loading, source materialization, and CustomOpLibrary loading
    happens before this object is used.  ``call_out`` is the capture-friendly
    surface: it takes a preallocated output tensor and launches the preloaded
    custom op with no config lookup or package work.
    """

    config: TorchW4A16Config
    op: Any
    default_qzeros: torch.Tensor

    def qzeros_arg(self, qzeros: torch.Tensor | None) -> torch.Tensor:
        if qzeros is not None and self.config.use_qzeros:
            return qzeros
        return self.default_qzeros

    def empty_output(self, a: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        return torch.empty(
            (a.shape[0], scales.shape[1]),
            device=a.device,
            dtype=a.dtype,
        )

    def call_out(
        self,
        out: torch.Tensor,
        a: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.op(out, a, qweight, self.qzeros_arg(qzeros), scales)
        return out

    def __call__(
        self,
        a: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.empty_output(a, scales)
        return self.call_out(out, a, qweight, scales, qzeros)

    def warmup(
        self,
        a: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self(a, qweight, scales, qzeros)
        torch.cuda.synchronize()
        return out


def prepare_w4a16_gemm_runner(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    tuned_config: Path = DEFAULT_TUNED_CONFIG,
    zp_bias: int = 8,
    use_v2_format: bool = False,
) -> PreparedW4A16Gemm:
    config = select_torch_config_for_tensors(
        a,
        qweight,
        scales,
        qzeros,
        tuned_config=tuned_config,
        zp_bias=zp_bias,
        use_v2_format=use_v2_format,
    )
    default_qzeros = (
        qzeros
        if config.use_qzeros and qzeros is not None
        else torch.empty(
            (scales.shape[0], scales.shape[1] // 8),
            device=qweight.device,
            dtype=qweight.dtype,
        )
    )
    return PreparedW4A16Gemm(
        config=config,
        op=_custom_op(config),
        default_qzeros=default_qzeros,
    )


@lru_cache(maxsize=64)
def _compiled_runner(config: TorchW4A16Config):
    op = _custom_op(config)

    @torch.compile
    def run(
        a: torch.Tensor,
        qweight: torch.Tensor,
        qzeros: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.empty(
            (a.shape[0], scales.shape[1]),
            device=a.device,
            dtype=a.dtype,
        )
        op(out, a, qweight, qzeros, scales)
        return out

    return run


def make_w4a16_gemm_runner(
    config: TorchW4A16Config,
    *,
    use_torch_compile: bool = True,
):
    if use_torch_compile:
        return _compiled_runner(config)

    def run(
        a: torch.Tensor,
        qweight: torch.Tensor,
        qzeros: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        return _run_custom_op(config, a, qweight, qzeros, scales)

    return run


def w4a16_gemm(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    tuned_config: Path = DEFAULT_TUNED_CONFIG,
    zp_bias: int = 8,
    use_v2_format: bool = False,
    use_torch_compile: bool = True,
) -> torch.Tensor:
    torch_config = select_torch_config_for_tensors(
        a,
        qweight,
        scales,
        qzeros,
        tuned_config=tuned_config,
        zp_bias=zp_bias,
        use_v2_format=use_v2_format,
    )
    qzeros_arg = (
        qzeros
        if torch_config.use_qzeros and qzeros is not None
        else torch.empty(
            (scales.shape[0], scales.shape[1] // 8),
            device=qweight.device,
            dtype=qweight.dtype,
        )
    )
    return make_w4a16_gemm_runner(
        torch_config,
        use_torch_compile=use_torch_compile,
    )(a, qweight, qzeros_arg, scales)


__all__ = [
    "PreparedW4A16Gemm",
    "TorchW4A16Config",
    "make_w4a16_gemm_runner",
    "prepare_w4a16_gemm_runner",
    "select_torch_config_for_tensors",
    "select_ring_bonly_config",
    "w4a16_gemm",
]
