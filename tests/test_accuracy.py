#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch

import runtime
from torch_api import select_torch_config_for_tensors, w4a16_gemm


POLICY_DIR = Path(__file__).resolve().parents[1] / "policies"
SHIFTS = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], dtype=torch.int32)


@dataclass(frozen=True)
class PolicyCase:
    path: Path
    m: int
    n: int
    k: int
    group_size: int
    dtype: torch.dtype
    dtype_name: str
    device_name: str
    expected_variant: str
    label: str = ""
    runtime_m: int | None = None

    @property
    def id(self) -> str:
        suffix = f"-{self.label}" if self.label else ""
        runtime_m = f"-runM{self.runtime_m}" if self.runtime_m is not None else ""
        return (
            f"{self.dtype_name}-M{self.m}-N{self.n}-K{self.k}"
            f"-G{self.group_size}-{self.expected_variant}{suffix}{runtime_m}"
        )


def _unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    shifts = SHIFTS.to(packed.device)
    return (packed.unsqueeze(-1) >> shifts) & 0xF


def reference_w4a16(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    group_size: int = 128,
    zp_bias: int = 8,
    use_v2_format: bool = False,
) -> torch.Tensor:
    _m, k = a.shape
    n = qweight.shape[1] * 8
    groups = k // group_size
    accum_dtype = torch.float32

    weights = _unpack_int4(qweight).reshape(k, n).to(accum_dtype)
    scales_expanded = (
        scales.unsqueeze(1)
        .expand(groups, group_size, n)
        .reshape(k, n)
        .to(accum_dtype)
    )

    if qzeros is None:
        zeros = torch.full((k, n), zp_bias, device=a.device, dtype=accum_dtype)
    else:
        zero_offset = 0 if use_v2_format else 1
        zeros = (
            _unpack_int4(qzeros)
            .unsqueeze(1)
            .expand(groups, group_size, n)
            .reshape(k, n)
            .to(accum_dtype)
            + zero_offset
        )

    deq_weight = (weights - zeros) * scales_expanded
    return (a.to(accum_dtype) @ deq_weight).to(a.dtype)


def _make_inputs(
    *,
    m: int,
    n: int,
    k: int,
    group_size: int,
    dtype: torch.dtype,
    asymmetric: bool = False,
    seed: int = 123,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    device = torch.accelerator.current_accelerator()
    a = torch.randn((m, k), device=device, dtype=dtype)
    qweight = torch.randint(
        -(1 << 31),
        (1 << 31) - 1,
        (k, n // 8),
        device=device,
        dtype=torch.int32,
    )
    scales = torch.randn((k // group_size, n), device=device, dtype=dtype)
    qzeros = None
    if asymmetric:
        qzeros = torch.randint(
            0,
            16,
            (k // group_size, n // 8),
            device=device,
            dtype=torch.int32,
        )
        packed = torch.zeros_like(qzeros)
        for lane in range(8):
            packed |= (qzeros & 0xF) << (lane * 4)
        qzeros = packed
    return {"a": a, "qweight": qweight, "scales": scales, "qzeros": qzeros}


def _dtype_from_policy(value: str) -> torch.dtype:
    if value == "bf16_w4a16":
        return torch.bfloat16
    if value == "fp16_w4a16":
        return torch.float16
    raise ValueError(f"unsupported policy dtype: {value}")


def _policy_cases() -> list[PolicyCase]:
    cases: list[PolicyCase] = []
    for path in sorted(POLICY_DIR.glob("*.json")):
        payload = json.loads(path.read_text())
        metadata = payload["metadata"]
        configs = payload.get("configs", {})
        if not configs:
            continue
        m_key = min(configs, key=lambda key: int(key))
        item = configs[m_key]
        dtype_name = str(metadata["dtype"])
        cases.append(
            PolicyCase(
                path=path,
                m=int(m_key),
                n=int(metadata["n"]),
                k=int(metadata["k"]),
                group_size=int(metadata["group"]),
                dtype=_dtype_from_policy(dtype_name),
                dtype_name=dtype_name,
                device_name=str(metadata["device_name"]),
                expected_variant=str(item.get("variant", "ring")),
            )
        )
    return cases


def _policy_variant_cases(dtype_name_filter: str) -> list[PolicyCase]:
    cases: list[PolicyCase] = []
    for path in sorted(POLICY_DIR.glob("*.json")):
        payload = json.loads(path.read_text())
        metadata = payload["metadata"]
        dtype_name = str(metadata["dtype"])
        if dtype_name != dtype_name_filter:
            continue
        configs = payload.get("configs", {})
        if not configs:
            continue
        first_bucket_by_variant: dict[str, tuple[int, dict[str, Any]]] = {}
        for m_key, item in sorted(configs.items(), key=lambda pair: int(pair[0])):
            variant = str(item.get("variant", "ring"))
            first_bucket_by_variant.setdefault(variant, (int(m_key), item))
        for variant, (m, _item) in sorted(first_bucket_by_variant.items()):
            cases.append(
                PolicyCase(
                    path=path,
                    m=m,
                    n=int(metadata["n"]),
                    k=int(metadata["k"]),
                    group_size=int(metadata["group"]),
                    dtype=_dtype_from_policy(dtype_name),
                    dtype_name=dtype_name,
                    device_name=str(metadata["device_name"]),
                    expected_variant=variant,
                    label="variant",
                )
            )
    return cases


def _policy_config_cases(
    dtype_name_filter: str,
    *,
    label: str,
    max_runtime_m: int | None = None,
) -> list[PolicyCase]:
    cases: list[PolicyCase] = []
    for path in sorted(POLICY_DIR.glob("*.json")):
        payload = json.loads(path.read_text())
        metadata = payload["metadata"]
        dtype_name = str(metadata["dtype"])
        if dtype_name != dtype_name_filter:
            continue
        configs = payload.get("configs", {})
        for m_key, item in sorted(configs.items(), key=lambda pair: int(pair[0])):
            m = int(m_key)
            runtime_m = min(m, max_runtime_m) if max_runtime_m is not None else None
            cases.append(
                PolicyCase(
                    path=path,
                    m=m,
                    n=int(metadata["n"]),
                    k=int(metadata["k"]),
                    group_size=int(metadata["group"]),
                    dtype=_dtype_from_policy(dtype_name),
                    dtype_name=dtype_name,
                    device_name=str(metadata["device_name"]),
                    expected_variant=str(item.get("variant", "ring")),
                    label=label,
                    runtime_m=runtime_m,
                )
            )
    return cases


POLICY_CASES = _policy_cases()
BF16_POLICY_VARIANT_CASES = _policy_variant_cases("bf16_w4a16")
FP16_POLICY_VARIANT_CASES = _policy_variant_cases("fp16_w4a16")
BF16_POLICY_CONFIG_CASES = _policy_config_cases(
    "bf16_w4a16",
    label="config",
    max_runtime_m=1024,
)


def _force_policy_device_name(device_name: str) -> None:
    runtime._POLICY_DEVICE_NAME_CACHE = device_name  # noqa: SLF001


def _default_max_abs_tol(dtype: torch.dtype) -> float:
    return 5.0 if dtype == torch.bfloat16 else 3.0


def _policy_max_abs_tol(dtype: torch.dtype) -> float:
    return 20.0 if dtype == torch.bfloat16 else _default_max_abs_tol(dtype)


def _accuracy_result(
    got: torch.Tensor,
    expected: torch.Tensor,
    *,
    cfg: runtime.MojoRunConfig,
    max_abs_tol: float,
) -> dict[str, float]:
    abs_diff = (got.float() - expected.float()).abs()
    cosine = torch.nn.functional.cosine_similarity(
        got.float().flatten().unsqueeze(0),
        expected.float().flatten().unsqueeze(0),
    ).item()
    result = {
        "max_abs_err": float(abs_diff.max().item()),
        "mean_abs_err": float(abs_diff.mean().item()),
        "cosine": float(cosine),
    }
    assert torch.isfinite(got.float()).all()
    assert result["cosine"] > 0.999, (cfg, result)
    assert result["max_abs_err"] < max_abs_tol, (cfg, result)
    return result


def _dummy_qzeros(qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return torch.empty(
        (scales.shape[0], scales.shape[1] // 8),
        device=qweight.device,
        dtype=qweight.dtype,
    )


def _run_forced_config(
    cfg: runtime.MojoRunConfig,
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
) -> torch.Tensor:
    qzeros_arg = qzeros if qzeros is not None else _dummy_qzeros(qweight, scales)
    qweight_kpacked = runtime.get_qweight_kpacked(cfg, qweight)
    out_storage = torch.empty(
        (max(a.shape[0], cfg.m), qweight.shape[1] * 8),
        dtype=a.dtype,
        device=a.device,
    )
    module = runtime._load_extension(cfg)  # noqa: SLF001
    partial_scratch = runtime._get_partial_scratch(cfg, module, a)  # noqa: SLF001
    runner = runtime._get_runner(module, a)  # noqa: SLF001
    module_file = getattr(module, "__file__", None)
    if module_file is None:
        raise RuntimeError(f"Mojo W4A16 module {module.__name__} has no file")
    runtime._load_hip_launch_shim().launch(  # noqa: SLF001
        str(module_file),
        int(runner),
        runtime._current_stream_ptr(a),  # noqa: SLF001
        out_storage,
        a,
        qweight,
        qweight_kpacked,
        qzeros_arg,
        scales,
        partial_scratch,
    )
    return out_storage[: a.shape[0]]


def _check_accuracy(
    *,
    m: int,
    n: int,
    k: int,
    group_size: int,
    dtype: torch.dtype,
    asymmetric: bool = False,
    max_abs_tol: float | None = None,
) -> dict[str, float]:
    inputs = _make_inputs(
        m=m,
        n=n,
        k=k,
        group_size=group_size,
        dtype=dtype,
        asymmetric=asymmetric,
    )
    a = inputs["a"]
    qweight = inputs["qweight"]
    scales = inputs["scales"]
    qzeros = inputs["qzeros"]

    cfg = select_torch_config_for_tensors(
        a, qweight, scales, qzeros, group_size=group_size, use_v2_format=True
    )
    got = w4a16_gemm(
        a,
        qweight,
        scales,
        qzeros,
        group_size=group_size,
        use_v2_format=True,
        use_torch_compile=False,
    )
    torch.accelerator.synchronize()
    expected = reference_w4a16(
        a,
        qweight,
        scales,
        qzeros,
        group_size=group_size,
        use_v2_format=True,
    )
    assert got.shape == (m, n)
    assert got.dtype == dtype
    return _accuracy_result(
        got,
        expected,
        cfg=cfg,
        max_abs_tol=max_abs_tol
        if max_abs_tol is not None
        else _default_max_abs_tol(dtype),
    )


def _check_policy_accuracy(case: PolicyCase) -> dict[str, float]:
    _force_policy_device_name(case.device_name)
    runtime_m = case.runtime_m if case.runtime_m is not None else case.m
    inputs = _make_inputs(
        m=runtime_m,
        n=case.n,
        k=case.k,
        group_size=case.group_size,
        dtype=case.dtype,
    )
    a = inputs["a"]
    qweight = inputs["qweight"]
    scales = inputs["scales"]
    qzeros = inputs["qzeros"]
    configs = runtime._load_policy_config(  # noqa: SLF001
        str(case.path),
        device_name=case.device_name,
        dtype=case.dtype_name,
        op_name="awq_gemm",
        n=case.n,
        k=case.k,
        group_size=case.group_size,
    )
    cfg = configs[case.m]
    cfg = runtime._with_runtime_options(  # noqa: SLF001
        cfg,
        use_fp16=case.dtype == torch.float16,
        zp_bias=8,
        use_qzeros=qzeros is not None,
        zero_offset=0,
    )
    got = _run_forced_config(cfg, a, qweight, scales, qzeros)
    torch.accelerator.synchronize()
    assert cfg.variant == case.expected_variant
    assert cfg.m == case.m
    expected = reference_w4a16(
        a,
        qweight,
        scales,
        qzeros,
        group_size=case.group_size,
        use_v2_format=True,
    )
    assert got.shape == (runtime_m, case.n)
    assert got.dtype == case.dtype
    return _accuracy_result(
        got,
        expected,
        cfg=cfg,
        max_abs_tol=_policy_max_abs_tol(case.dtype),
    )


def test_reference_known_cpu() -> None:
    a = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    qweight = torch.tensor([[0x11111111], [0x11111111], [0], [0]], dtype=torch.int32)
    scales = torch.ones((2, 8), dtype=torch.float32)
    scales[1, :] = 2.0
    out = reference_w4a16(a, qweight, scales, group_size=2, zp_bias=8)
    expected = torch.full((1, 8), -133.0, dtype=torch.float32)
    torch.testing.assert_close(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm/CUDA torch")
def test_mojo_accuracy_bf16_small() -> None:
    _check_accuracy(m=1, n=64, k=128, group_size=128, dtype=torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm/CUDA torch")
def test_mojo_accuracy_fp16_small() -> None:
    _check_accuracy(m=2, n=64, k=128, group_size=128, dtype=torch.float16)


@pytest.mark.parametrize("case", POLICY_CASES, ids=lambda case: case.id)
def test_policy_config_selects_expected_variant(case: PolicyCase) -> None:
    configs = runtime._load_policy_config(  # noqa: SLF001
        str(case.path),
        device_name=case.device_name,
        dtype=case.dtype_name,
        op_name="awq_gemm",
        n=case.n,
        k=case.k,
        group_size=case.group_size,
    )
    assert case.m in configs
    assert configs[case.m].variant == case.expected_variant


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm/CUDA torch")
@pytest.mark.parametrize("case", POLICY_CASES, ids=lambda case: case.id)
def test_mojo_accuracy_policy_cases(case: PolicyCase) -> None:
    _check_policy_accuracy(case)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm/CUDA torch")
@pytest.mark.parametrize("case", BF16_POLICY_VARIANT_CASES, ids=lambda case: case.id)
def test_mojo_accuracy_bf16_policy_variants(case: PolicyCase) -> None:
    _check_policy_accuracy(case)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm/CUDA torch")
@pytest.mark.parametrize("case", FP16_POLICY_VARIANT_CASES, ids=lambda case: case.id)
def test_mojo_accuracy_fp16_policy_variants(case: PolicyCase) -> None:
    _check_policy_accuracy(case)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm/CUDA torch")
@pytest.mark.parametrize("case", BF16_POLICY_CONFIG_CASES, ids=lambda case: case.id)
def test_mojo_accuracy_bf16_policy_configs(case: PolicyCase) -> None:
    _check_policy_accuracy(case)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mojo W4A16 accuracy test.")
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--asymmetric", action="store_true")
    parser.add_argument(
        "--policy-cases",
        action="store_true",
        help="Run accuracy across the smallest M bucket of every JSON policy.",
    )
    parser.add_argument(
        "--bf16-policy-variants",
        action="store_true",
        help="Run bf16 accuracy across every variant present in every JSON policy.",
    )
    parser.add_argument(
        "--fp16-policy-variants",
        action="store_true",
        help="Run fp16 accuracy across every variant present in every JSON policy.",
    )
    parser.add_argument(
        "--bf16-policy-configs",
        action="store_true",
        help="Run bf16 accuracy across every tuned config in every JSON policy.",
    )
    parser.add_argument(
        "--max-m",
        type=int,
        default=1024,
        help=(
            "Maximum runtime M for policy config sweeps. The selected tuned "
            "bucket is still verified, but runtime M is capped to limit memory."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.policy_cases:
        for case in POLICY_CASES:
            result = _check_policy_accuracy(case)
            print(
                "POLICY_ACCURACY_OK",
                case.id,
                f"max_abs_err={result['max_abs_err']:.6f}",
                f"mean_abs_err={result['mean_abs_err']:.6f}",
                f"cosine={result['cosine']:.8f}",
            )
        return 0
    if args.bf16_policy_variants:
        for case in BF16_POLICY_VARIANT_CASES:
            result = _check_policy_accuracy(case)
            print(
                "BF16_POLICY_VARIANT_ACCURACY_OK",
                case.id,
                f"max_abs_err={result['max_abs_err']:.6f}",
                f"mean_abs_err={result['mean_abs_err']:.6f}",
                f"cosine={result['cosine']:.8f}",
            )
        return 0
    if args.fp16_policy_variants:
        for case in FP16_POLICY_VARIANT_CASES:
            result = _check_policy_accuracy(case)
            print(
                "FP16_POLICY_VARIANT_ACCURACY_OK",
                case.id,
                f"max_abs_err={result['max_abs_err']:.6f}",
                f"mean_abs_err={result['mean_abs_err']:.6f}",
                f"cosine={result['cosine']:.8f}",
            )
        return 0
    if args.bf16_policy_configs:
        cases = _policy_config_cases(
            "bf16_w4a16",
            label="config",
            max_runtime_m=args.max_m,
        )
        for case in cases:
            result = _check_policy_accuracy(case)
            print(
                "BF16_POLICY_CONFIG_ACCURACY_OK",
                case.id,
                f"max_abs_err={result['max_abs_err']:.6f}",
                f"mean_abs_err={result['mean_abs_err']:.6f}",
                f"cosine={result['cosine']:.8f}",
            )
        return 0

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    result = _check_accuracy(
        m=args.m,
        n=args.n,
        k=args.k,
        group_size=args.group_size,
        dtype=dtype,
        asymmetric=args.asymmetric,
    )
    print(
        "ACCURACY_OK",
        f"max_abs_err={result['max_abs_err']:.6f}",
        f"mean_abs_err={result['mean_abs_err']:.6f}",
        f"cosine={result['cosine']:.8f}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
