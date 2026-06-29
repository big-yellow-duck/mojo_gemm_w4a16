#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

import runtime
from torch_api import prepare_w4a16_gemm_runner, select_torch_config_for_tensors


POLICY_DIR = Path(__file__).resolve().parents[1] / "policies"


def _accelerator_device() -> torch.device:
    return torch.accelerator.current_accelerator()


def _dtype(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"unsupported dtype: {name}")


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float16:
        return "fp16_w4a16"
    if dtype == torch.bfloat16:
        return "bf16_w4a16"
    raise ValueError(f"unsupported dtype: {dtype}")


def _make_inputs(
    *,
    m: int,
    n: int,
    k: int,
    group_size: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(123)
    device = _accelerator_device()
    a = torch.randn((m, k), device=device, dtype=dtype)
    qweight = torch.randint(
        -(1 << 31),
        (1 << 31) - 1,
        (k, n // 8),
        device=device,
        dtype=torch.int32,
    )
    scales = torch.randn((k // group_size, n), device=device, dtype=dtype)
    return a, qweight, scales


def _first_policy_for_dtype(dtype_name: str) -> Path | None:
    for path in sorted(POLICY_DIR.glob(f"*,dtype={dtype_name},op=awq_gemm.json")):
        return path
    return None


def run_direct_op(
    *,
    m: int,
    n: int,
    k: int,
    group_size: int,
    dtype: torch.dtype,
    expected_variant: str | None = None,
    expected_policy_file: Path | None = None,
) -> tuple[runtime.MojoRunConfig, torch.Tensor]:
    if expected_policy_file is not None:
        payload = json.loads(expected_policy_file.read_text())
        runtime._POLICY_DEVICE_NAME_CACHE = payload["metadata"]["device_name"]  # noqa: SLF001

    a, qweight, scales = _make_inputs(
        m=m,
        n=n,
        k=k,
        group_size=group_size,
        dtype=dtype,
    )

    cfg = select_torch_config_for_tensors(
        a, qweight, scales, group_size=group_size
    )
    if expected_variant and cfg.variant != expected_variant:
        raise AssertionError(
            f"expected variant {expected_variant}, selected {cfg.variant}"
        )
    if expected_policy_file and not expected_policy_file.exists():
        raise AssertionError(f"expected policy file missing: {expected_policy_file}")

    runner = prepare_w4a16_gemm_runner(a, qweight, scales, group_size=group_size)
    out = runner(a, qweight, scales)
    torch.accelerator.synchronize()

    if out.shape != (m, n):
        raise AssertionError(f"unexpected output shape: {tuple(out.shape)}")
    if out.dtype != dtype:
        raise AssertionError(f"unexpected output dtype: {out.dtype}")
    if not bool(torch.isfinite(out.float()).all().item()):
        raise AssertionError("output contains non-finite values")
    return cfg, out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm/CUDA torch")
def test_direct_op_smoke() -> None:
    cfg, out = run_direct_op(
        m=1,
        n=64,
        k=128,
        group_size=128,
        dtype=torch.bfloat16,
    )
    assert cfg.variant
    assert out.numel() == 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--expected-variant")
    parser.add_argument("--expected-policy-file", type=Path)
    parser.add_argument(
        "--first-policy-for-dtype",
        action="store_true",
        help="Use the first bundled policy for the selected dtype.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dtype = _dtype(args.dtype)
    expected_policy_file = args.expected_policy_file
    if args.first_policy_for_dtype:
        expected_policy_file = _first_policy_for_dtype(_dtype_name(dtype))
        if expected_policy_file is None:
            raise FileNotFoundError(f"no bundled policy for dtype={args.dtype}")
        payload = json.loads(expected_policy_file.read_text())
        configs = payload["configs"]
        m_key = min(configs, key=lambda key: int(key))
        args.m = int(m_key)
        args.n = int(payload["metadata"]["n"])
        args.k = int(payload["metadata"]["k"])
        args.group_size = int(payload["metadata"]["group"])
        args.expected_variant = str(configs[m_key].get("variant", "ring"))

    cfg, out = run_direct_op(
        m=args.m,
        n=args.n,
        k=args.k,
        group_size=args.group_size,
        dtype=dtype,
        expected_variant=args.expected_variant,
        expected_policy_file=expected_policy_file,
    )
    print(
        "direct_op:ok",
        f"cfg={cfg.key}",
        f"shape={tuple(out.shape)}",
        f"dtype={out.dtype}",
        f"sum={float(out.float().sum().item())}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
