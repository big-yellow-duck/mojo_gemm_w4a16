#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch

from torch_api import select_torch_config_for_tensors, w4a16_gemm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test the Mojo W4A16 API.")
    parser.add_argument("--m", type=int, default=80)
    parser.add_argument("--n", type=int, default=5120)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-compile", type=int, choices=(0, 1), default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.n % 8:
        raise ValueError("N must be divisible by 8")
    if args.k % args.group_size:
        raise ValueError("K must be divisible by group_size")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    torch.manual_seed(0)
    a = torch.randn((args.m, args.k), device=args.device, dtype=dtype)
    qweight = torch.randint(
        -(1 << 31),
        (1 << 31) - 1,
        (args.k, args.n // 8),
        device=args.device,
        dtype=torch.int32,
    )
    scales = torch.randn(
        (args.k // args.group_size, args.n),
        device=args.device,
        dtype=dtype,
    )

    cfg = select_torch_config_for_tensors(
        a, qweight, scales, group_size=args.group_size
    )
    out = w4a16_gemm(
        a,
        qweight,
        scales,
        group_size=args.group_size,
        use_torch_compile=bool(args.torch_compile),
    )
    torch.accelerator.synchronize()
    print(
        "SMOKE_OK",
        f"cfg={cfg.key}",
        f"shape={tuple(out.shape)}",
        f"dtype={out.dtype}",
        f"finite={torch.isfinite(out.float()).all().item()}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
