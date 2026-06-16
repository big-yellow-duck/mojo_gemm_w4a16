#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from torch_api import DEFAULT_TUNED_CONFIG, w4a16_gemm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test the Mojo W4A16 PyTorch API.")
    parser.add_argument("--m", type=int, default=80)
    parser.add_argument("--n", type=int, default=5120)
    parser.add_argument("--k", type=int, default=5120)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--policy", type=Path, default=DEFAULT_TUNED_CONFIG)
    parser.add_argument("--torch-compile", type=int, choices=(0, 1), default=1)
    parser.add_argument("--asymmetric-qzeros", type=int, choices=(0, 1), default=0)
    return parser.parse_args()


def packed_uniform_nibble(nibble: int) -> int:
    word = 0
    for shift in range(0, 32, 4):
        word |= (nibble & 0xF) << shift
    if word >= 1 << 31:
        word -= 1 << 32
    return word


def main() -> int:
    args = parse_args()
    if args.n % 8:
        raise ValueError("N must be divisible by 8")
    if args.k % args.group_size:
        raise ValueError("K must be divisible by group size")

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
    qzeros = None
    if args.asymmetric_qzeros:
        qzeros = torch.full(
            (args.k // args.group_size, args.n // 8),
            packed_uniform_nibble(6),
            device=args.device,
            dtype=torch.int32,
        )

    out = w4a16_gemm(
        a,
        qweight,
        scales,
        qzeros,
        tuned_config=args.policy,
        use_torch_compile=bool(args.torch_compile),
    )
    torch.cuda.synchronize()
    print(
        "SMOKE_OK",
        f"shape={tuple(out.shape)}",
        f"dtype={out.dtype}",
        f"finite={torch.isfinite(out.float()).all().item()}",
        f"compile={args.torch_compile}",
        f"asym_qzeros={args.asymmetric_qzeros}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
