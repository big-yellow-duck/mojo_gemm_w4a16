#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

import runtime


MojoRunConfig = runtime.MojoRunConfig


def _infer_group_size(
    a: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> int:
    if group_size > 0:
        return group_size
    if a.ndim != 2 or scales.ndim != 2:
        raise ValueError("expected a [M,K] and scales [K/G,N]")
    groups = int(scales.shape[0])
    if groups <= 0:
        raise ValueError("scales must have at least one group")
    k = int(a.shape[1])
    if k % groups:
        raise ValueError(
            f"cannot infer group_size: K={k} is not divisible by scales rows={groups}"
        )
    return k // groups


def _dummy_qzeros(
    qweight: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(
        (scales.shape[0], scales.shape[1] // 8),
        device=qweight.device,
        dtype=qweight.dtype,
    )


def _dummy_qweight_kpacked(qweight: torch.Tensor) -> torch.Tensor:
    return torch.empty((1,), device=qweight.device, dtype=qweight.dtype)


def select_torch_config_for_tensors(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    group_size: int = 0,
    zp_bias: int = 8,
    use_v2_format: bool = False,
) -> MojoRunConfig:
    effective_group_size = _infer_group_size(a, scales, group_size)
    return runtime.select_config_for_tensors(
        a,
        qweight,
        scales,
        qzeros,
        effective_group_size,
        zp_bias,
        use_v2_format,
    )


@dataclass
class PreparedW4A16Gemm:
    config: MojoRunConfig
    group_size: int
    zp_bias: int
    use_v2_format: bool
    has_qzeros: bool
    default_qzeros: torch.Tensor
    prepared_qweight_ptr: int
    prepared_qweight_kpacked: torch.Tensor

    def qzeros_arg(self, qzeros: torch.Tensor | None) -> tuple[torch.Tensor, bool]:
        if qzeros is not None:
            return qzeros, True
        return self.default_qzeros, self.has_qzeros

    def qweight_kpacked_arg(self, qweight: torch.Tensor) -> torch.Tensor:
        if qweight.data_ptr() == self.prepared_qweight_ptr:
            return self.prepared_qweight_kpacked
        return _dummy_qweight_kpacked(qweight)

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
        qzeros_arg, has_qzeros = self.qzeros_arg(qzeros)
        runtime.mojo_w4a16_gemm_out_impl(
            out,
            a,
            qweight,
            self.qweight_kpacked_arg(qweight),
            scales,
            qzeros_arg,
            self.group_size,
            self.zp_bias,
            has_qzeros,
            self.use_v2_format,
        )
        return out

    def __call__(
        self,
        a: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qzeros_arg, has_qzeros = self.qzeros_arg(qzeros)
        return runtime.mojo_w4a16_gemm_impl(
            a,
            qweight,
            self.qweight_kpacked_arg(qweight),
            scales,
            qzeros_arg,
            self.group_size,
            self.zp_bias,
            has_qzeros,
            self.use_v2_format,
        )

    def warmup(
        self,
        a: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self(a, qweight, scales, qzeros)
        torch.accelerator.synchronize()
        return out


def prepare_w4a16_gemm_runner(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    group_size: int = 0,
    zp_bias: int = 8,
    use_v2_format: bool = False,
) -> PreparedW4A16Gemm:
    effective_group_size = _infer_group_size(a, scales, group_size)
    config = runtime.select_config_for_tensors(
        a,
        qweight,
        scales,
        qzeros,
        effective_group_size,
        zp_bias,
        use_v2_format,
    )
    runtime.prepare_mojo_w4a16_gemm(
        a,
        qweight,
        scales,
        qzeros,
        effective_group_size,
        zp_bias,
        use_v2_format,
    )
    qweight_kpacked = (
        runtime.get_qweight_kpacked(config, qweight)
        if config.variant in ("kpacked_dot2", "wmma16")
        else _dummy_qweight_kpacked(qweight)
    )
    return PreparedW4A16Gemm(
        config=config,
        group_size=effective_group_size,
        zp_bias=zp_bias,
        use_v2_format=use_v2_format,
        has_qzeros=qzeros is not None,
        default_qzeros=qzeros if qzeros is not None else _dummy_qzeros(qweight, scales),
        prepared_qweight_ptr=qweight.data_ptr(),
        prepared_qweight_kpacked=qweight_kpacked,
    )


def make_w4a16_gemm_runner(
    config: MojoRunConfig,
    *,
    use_torch_compile: bool = True,
) -> Any:
    del use_torch_compile

    def run(
        a: torch.Tensor,
        qweight: torch.Tensor,
        qzeros: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        return runtime.mojo_w4a16_gemm_impl(
            a,
            qweight,
            _dummy_qweight_kpacked(qweight),
            scales,
            qzeros,
            config.group_size,
            config.zp_bias,
            config.use_qzeros,
            False,
        )

    return run


def w4a16_gemm(
    a: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None = None,
    *,
    group_size: int = 0,
    zp_bias: int = 8,
    use_v2_format: bool = False,
    use_torch_compile: bool = True,
) -> torch.Tensor:
    del use_torch_compile
    effective_group_size = _infer_group_size(a, scales, group_size)
    qzeros_arg = qzeros if qzeros is not None else _dummy_qzeros(qweight, scales)
    return runtime.mojo_w4a16_gemm_impl(
        a,
        qweight,
        _dummy_qweight_kpacked(qweight),
        scales,
        qzeros_arg,
        effective_group_size,
        zp_bias,
        qzeros is not None,
        use_v2_format,
    )


__all__ = [
    "MojoRunConfig",
    "PreparedW4A16Gemm",
    "make_w4a16_gemm_runner",
    "prepare_w4a16_gemm_runner",
    "select_torch_config_for_tensors",
    "w4a16_gemm",
]
