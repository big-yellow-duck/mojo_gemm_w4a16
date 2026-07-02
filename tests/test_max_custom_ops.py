from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from max.driver import Accelerator, Buffer, CPU, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops


def _make_w4a16_qweight(k: int, n: int) -> np.ndarray:
    qweight = np.zeros((k, n // 8), dtype=np.uint32)
    for row in range(k):
        for col in range(n):
            nibble = (row * 3 + col * 5) & 0xF
            qweight[row, col // 8] |= np.uint32(nibble << ((col & 7) * 4))
    return qweight.view(np.int32)


def _w4a16_to_gptq_bytes(qweight: np.ndarray, k: int, n: int) -> np.ndarray:
    raw = np.zeros((k // 8, n), dtype=np.uint32)
    qweight_u32 = qweight.view(np.uint32)
    for row in range(k):
        raw_row = row // 8
        k_lane = row & 7
        for col in range(n):
            packed = qweight_u32[row, col // 8]
            nibble = (packed >> np.uint32((col & 7) * 4)) & np.uint32(0xF)
            raw[raw_row, col] |= nibble << np.uint32(k_lane * 4)
    return raw.view(np.uint8).reshape(k // 2, n)


def _dequant_w4a16(qweight: np.ndarray, scales: np.ndarray) -> np.ndarray:
    k, n_packs = qweight.shape
    n = n_packs * 8
    group_size = k // scales.shape[0]
    qweight_u32 = qweight.view(np.uint32)
    out = np.zeros((k, n), dtype=np.float32)
    for row in range(k):
        group = row // group_size
        for col in range(n):
            packed = qweight_u32[row, col // 8]
            nibble = (packed >> np.uint32((col & 7) * 4)) & np.uint32(0xF)
            out[row, col] = (float(nibble) - 8.0) * float(scales[group, col])
    return out


def _packed_qzeros(shape: tuple[int, int], value: int = 0x88888888) -> np.ndarray:
    return np.full(shape, value, dtype=np.uint32).view(np.int32)


def test_gemm_w4a16_custom_op_smoke() -> None:
    if accelerator_count() == 0:
        pytest.skip("gemm_w4a16 MAX custom op smoke test requires a GPU")

    kernels = Path(__file__).resolve().parents[1] / "max_custom_ops"
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)

    m = 1
    k = 128
    n = 64
    group_size = 128

    with Graph(
        "gemm_w4a16_custom_op_smoke",
        input_types=[
            TensorType(DType.bfloat16, (m, k), device=device_ref),
            TensorType(DType.int32, (k, n // 8), device=device_ref),
            TensorType(DType.int32, (k // group_size, n // 8), device=device_ref),
            TensorType(DType.bfloat16, (k // group_size, n), device=device_ref),
        ],
        custom_extensions=[kernels],
    ) as graph:
        a, qweight, qzeros, scales = graph.inputs
        out = ops.custom(
            name="gemm_w4a16",
            device=device_ref,
            values=[a.tensor, qweight.tensor, qzeros.tensor, scales.tensor],
            out_types=[TensorType(DType.bfloat16, (m, n), device=device_ref)],
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[device])
    model = session.load(graph)

    a_buf = Buffer.from_dlpack(torch.zeros((m, k), dtype=torch.bfloat16)).to(
        device
    )
    qweight_buf = Buffer.from_numpy(np.zeros((k, n // 8), dtype=np.int32)).to(
        device
    )
    qzeros_buf = Buffer.from_numpy(
        np.full((k // group_size, n // 8), 0x77777777, dtype=np.int32)
    ).to(device)
    scales_buf = Buffer.from_dlpack(
        torch.ones((k // group_size, n), dtype=torch.bfloat16)
    ).to(device)

    result = model.execute(a_buf, qweight_buf, qzeros_buf, scales_buf)[0]
    assert isinstance(result, Buffer)
    result_np = torch.from_dlpack(result.to(CPU())).float().numpy()
    assert result_np.shape == (m, n)


def test_gemm_w4a16_fp16_custom_op_smoke() -> None:
    if accelerator_count() == 0:
        pytest.skip("gemm_w4a16_fp16 MAX custom op smoke test requires a GPU")

    kernels = Path(__file__).resolve().parents[1] / "max_custom_ops"
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)

    m = 1
    k = 128
    n = 64
    group_size = 128

    with Graph(
        "gemm_w4a16_fp16_custom_op_smoke",
        input_types=[
            TensorType(DType.float16, (m, k), device=device_ref),
            TensorType(DType.int32, (k, n // 8), device=device_ref),
            TensorType(DType.int32, (k // group_size, n // 8), device=device_ref),
            TensorType(DType.float16, (k // group_size, n), device=device_ref),
        ],
        custom_extensions=[kernels],
    ) as graph:
        a, qweight, qzeros, scales = graph.inputs
        out = ops.custom(
            name="gemm_w4a16_fp16",
            device=device_ref,
            values=[a.tensor, qweight.tensor, qzeros.tensor, scales.tensor],
            out_types=[TensorType(DType.float16, (m, n), device=device_ref)],
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[device])
    model = session.load(graph)

    result = model.execute(
        Buffer.from_dlpack(torch.zeros((m, k), dtype=torch.float16)).to(device),
        Buffer.from_numpy(np.zeros((k, n // 8), dtype=np.int32)).to(device),
        Buffer.from_numpy(
            np.full((k // group_size, n // 8), 0x77777777, dtype=np.int32)
        ).to(device),
        Buffer.from_dlpack(
            torch.ones((k // group_size, n), dtype=torch.float16)
        ).to(device),
    )[0]

    assert isinstance(result, Buffer)
    result_np = result.to(CPU()).to_numpy()
    assert result_np.shape == (m, n)
    assert result_np.dtype == np.float16


def test_gemm_w4a16_fp16_custom_op_matches_dequantized_matmul() -> None:
    if accelerator_count() == 0:
        pytest.skip("gemm_w4a16_fp16 MAX custom op accuracy test requires a GPU")

    kernels = Path(__file__).resolve().parents[1] / "max_custom_ops"
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)

    m = 8
    k = 128
    n = 64
    group_size = 128
    rng = np.random.default_rng(0)

    a_np = rng.normal(0, 0.25, size=(m, k)).astype(np.float16)
    qweight_np = _make_w4a16_qweight(k, n)
    qzeros_np = _packed_qzeros((k // group_size, n // 8))
    scales_np = rng.normal(0, 0.1, size=(k // group_size, n)).astype(np.float16)
    ref_np = (
        a_np.astype(np.float32) @ _dequant_w4a16(qweight_np, scales_np)
    ).astype(np.float16)

    with Graph(
        "gemm_w4a16_fp16_custom_op_accuracy",
        input_types=[
            TensorType(DType.float16, (m, k), device=device_ref),
            TensorType(DType.int32, (k, n // 8), device=device_ref),
            TensorType(DType.int32, (k // group_size, n // 8), device=device_ref),
            TensorType(DType.float16, (k // group_size, n), device=device_ref),
        ],
        custom_extensions=[kernels],
    ) as graph:
        a, qweight, qzeros, scales = graph.inputs
        out = ops.custom(
            name="gemm_w4a16_fp16",
            device=device_ref,
            values=[a.tensor, qweight.tensor, qzeros.tensor, scales.tensor],
            out_types=[TensorType(DType.float16, (m, n), device=device_ref)],
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[device])
    model = session.load(graph)
    result = model.execute(
        Buffer.from_numpy(a_np).to(device),
        Buffer.from_numpy(qweight_np).to(device),
        Buffer.from_numpy(qzeros_np).to(device),
        Buffer.from_numpy(scales_np).to(device),
    )[0]

    result_np = result.to(CPU()).to_numpy()
    np.testing.assert_allclose(result_np, ref_np, rtol=5e-2, atol=5e-2)


def test_gptq_to_w4a16_then_gemm_fp16_matches_dequantized_matmul() -> None:
    if accelerator_count() == 0:
        pytest.skip("composed W4A16 MAX custom op accuracy test requires a GPU")

    kernels = Path(__file__).resolve().parents[1] / "max_custom_ops"
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)

    m = 8
    k = 128
    n = 64
    group_size = 128
    groups = k // group_size
    rng = np.random.default_rng(1)

    a_np = rng.normal(0, 0.25, size=(m, k)).astype(np.float16)
    expected_qweight = _make_w4a16_qweight(k, n)
    qweight_bytes_np = _w4a16_to_gptq_bytes(expected_qweight, k, n)
    scales_np = rng.normal(0, 0.1, size=(groups, n)).astype(np.float16)
    scales_bytes_np = scales_np.view(np.uint8).reshape(groups * 2, n)
    ref_np = (
        a_np.astype(np.float32) @ _dequant_w4a16(expected_qweight, scales_np)
    ).astype(np.float16)

    with Graph(
        "gptq_to_w4a16_then_gemm_fp16_accuracy",
        input_types=[
            TensorType(DType.float16, (m, k), device=device_ref),
            TensorType(DType.uint8, (k // 2, n), device=device_ref),
            TensorType(DType.uint8, (groups * 2, n), device=device_ref),
        ],
        custom_extensions=[kernels],
    ) as graph:
        a, qweight_bytes, scales_bytes = graph.inputs
        qweight, qzeros, scales = (
            value.tensor
            for value in ops.custom(
                name="gptq_to_w4a16",
                device=device_ref,
                values=[qweight_bytes.tensor, scales_bytes.tensor],
                out_types=[
                    TensorType(DType.int32, (k, n // 8), device=device_ref),
                    TensorType(DType.int32, (groups, n // 8), device=device_ref),
                    TensorType(DType.float16, (groups, n), device=device_ref),
                ],
            )
        )
        out = ops.custom(
            name="gemm_w4a16_fp16",
            device=device_ref,
            values=[a.tensor, qweight, qzeros, scales],
            out_types=[TensorType(DType.float16, (m, n), device=device_ref)],
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[device])
    model = session.load(graph)
    result = model.execute(
        Buffer.from_numpy(a_np).to(device),
        Buffer.from_numpy(qweight_bytes_np).to(device),
        Buffer.from_numpy(scales_bytes_np).to(device),
    )[0]

    result_np = result.to(CPU()).to_numpy()
    np.testing.assert_allclose(result_np, ref_np, rtol=5e-2, atol=5e-2)


def test_gptq_to_w4a16_perm_then_gemm_fp16_matches_dequantized_matmul() -> None:
    if accelerator_count() == 0:
        pytest.skip("permuted W4A16 MAX custom op accuracy test requires a GPU")

    kernels = Path(__file__).resolve().parents[1] / "max_custom_ops"
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)

    m = 8
    k = 128
    n = 64
    group_size = 128
    groups = k // group_size
    rng = np.random.default_rng(2)

    a_np = rng.normal(0, 0.25, size=(m, k)).astype(np.float16)
    expected_qweight = _make_w4a16_qweight(k, n)
    qweight_bytes_np = _w4a16_to_gptq_bytes(expected_qweight, k, n)
    scales_np = rng.normal(0, 0.1, size=(groups, n)).astype(np.float16)
    scales_bytes_np = scales_np.view(np.uint8).reshape(groups * 2, n)
    perm_idx_np = rng.permutation(k).astype(np.int32)
    permuted_qweight = expected_qweight[perm_idx_np]
    ref_np = (
        a_np[:, perm_idx_np].astype(np.float32)
        @ _dequant_w4a16(permuted_qweight, scales_np)
    ).astype(np.float16)

    with Graph(
        "gptq_to_w4a16_perm_then_gemm_fp16_accuracy",
        input_types=[
            TensorType(DType.float16, (m, k), device=device_ref),
            TensorType(DType.uint8, (k // 2, n), device=device_ref),
            TensorType(DType.uint8, (groups * 2, n), device=device_ref),
            TensorType(DType.int32, (k,), device=device_ref),
        ],
        custom_extensions=[kernels],
    ) as graph:
        a, qweight_bytes, scales_bytes, perm_idx = graph.inputs
        qweight, qzeros, scales = (
            value.tensor
            for value in ops.custom(
                name="gptq_to_w4a16_perm",
                device=device_ref,
                values=[
                    qweight_bytes.tensor,
                    scales_bytes.tensor,
                    perm_idx.tensor,
                ],
                out_types=[
                    TensorType(DType.int32, (k, n // 8), device=device_ref),
                    TensorType(DType.int32, (groups, n // 8), device=device_ref),
                    TensorType(DType.float16, (groups, n), device=device_ref),
                ],
            )
        )
        a_perm = ops.gather(a.tensor, perm_idx.tensor, axis=1)
        out = ops.custom(
            name="gemm_w4a16_fp16",
            device=device_ref,
            values=[a_perm, qweight, qzeros, scales],
            out_types=[TensorType(DType.float16, (m, n), device=device_ref)],
        )[0].tensor
        graph.output(out)

    session = InferenceSession(devices=[device])
    model = session.load(graph)
    result = model.execute(
        Buffer.from_numpy(a_np).to(device),
        Buffer.from_numpy(qweight_bytes_np).to(device),
        Buffer.from_numpy(scales_bytes_np).to(device),
        Buffer.from_numpy(perm_idx_np).to(device),
    )[0]

    result_np = result.to(CPU()).to_numpy()
    np.testing.assert_allclose(result_np, ref_np, rtol=5e-2, atol=5e-2)


def test_gptq_to_w4a16_custom_op_repack() -> None:
    if accelerator_count() == 0:
        pytest.skip("gptq_to_w4a16 MAX custom op test requires a GPU")

    kernels = Path(__file__).resolve().parents[1] / "max_custom_ops"
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)

    k = 128
    n = 64
    group_size = 128
    groups = k // group_size

    with Graph(
        "gptq_to_w4a16_custom_op_repack",
        input_types=[
            TensorType(DType.uint8, (k // 2, n), device=device_ref),
            TensorType(DType.uint8, (groups * 2, n), device=device_ref),
        ],
        custom_extensions=[kernels],
    ) as graph:
        qweight_bytes, scales_bytes = graph.inputs
        qweight, qzeros, scales = ops.custom(
            name="gptq_to_w4a16",
            device=device_ref,
            values=[qweight_bytes.tensor, scales_bytes.tensor],
            out_types=[
                TensorType(DType.int32, (k, n // 8), device=device_ref),
                TensorType(DType.int32, (groups, n // 8), device=device_ref),
                TensorType(DType.float16, (groups, n), device=device_ref),
            ],
        )
        graph.output(qweight.tensor, qzeros.tensor, scales.tensor)

    session = InferenceSession(devices=[device])
    model = session.load(graph)

    expected_qweight = _make_w4a16_qweight(k, n)
    qweight_bytes_np = _w4a16_to_gptq_bytes(expected_qweight, k, n)
    expected_scales = (
        np.arange(groups * n, dtype=np.float16).reshape(groups, n) / 16
    )
    scales_bytes_np = expected_scales.view(np.uint8).reshape(groups * 2, n)

    result_qweight, result_qzeros, result_scales = model.execute(
        Buffer.from_numpy(qweight_bytes_np).to(device),
        Buffer.from_numpy(scales_bytes_np).to(device),
    )

    np.testing.assert_array_equal(
        result_qweight.to(CPU()).to_numpy(), expected_qweight
    )
    np.testing.assert_array_equal(
        result_qzeros.to(CPU()).to_numpy().view(np.uint32),
        np.full((groups, n // 8), 0x88888888, dtype=np.uint32),
    )
    np.testing.assert_array_equal(
        result_scales.to(CPU()).to_numpy(), expected_scales
    )
