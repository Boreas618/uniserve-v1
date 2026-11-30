"""GPU tests for ``act_and_mul`` ungated ``relu2`` activation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "element"
    / "activation"
    / "act_and_mul.py"
)


@pytest.fixture(scope="module")
def kernels() -> ModuleType:
    spec = importlib.util.spec_from_file_location("act_and_mul", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("rows", "cols", "strided"),
    [
        (9, 1024, False),
        (64 * 9, 4096, False),
        (17, 1536, True),
    ],
)
def test_relu2_matches_fp32_squared_relu_bit_exact(
    kernels: ModuleType, rows: int, cols: int, strided: bool
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(42)
    stride = cols + 128 if strided else cols
    backing = (
        3.0 * torch.randn(rows, stride, device="cuda", generator=generator)
    ).to(torch.bfloat16)
    gate = backing[:, :cols]
    out = torch.empty(rows, cols, device="cuda", dtype=torch.bfloat16)

    block = 4096
    elements = rows * cols
    grid = ((elements + block - 1) // block,)
    kernels._act_and_mul_kernel[grid](
        gate,
        None,
        out,
        elements,
        gate.stride(0),
        0,
        n_cols=cols,
        ACTIVATION="relu2",
        BLOCK=block,
        WIDE=False,
        PDL=True,
        stepwise=False,
        num_warps=8,
    )
    torch.cuda.synchronize()

    expected = torch.relu(gate.float()).square().to(torch.bfloat16)
    assert torch.equal(out, expected)
