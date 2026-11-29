"""The ``gated_residual`` operator's kernel on a GPU.

An adaptive-norm block's gated residual, ``residual + gate[rows] · update``
(``packages/kernels/builtin-kernels``), replaces three launches: the gather of
each row's gate from the modulation table, the product and the sum, each of
which loads its operands in FP32 and stores its result in the activation's
type. These tests launch the Triton program as the package does and compare
its output bit for bit with those three operations as torch computes them.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import ModuleType

import pytest
from evoserve_testing.packages import load_module

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

#: The kernel's source, as the package compiles it.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "element"
    / "modulation"
    / "gated_residual.py"
)

#: The columns one program writes (the package's ``BLOCK``).
BLOCK = 2048


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The kernel's module, loaded from its file."""
    return load_module("gated_residual", SOURCE)


@pytest.mark.parametrize("width", [5376, 1000])
def test_the_gated_residual_stores_the_three_eager_operations_bits(
    kernel: ModuleType, width: int
) -> None:
    rows, groups = 777, 4
    generator = torch.Generator(device="cuda").manual_seed(7)

    def normal(*shape: int) -> torch.Tensor:
        values = torch.randn(*shape, generator=generator, device="cuda")
        return values.to(torch.bfloat16)

    residual, update = normal(rows, width), normal(rows, width)
    # A modulation table of six vectors a row; the gate is its sixth.
    table = normal(3 * groups, 6 * width)
    gate = table[:, 5 * width :]
    indices = torch.randint(
        0, 3 * groups, (rows,), generator=generator, device="cuda"
    ).to(torch.int32)
    out = torch.empty_like(residual)

    grid = (rows, math.ceil(width / BLOCK))
    kernel._gated_residual_kernel[grid](
        residual,
        update,
        gate,
        indices,
        out,
        gate.stride(0),
        WIDTH=width,
        BLOCK=BLOCK,
        enable_fp_fusion=False,
    )

    gated = gate.index_select(0, indices.long()) * update
    assert torch.equal(out, residual + gated)
