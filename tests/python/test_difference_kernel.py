"""The ``difference`` primitive's kernel on a GPU.

The kernel is the built-in kernel package's
(``packages/kernels/builtin-kernels``). The base's comparison of an update's
two sides measures each pair of a compared call's written tensors with it
(``evoserve::primitives::Difference``): ``out[0]`` is the largest
``|candidate - reference|`` over the positions where they disagree, two NaN
agreeing, NaN where a disagreeing pair differs by NaN; ``out[1]`` is the
largest ``|reference|`` over the reference's finite elements. These tests
launch the Triton program as the package does, contiguous operands being
rank 1, and compare with that formula computed by torch.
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
    / "difference"
    / "difference.py"
)

#: The elements one program folds (the package's ``BLOCK``).
BLOCK = 1024


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The kernel's module, loaded from its file."""
    return load_module("difference", SOURCE)


def measured(
    kernel: ModuleType, reference: torch.Tensor, candidate: torch.Tensor
) -> list[float]:
    """``out`` of one launch over two contiguous tensors of one shape, as
    rank 1.
    """  # noqa: D205
    out = torch.zeros(2, dtype=torch.float32, device="cuda")
    elements = reference.numel()
    ones, zeros = [1] * 5, [0] * 5
    kernel._difference_kernel[(math.ceil(elements / BLOCK),)](
        reference,
        candidate,
        out,
        elements,
        *ones,
        *zeros,
        1,
        *zeros,
        1,
        RANK=1,
        BLOCK=BLOCK,
        PDL=False,
    )
    return out.tolist()


def expected(
    reference: torch.Tensor, candidate: torch.Tensor
) -> tuple[float, float]:
    """The contract's two numbers, computed by torch in FP32."""
    real, shadow = reference.float().flatten(), candidate.float().flatten()
    agree = (real == shadow) | (real.isnan() & shadow.isnan())
    gaps = (shadow - real).abs()[~agree]
    largest = 0.0
    if gaps.numel():
        largest = math.nan if gaps.isnan().any() else gaps.max().item()
    finite = real[real.isfinite()].abs()
    peak = finite.max().item() if finite.numel() else 0.0
    return largest, peak


@pytest.mark.parametrize(
    "dtype",
    [
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.int32,
        torch.float8_e4m3fn,
    ],
)
def test_a_pair_of_many_blocks_differs_by_its_largest_gap_relative_to_its_peak(
    kernel: ModuleType, dtype: torch.dtype
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    reference = (
        torch.randn(5 * BLOCK + 17, device="cuda", generator=generator) * 8
    ).to(dtype)
    # The candidate is changed in FP32, which every element type converts
    # from, FP8 included.
    shifted = reference.float()
    shifted[3 * BLOCK + 5] += 3
    shifted[11] -= 1
    candidate = shifted.to(dtype)

    largest, peak = measured(kernel, reference, candidate)
    want = expected(reference, candidate)
    assert largest == pytest.approx(want[0], rel=0, abs=0)
    assert peak == pytest.approx(want[1], rel=0, abs=0)


def test_equal_tensors_and_agreeing_nans_do_not_differ(
    kernel: ModuleType,
) -> None:
    reference = torch.tensor(
        [1.0, math.nan, -math.inf, 0.0, -0.0], device="cuda"
    )
    candidate = torch.tensor(
        [1.0, math.nan, -math.inf, -0.0, 0.0], device="cuda"
    )

    largest, peak = measured(kernel, reference, candidate)
    assert largest == 0.0
    # Infinities and NaN take no part in the peak.
    assert peak == 1.0


def test_a_nan_where_the_reference_is_finite_makes_the_difference_nan(
    kernel: ModuleType,
) -> None:
    reference = torch.tensor([1.0, 2.0, 3.0], device="cuda")
    candidate = torch.tensor([1.0, math.nan, 30.0], device="cuda")

    largest, peak = measured(kernel, reference, candidate)
    assert math.isnan(largest)
    assert peak == 3.0
