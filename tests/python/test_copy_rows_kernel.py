"""The ``copy_strided`` primitive's row copy on a GPU.

A strided copy whose innermost axis is contiguous on both sides moves a row
at a time (``_copy_rows_kernel`` of ``packages/kernels/builtin-kernels``):
each program addresses one block of one row, the row's first element found
through the outer axes' strides. These tests launch the Triton program as
the package does, over views a model copies (a head-major exchange set
row-major, a narrowed block into a window of a larger destination), and
compare with torch's copy of the same views.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import pytest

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
    / "sequence"
    / "copy_strided"
    / "copy_strided.py"
)

#: The elements one program moves (the package's ``BLOCK``).
BLOCK = 1024


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The kernel's module, loaded from its file."""
    spec = importlib.util.spec_from_file_location("copy_strided", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def right_aligned(values: list[int], slots: int, fill: int) -> list[int]:
    """``values`` right-aligned in ``slots`` slots, ``fill`` before them."""
    return [fill] * (slots - len(values)) + values


def copy_rows(
    kernel: ModuleType, source: torch.Tensor, destination: torch.Tensor
) -> None:
    """Copies ``source`` into ``destination`` as the package launches it.

    Both views have one shape and a contiguous innermost axis; the outer
    axes' extents and both sides' strides of them travel as words.
    """
    inner = source.shape[-1]
    outer = list(source.shape[:-1])
    chunks = math.ceil(inner / BLOCK)
    kernel._copy_rows_kernel[(math.prod(outer) * chunks,)](
        source,
        destination,
        inner,
        chunks,
        *right_aligned(outer, 6, 1)[1:],
        *right_aligned(list(source.stride()[:-1]), 6, 0),
        *right_aligned(list(destination.stride()[:-1]), 6, 0),
        RANK=len(outer),
        BLOCK=BLOCK,
        PDL=False,
    )


@pytest.mark.parametrize(
    ("members", "rows", "width"), [(4, 2624, 1792), (2, 17, 1300)]
)
def test_an_exchange_s_blocks_land_side_by_side_in_member_order(
    kernel: ModuleType, members: int, rows: int, width: int
) -> None:
    received = torch.randn(members, rows, width, device="cuda")
    received = received.to(torch.bfloat16)
    merged = torch.empty(
        rows, members * width, dtype=torch.bfloat16, device="cuda"
    )

    # `[members, rows, width]` read as `[rows, members, width]`.
    copy_rows(
        kernel, received.permute(1, 0, 2), merged.view(rows, members, width)
    )

    expected = received.permute(1, 0, 2).reshape(rows, members * width)
    assert torch.equal(merged, expected)


def test_a_narrowed_block_moves_into_a_window_of_a_larger_destination(
    kernel: ModuleType,
) -> None:
    source = torch.arange(6 * 40 * 3000, device="cuda", dtype=torch.float32)
    source = source.view(6, 40, 3000)
    destination = torch.zeros(6, 50, 3000, device="cuda")

    copy_rows(kernel, source[:, 3:33], destination[:, 10:40])

    assert torch.equal(destination[:, 10:40], source[:, 3:33])
    assert not destination[:, :10].any()
    assert not destination[:, 40:].any()
