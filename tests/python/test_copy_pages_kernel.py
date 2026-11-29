"""The ``copy_pages`` kernel on a GPU (``builtin-kernels``).

A verification keeps the state after each token in a page of its own, and the
base copies the state after each row's last standing token into the row's
live pages, every layer field in one launch (``evoserve::context::CopyPages``).
The pages lie at byte offsets of one arena, each field's of its own size.
"""

from __future__ import annotations

import importlib.util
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
    / "rows"
    / "copy_pages.py"
)

#: A page column's value that names no page, as an int64.
NO_PAGE = -1


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The kernel's module, loaded from its file."""
    spec = importlib.util.spec_from_file_location("copy_pages", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def i64(values: list[int]) -> torch.Tensor:
    """An I64 device tensor of ``values``."""
    return torch.tensor(values, dtype=torch.int64).cuda()


def reference(
    arena: torch.Tensor,
    into: list[list[int]],
    source: list[list[int]],
    pick: list[int],
    sizes: list[int],
) -> torch.Tensor:
    """The arena after the copies the contract states."""
    copied = arena.clone()
    for row, column in enumerate(pick):
        if column < 0:
            continue
        for field, size in enumerate(sizes):
            target, origin = into[field][row], source[field][column]
            if target < 0 or origin < 0 or target == origin:
                continue
            copied[target : target + size] = arena[origin : origin + size]
    return copied


def launch(
    kernel: ModuleType,
    arena: torch.Tensor,
    into: list[list[int]],
    source: list[list[int]],
    pick: list[int],
    sizes: list[int],
    lanes: int,
    chunk: int = 64,
) -> None:
    """One launch of ``lanes`` programs a (row, field)."""
    rows, sources = len(pick), len(source[0])
    kernel.copy_pages[(rows, len(sizes), lanes)](
        arena,
        i64(sum(into, [])).reshape(len(sizes), rows),
        i64(sum(source, [])).reshape(len(sizes), sources),
        torch.tensor(pick, dtype=torch.int32).cuda(),
        i64(sizes),
        rows,
        sources,
        CHUNK=chunk,
        TILE=16,
    )


@pytest.mark.parametrize("lanes", [1, 3])
def test_each_row_takes_its_picked_pages_of_every_field_and_nothing_else(
    kernel: ModuleType, lanes: int
) -> None:
    # Two fields of 1000 and 258 bytes (a tail of two bytes past the last
    # word); pages at multiples of 256 bytes of an arena of 16 KiB, apart by
    # at least their size, written with each byte's own place. Row 0 takes
    # the state after token 2, row 1 after token 0, row 2 none, row 3 a token
    # whose page of field 1 is none (field 0 copies, field 1 does not), row 4
    # a token whose page is its own live page (nothing to copy).
    arena = (
        (torch.arange(16384, dtype=torch.int64) % 251).to(torch.uint8).cuda()
    )
    sizes = [1000, 258]
    into = [
        [0, 1024, 2048, 3072, 4096],
        [8192, 8704, 9216, 9728, 10240],
    ]
    source = [
        [5120, 6144, 7168, 4096],
        [10752, 11264, 11776, NO_PAGE],
    ]
    pick = [2, 0, -1, 3, 3]
    # Row 3 and row 4 pick token 3, whose field-0 page is row 4's live page:
    # row 4 copies nothing, row 3 copies field 0 alone.
    into[0][3] = 3072
    expected = reference(arena, into, source, pick, sizes)
    launch(kernel, arena, into, source, pick, sizes, lanes)
    torch.cuda.synchronize()

    assert torch.equal(arena, expected)
    # The copies the contract names happened, and the bytes past each page's
    # size kept their values.
    original = (torch.arange(16384, dtype=torch.int64) % 251).to(torch.uint8)
    held = arena.cpu()
    assert torch.equal(held[0:1000], original[7168:8168])
    assert torch.equal(held[1000:1024], original[1000:1024])
    assert torch.equal(held[8192:8450], original[11776:12034])
    assert torch.equal(held[8450:8704], original[8450:8704])
    assert torch.equal(held[2048:3072], original[2048:3072])
    assert torch.equal(held[3072:4072], original[4096:5096])
    assert torch.equal(held[9728:9986], original[9728:9986])
