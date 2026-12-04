"""The ``top_k`` operator's program: a row's ``k`` largest in column order.

The indexer of Qwen's sparse attention attends the groups it keeps in the order
``top_k`` returns them, so the order is part of the attention's value: the kept
set is the ``k`` largest values with the lower columns kept among equal values
at the boundary, written in ascending column order. A row's columns from its
length on are no candidates.
"""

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
    / "linear"
    / "sampler"
    / "top_k.py"
)


@pytest.fixture(scope="module")
def kernels() -> ModuleType:
    spec = importlib.util.spec_from_file_location("top_k", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected(row: list[float], k: int) -> list[int]:
    """The columns of the ``k`` largest values in ascending column order.

    Among equal values the lower column ranks first.
    """
    ranked = sorted(range(len(row)), key=lambda column: (-row[column], column))
    return sorted(ranked[:k])


def test_keeps_the_largest_in_column_order_with_ties_to_the_lower_columns(
    kernels: ModuleType,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(7)
    width, k = 5000, 512
    rows = [
        # Distinct values over more than one tile of the row.
        torch.randn(width, device="cuda", generator=generator),
        # Few distinct values: the boundary value has more equal columns than
        # the places left for it.
        torch.randint(
            0, 8, (width,), device="cuda", generator=generator
        ).float(),
        # Fewer finite values than kept places, the rest -inf: every finite
        # column, then the lowest -inf columns.
        torch.cat(
            [
                torch.rand(300, device="cuda", generator=generator),
                torch.full((width - 300,), float("-inf"), device="cuda"),
            ]
        ),
        # A length of 4000, past which the largest values lie: never kept.
        torch.cat(
            [
                torch.randn(4000, device="cuda", generator=generator),
                torch.full((width - 4000,), 100.0, device="cuda"),
            ]
        ),
        # A length of 200, below the kept places: its 200 columns, then the
        # lowest columns past them as -inf, whatever they hold.
        torch.randn(width, device="cuda", generator=generator),
    ]
    scores = torch.stack(rows)
    length = [width, width, width, 4000, 200]
    lengths = torch.tensor(length, dtype=torch.int32, device="cuda")
    # The scores as the operator reads them: -inf from each row's length on.
    candidates = scores.clone()
    for row, end in enumerate(length):
        candidates[row, end:] = float("-inf")
    values = torch.full((len(rows), k), float("nan"), device="cuda")
    ids = torch.full((len(rows), k), -2, dtype=torch.int32, device="cuda")

    kernels._top_k_kernel[(len(rows),)](
        scores,
        lengths,
        values,
        ids,
        len(rows),
        width,
        k,
        TILE=2048,
        LENGTHS=True,
        PDL=False,
        num_warps=8,
    )
    torch.cuda.synchronize()

    for row in range(len(rows)):
        columns = expected(candidates[row].tolist(), k)
        assert ids[row].tolist() == columns
        torch.testing.assert_close(
            values[row], candidates[row, columns], rtol=0, atol=0
        )
