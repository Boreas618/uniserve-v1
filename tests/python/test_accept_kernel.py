"""The speculative acceptance kernel on a GPU (``packages/kernels/accept``).

The kernel decides which drafts of each verification stand, by the rejection
sampling method its ``rates`` operand states
(``uniserve::speculative::AcceptArgs``): the standard rule accepts a draft
the target's own choice equals; the synthetic rule, vLLM 0.34.0's
``"synthetic"`` method, accepts the draft at offset ``j`` when its token's
acceptance draw is below ``rates[j]``, while every earlier draft stood.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy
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
    / "accept"
    / "kernels"
    / "accept.py"
)

#: The drafts a verification holds: vLLM's MTP baseline verifies three.
DRAFTS = 3

#: A window or draft entry that names no token.
NO_TOKEN = 0xFFFFFFFF

#: The rate at every offset under the standard method.
STANDARD = -1.0


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The kernel's module, loaded from its file."""
    spec = importlib.util.spec_from_file_location("accept", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _accept(
    kernel: ModuleType,
    drafted: list[int],
    chosen: list[list[int]],
    drafts: list[list[int]],
    rates: list[float],
    draws: list[list[float]],
) -> list[int]:
    """The drafts each verification agrees, as the kernel computes them.

    Verification ``r`` holds its committed token and ``drafted[r]`` drafts
    (``-1`` for a row the step does not hold), its tokens laid out at the
    stride ``DRAFTS + 1``; ``chosen``, ``drafts`` and ``draws`` give each of
    its tokens' choice, draft after it and acceptance draw.
    """
    width = DRAFTS + 1
    rows = len(drafted)
    windows = []
    flat_drafts = []
    for row, count in enumerate(drafted):
        first = row * width
        for offset in range(width):
            held = count >= 0
            windows.append(first + min(offset, count) if held else NO_TOKEN)
            named = held and offset < count
            flat_drafts.append(drafts[row][offset] if named else NO_TOKEN)

    def column(values: list, dtype: type) -> torch.Tensor:
        return torch.from_numpy(numpy.array(values, dtype=dtype)).cuda()

    agreed = torch.zeros(rows, dtype=torch.uint32, device="cuda")
    last = torch.zeros(rows, dtype=torch.uint32, device="cuda")
    kernel.accept[(rows,)](
        column([token for row in chosen for token in row], numpy.uint32),
        column(flat_drafts, numpy.uint32),
        column(windows, numpy.uint32),
        column([row * width for row in range(rows)], numpy.uint32),
        column(rates, numpy.float32),
        column([draw for row in draws for draw in row], numpy.float32),
        agreed,
        last,
        rows,
        WIDTH=width,
        BLOCK=_block(width),
        num_warps=1,
    )
    torch.cuda.synchronize()
    counts = agreed.cpu().numpy().tolist()
    assert last.cpu().numpy().tolist() == [
        row * width + count for row, count in enumerate(counts)
    ]
    return counts


def _block(width: int) -> int:
    """The block the package launches the kernel with: a power of two."""
    return max(2, 1 << (width - 1).bit_length())


def _synthetic(
    drafted: list[int], rates: list[float], draws: list[list[float]]
) -> list[int]:
    """The drafts vLLM's synthetic rule lets stand, while ``u < rate``."""
    agreed = []
    for count, row in zip(drafted, draws):
        stood = 0
        while stood < max(count, 0) and row[stood] < rates[stood]:
            stood += 1
        agreed.append(stood)
    return agreed


def test_synthetic_drafts_stand_by_vllms_rule_whatever_the_tokens(
    kernel: ModuleType,
) -> None:
    rates = [1.0, 1.0, 0.25]
    # Draws at the third offset on both sides of its rate, a row of fewer
    # drafts, a row of none and a row the step does not hold.
    draws = [
        [0.9, 0.99, 0.2],
        [0.0, 0.5, 0.25],
        [0.3, 0.3, 0.2499],
        [0.999, 0.1, 0.0],
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
    ]
    for row in draws:
        row.append(0.0)
    drafted = [3, 3, 3, 3, 2, 0, -1]
    # Every choice disagrees with its draft: the tokens decide nothing.
    chosen = [[7] * (DRAFTS + 1) for _ in drafted]
    drafts = [[8] * (DRAFTS + 1) for _ in drafted]

    agreed = _accept(kernel, drafted, chosen, drafts, rates, draws)
    assert agreed == _synthetic(drafted, rates, draws)
    assert agreed == [3, 2, 3, 3, 2, 0, 0]

    # A zero rate ends the run however small the later draws.
    rates = [0.5, 0.0, 1.0]
    agreed = _accept(kernel, drafted, chosen, drafts, rates, draws)
    assert agreed == _synthetic(drafted, rates, draws)


def test_synthetic_mean_length_is_the_stated_one(kernel: ModuleType) -> None:
    rows = 8192
    generator = torch.Generator().manual_seed(7)
    draws = torch.rand((rows, DRAFTS + 1), generator=generator).tolist()
    drafted = [DRAFTS] * rows
    tokens = [[0] * (DRAFTS + 1)] * rows

    # `synthetic_acceptance_length = 3.25` over three drafts.
    agreed = _accept(kernel, drafted, tokens, tokens, [1.0, 1.0, 0.25], draws)
    mean = sum(count + 1 for count in agreed) / rows
    error = math.sqrt(0.25 * 0.75 / rows)
    assert abs(mean - 3.25) < 4.5 * error


def test_standard_drafts_stand_while_they_equal_the_choices(
    kernel: ModuleType,
) -> None:
    drafted = [3, 3, 3, 3, 2, 0, -1]
    drafts = [[11, 12, 13, 0] for _ in drafted]
    # Each row's choices equal its drafts up to the offset its index states.
    chosen = [
        [11, 12, 13, 5],
        [11, 12, 9, 5],
        [11, 9, 13, 5],
        [9, 12, 13, 5],
        [11, 12, 13, 5],
        [11, 12, 13, 5],
        [11, 12, 13, 5],
    ]
    expected = [3, 2, 1, 0, 2, 0, 0]
    rates = [STANDARD] * DRAFTS

    # The draws decide nothing: draws that would accept every draft, and
    # draws that would accept none, agree alike.
    for draw in (0.0, 0.999):
        draws = [[draw] * (DRAFTS + 1) for _ in drafted]
        agreed = _accept(kernel, drafted, chosen, drafts, rates, draws)
        assert agreed == expected
