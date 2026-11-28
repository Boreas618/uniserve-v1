"""The speculative acceptance kernel on a GPU (``packages/kernels/accept``).

The kernel decides which proposed tokens of each verification stand
(``evoserve::progress::AcceptArgs``), over a chain or a tree of proposals, by
the rejection sampling method its ``rates`` operand states: the standard rule
accepts a proposal its parent's choice equals; the synthetic rule, vLLM
0.34.0's ``"synthetic"`` method, accepts the proposal at depth ``j + 1`` when
its parent's acceptance draw is below ``rates[j]``. A proposal stands when its
edge is accepted and its parent stands, the lowest-indexed such child of a
parent alone, so the standing positions are a root-to-node path, which the
base's ``commit`` operator commits as a prefix of the row.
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

ROOT = Path(__file__).resolve().parents[2] / "packages" / "kernels"

#: The kernels' sources, as their packages compile them.
ACCEPT = ROOT / "accept" / "kernels" / "accept.py"
COMMIT = (
    ROOT / "builtin-kernels" / "kernels" / "sequence" / "commit" / "commit.py"
)

#: The tokens a verification row holds: its root and three drafts, vLLM's
#: MTP baseline.
WIDTH = 4

#: The rate at every depth under the standard method.
STANDARD = -1.0

NONE = 0xFFFFFFFF


def load(path: Path) -> ModuleType:
    """The kernel module of ``path``."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The acceptance kernel's module."""
    return load(ACCEPT)


def u32(values: list[int]) -> torch.Tensor:
    """A U32 device tensor of ``values``."""
    return torch.tensor(values, dtype=torch.int64).to(torch.uint32).cuda()


def i32(values: list[int]) -> torch.Tensor:
    """An I32 device tensor of ``values``."""
    return torch.tensor(values, dtype=torch.int32).cuda()


def ints(tensor: torch.Tensor) -> list[int]:
    """The values of an integer device tensor."""
    return [int(value) for value in tensor.to(torch.int64).cpu()]


def accept(
    kernel: ModuleType,
    ids: list[list[int]],
    parents: list[list[int]],
    chosen: list[list[int]],
    rates: list[float],
    draws: list[list[float]] | None = None,
) -> tuple[list[list[int]], list[list[int]]]:
    """Each row's commit flags and committed tokens, as the kernel computes
    them for rows of ``WIDTH`` tokens: ``ids[r]``, ``parents[r]`` (row
    relative, ``-1`` for the root and a column that holds no proposal),
    ``chosen[r]`` and ``draws[r]``, each token's acceptance draw.
    """  # noqa: D205
    rows = len(ids)
    tokens = rows * WIDTH
    acceptance = [d for row in draws for d in row] if draws else [0.0] * tokens
    commit = u32([9] * tokens)
    committed = u32([9] * tokens)
    kernel.accept[(rows,)](
        u32(sum(chosen, [])),
        u32(sum(ids, [])),
        i32(sum(parents, [])),
        u32([row * WIDTH for row in range(rows + 1)]),
        torch.tensor(rates, dtype=torch.float32).cuda(),
        torch.tensor([[0.0] * tokens, acceptance], dtype=torch.float32).cuda(),
        commit,
        committed,
        rows,
        tokens,
        RATES_LEN=len(rates),
        BLOCK=WIDTH,
        num_warps=1,
    )
    flags = ints(commit)
    tokens_of = ints(committed)
    return (
        [flags[r * WIDTH : (r + 1) * WIDTH] for r in range(rows)],
        [tokens_of[r * WIDTH : (r + 1) * WIDTH] for r in range(rows)],
    )


def standing(
    ids: list[int],
    parents: list[int],
    chosen: list[int],
    rates: list[float],
    draws: list[float],
) -> list[int]:
    """The positions of a row that stand, by the method ``rates`` states."""
    depth = [0] * len(ids)
    for t in range(1, len(ids)):
        if parents[t] >= 0:
            depth[t] = depth[parents[t]] + 1
    stands = [False] * len(ids)
    stands[0] = True
    for t in range(1, len(ids)):
        parent = parents[t]
        if parent < 0 or not stands[parent]:
            continue
        if any(stands[s] and parents[s] == parent for s in range(1, t)):
            continue
        if rates[0] < 0:
            accepted = chosen[parent] == ids[t]
        else:
            j = depth[parent]
            accepted = j < len(rates) and draws[parent] < rates[j]
        stands[t] = accepted
    return [int(stood) for stood in stands]


CHAIN = [-1, 0, 1, 2]


def test_standard_drafts_stand_while_they_equal_the_choices(
    kernel: ModuleType,
) -> None:
    ids = [[10, 11, 12, 13]] * 5 + [[10, 11, 0, 0]]
    # Each row's choices equal its drafts up to the depth its index states;
    # the last row proposed one draft, its other columns no proposal.
    chosen = [
        [11, 12, 13, 5],
        [11, 12, 9, 5],
        [11, 9, 13, 5],
        [9, 12, 13, 5],
        [11, 12, 13, 5],
        [11, 0, 0, 0],
    ]
    parents = [CHAIN] * 5 + [[-1, 0, -1, -1]]
    rates = [STANDARD] * (WIDTH - 1)

    flags, committed = accept(kernel, ids, parents, chosen, rates)
    assert flags == [[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]] + [
        [1, 1, 1, 1],
        [1, 1, 0, 0],
    ]
    for row in range(len(ids)):
        assert flags[row] == standing(
            ids[row], parents[row], chosen[row], rates, [0.0] * WIDTH
        )
    # A standing position's committed token is its standing child's id, and
    # the last standing position's the token it chose.
    assert committed[1] == [11, 12, 9, 5]
    assert committed[3] == [9, 12, 13, 5]


def test_synthetic_drafts_stand_by_vllms_rule_whatever_the_tokens(
    kernel: ModuleType,
) -> None:
    rates = [1.0, 1.0, 0.25]
    # Draws at the third depth on both sides of its rate.
    draws = [
        [0.9, 0.99, 0.2, 0.0],
        [0.0, 0.5, 0.25, 0.0],
        [0.3, 0.3, 0.2499, 0.0],
        [0.999, 0.1, 0.0, 0.0],
    ]
    ids = [[10, 11, 12, 13]] * len(draws)
    # Every choice disagrees with its draft: the tokens decide nothing.
    chosen = [[7] * WIDTH] * len(draws)
    parents = [CHAIN] * len(draws)

    flags, _ = accept(kernel, ids, parents, chosen, rates, draws)
    assert flags == [
        standing(ids[r], parents[r], chosen[r], rates, draws[r])
        for r in range(len(draws))
    ]
    assert [sum(row) - 1 for row in flags] == [3, 2, 3, 3]

    # A zero rate ends the run however small the later draws.
    rates = [0.5, 0.0, 1.0]
    flags, _ = accept(kernel, ids, parents, chosen, rates, draws)
    assert [sum(row) - 1 for row in flags] == [0, 1, 1, 0]


def test_synthetic_mean_length_is_the_stated_one(kernel: ModuleType) -> None:
    rows = 8192
    generator = torch.Generator().manual_seed(7)
    draws = torch.rand((rows, WIDTH), generator=generator).tolist()
    ids = [[0] * WIDTH] * rows

    # `synthetic_acceptance_length = 3.25` over three drafts.
    flags, _ = accept(kernel, ids, [CHAIN] * rows, ids, [1.0, 1.0, 0.25], draws)
    mean = sum(sum(row) for row in flags) / rows
    error = math.sqrt(0.25 * 0.75 / rows)
    assert abs(mean - 3.25) < 4.5 * error


def test_a_tree_stands_along_one_path_that_commit_compacts(
    kernel: ModuleType,
) -> None:
    # Tokens 1 and 2 follow the root, token 3 follows token 2. The target
    # chose 21 after the root and 22 after token 2: the branch 0, 2, 3
    # stands, which `commit` commits as three positions, the entries of
    # tokens 2 and 3 moving to indices 1 and 2.
    ids = [[20, 30, 21, 22]]
    parents = [[-1, 0, 0, 2]]
    chosen = [[21, 5, 22, 23]]
    rates = [STANDARD] * (WIDTH - 1)

    flags, committed = accept(kernel, ids, parents, chosen, rates)
    assert flags == [[1, 0, 1, 1]]
    assert committed == [[21, 5, 22, 23]]

    # Ties: two children of the root both equal its choice; the lower stands.
    tied, _ = accept(
        kernel, [[20, 21, 21, 22]], [[-1, 0, 0, 2]], [[21, 22, 22, 9]], rates
    )
    assert tied == [[1, 1, 0, 0]]

    commit = load(COMMIT)
    lengths = i32([40, 0])
    future = u32([0] * 2 * WIDTH).reshape(2, WIDTH)
    future_parents = i32([0] * 2 * WIDTH).reshape(2, WIDTH)
    logical = i32([0, 0])
    sampling = i32([0, 0])
    penalties = i32([0] * 64).reshape(1, 64)
    out = [u32([9]), i32([9]), i32([9] * WIDTH), i32([9] * WIDTH)]
    tokens = u32(committed[0])
    commit.commit[(1,)](
        u32([0, 0, WIDTH, WIDTH, 0, NONE]).reshape(1, 6),
        u32([0, WIDTH, 1]).reshape(1, 3),
        tokens,
        u32(flags[0]),
        tokens,
        lengths,
        i32([40, 41, 41, 42]),
        i32([41, 42, 42, 43]),
        i32(parents[0]),
        # The ids and the token history a slot keeps on the device, which a
        # commit without a history (HISTORY = 0) neither reads nor writes.
        u32([0] * WIDTH),
        lengths,
        future,
        future_parents,
        logical,
        sampling,
        penalties,
        u32([0] * 2).reshape(2, 1),
        *out,
        1,
        WIDTH,
        WIDTH,
        64,
        WIDTH=WIDTH,
        STANDS_ALL=False,
        PROPOSES=False,
        BLOCK=WIDTH,
        COLUMNS=WIDTH,
        HISTORY=0,
        HISTORY_BLOCK=1,
    )
    committed_positions, _, cache_from, cache_into = out
    assert ints(committed_positions) == [3]
    assert ints(cache_from) == [-1, 2, 3, -1]
    assert ints(cache_into) == [-1, 1, 2, -1]
    # The slot continues after token 3 with the token chosen there, the
    # drafts 21 and 22 and that token counted.
    assert ints(lengths) == [43, 0]
    assert ints(future[0]) == [23, NONE, NONE, NONE]
    assert ints(logical) == [43, 0]
    assert [int(v) for v in penalties[0, [21, 22, 23]].cpu()] == [1, 1, 1]
