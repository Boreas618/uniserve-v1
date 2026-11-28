"""The speculative acceptance kernel on a GPU (``packages/kernels/accept``).

The kernel decides which proposed tokens of each verification stand
(``evoserve::progress::AcceptArgs``), over a chain or a tree of proposals, by
its rule: the standard rule accepts a proposal its parent's choice equals, or,
given the drafter's distributions, accepts it by speculative sampling; the
synthetic rule, vLLM 0.34.0's ``"synthetic"`` method, accepts the proposal at
depth ``j + 1`` when its parent's acceptance draw is below ``rates[j]``; the
block rule verifies a chain by block verification. A proposal stands when its
edge is accepted and its parent stands, the lowest-indexed such child of a
parent alone, so the standing positions are a root-to-node path, which the
base's ``commit`` operator commits as a prefix of the row.

The distribution rules are held to the property that makes them lossless: the
tokens a verification commits are distributed as the target's, whatever the
drafter's distribution, which a chi-square test over many rows checks.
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

#: The rules, as ``AcceptArgs::rule`` numbers them.
STANDARD = 0
SYNTHETIC = 1
BLOCK = 2

NONE = 0xFFFFFFFF

#: The vocabulary tile the distribution rules traverse a row in.
TILE = 64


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
    rule: int = STANDARD,
) -> tuple[list[list[int]], list[list[int]]]:
    """Each row's commit flags and committed tokens, as the kernel computes
    them for rows of ``WIDTH`` tokens under ``rule`` without distributions:
    ``ids[r]``, ``parents[r]`` (row relative, ``-1`` for the root and a column
    that holds no proposal), ``chosen[r]`` and ``draws[r]``, each token's
    acceptance draw.
    """  # noqa: D205
    rows = len(ids)
    tokens = rows * WIDTH
    acceptance = [d for row in draws for d in row] if draws else [0.0] * tokens
    commit = u32([9] * tokens)
    committed = u32([9] * tokens)
    unused = torch.zeros(1, dtype=torch.float32).cuda()
    kernel.accept[(rows,)](
        u32(sum(chosen, [])),
        u32(sum(ids, [])),
        i32(sum(parents, [])),
        u32([row * WIDTH for row in range(rows + 1)]),
        torch.tensor(rates, dtype=torch.float32).cuda(),
        torch.tensor([[0.0] * tokens, acceptance], dtype=torch.float32).cuda(),
        unused,
        unused,
        commit,
        committed,
        rows,
        tokens,
        0,
        0,
        0,
        RULE=rule,
        RATES_LEN=len(rates),
        BLOCK=WIDTH,
        TILE=TILE,
        HAS_DRAFT=False,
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
    rule: int,
) -> list[int]:
    """The positions of a row that stand, by the equality or synthetic rule."""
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
        if rule == STANDARD:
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
    rates = [0.0]

    flags, committed = accept(kernel, ids, parents, chosen, rates)
    assert flags == [[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]] + [
        [1, 1, 1, 1],
        [1, 1, 0, 0],
    ]
    for row in range(len(ids)):
        assert flags[row] == standing(
            ids[row], parents[row], chosen[row], rates, [0.0] * WIDTH, STANDARD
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

    flags, _ = accept(kernel, ids, parents, chosen, rates, draws, SYNTHETIC)
    assert flags == [
        standing(ids[r], parents[r], chosen[r], rates, draws[r], SYNTHETIC)
        for r in range(len(draws))
    ]
    assert [sum(row) - 1 for row in flags] == [3, 2, 3, 3]

    # A zero rate ends the run however small the later draws.
    rates = [0.5, 0.0, 1.0]
    flags, _ = accept(kernel, ids, parents, chosen, rates, draws, SYNTHETIC)
    assert [sum(row) - 1 for row in flags] == [0, 1, 1, 0]


def test_synthetic_mean_length_is_the_stated_one(kernel: ModuleType) -> None:
    rows = 8192
    generator = torch.Generator().manual_seed(7)
    draws = torch.rand((rows, WIDTH), generator=generator).tolist()
    ids = [[0] * WIDTH] * rows

    # `synthetic_acceptance_length = 3.25` over three drafts.
    flags, _ = accept(
        kernel, ids, [CHAIN] * rows, ids, [1.0, 1.0, 0.25], draws, SYNTHETIC
    )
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
    rates = [0.0]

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
        lengths,
        future,
        future_parents,
        logical,
        sampling,
        penalties,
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


#: The vocabulary of the distribution rules' tests: small enough that every
#: pair of tokens is a cell of the chi-square test.
VOCABULARY = 8

#: The rows of a distribution test, each one verification of a chain of
#: ``WIDTH - 1`` drafts.
SAMPLES = 1 << 17


def distributions(generator: torch.Generator, alpha: float) -> torch.Tensor:
    """``WIDTH`` distributions over ``VOCABULARY`` tokens, one a position.

    Each is drawn from a symmetric Dirichlet of concentration ``alpha``.
    """
    gamma = torch.distributions.Gamma(torch.full((VOCABULARY,), alpha), 1.0)
    torch.manual_seed(int(torch.randint(1 << 30, (1,), generator=generator)))
    rows = gamma.sample((WIDTH,))
    return rows / rows.sum(dim=1, keepdim=True)


def verify(
    kernel: ModuleType,
    rule: int,
    target: torch.Tensor,
    draft: torch.Tensor | None,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``SAMPLES`` verifications of chains drafted from ``draft``.

    The chains are drafted from ``draft`` (its argmax at each depth when
    ``None``) and verified against ``target``, the target's
    distribution at every position whatever the prefix. Returns each row's
    drafts kept, ``[SAMPLES]``, and the first two tokens the row's generation
    commits, ``[SAMPLES, 2]``: the second, when the row kept no draft, drawn
    from the target at position 1 as the next step would.
    """
    rows, tokens = SAMPLES, SAMPLES * WIDTH
    if draft is None:
        drafts = target.new_zeros((rows, WIDTH - 1), dtype=torch.int64)
        drafts[:] = target[: WIDTH - 1].argmax(dim=1)
        drafting = target
    else:
        drafts = torch.stack(
            [
                torch.multinomial(
                    draft[depth], rows, replacement=True, generator=generator
                )
                for depth in range(WIDTH - 1)
            ],
            dim=1,
        )
        drafting = draft
    ids = torch.cat([torch.zeros((rows, 1), dtype=torch.int64), drafts], dim=1)
    draws = torch.rand((2, tokens), generator=generator)
    commit = torch.zeros(tokens, dtype=torch.int64).to(torch.uint32).cuda()
    committed = torch.zeros(tokens, dtype=torch.int64).to(torch.uint32).cuda()

    unchosen = torch.zeros(tokens, dtype=torch.int64).to(torch.uint32).cuda()
    kernel.accept[(rows,)](
        unchosen,
        ids.reshape(-1).to(torch.uint32).cuda(),
        i32(CHAIN * rows),
        torch.arange(0, tokens + 1, WIDTH, dtype=torch.int64)
        .to(torch.uint32)
        .cuda(),
        torch.zeros(1, dtype=torch.float32).cuda(),
        draws.cuda(),
        target.repeat(rows, 1).contiguous().cuda(),
        drafting.repeat(rows, 1).contiguous().cuda(),
        commit,
        committed,
        rows,
        tokens,
        VOCABULARY,
        VOCABULARY,
        VOCABULARY,
        RULE=rule,
        RATES_LEN=1,
        BLOCK=WIDTH,
        TILE=TILE,
        HAS_DRAFT=draft is not None,
        num_warps=1,
    )
    flags = commit.to(torch.int64).cpu().reshape(rows, WIDTH)
    chosen = committed.to(torch.int64).cpu().reshape(rows, WIDTH)
    kept = flags.sum(dim=1) - 1
    following = torch.multinomial(
        target[1], rows, replacement=True, generator=generator
    )
    second = torch.where(kept >= 1, chosen[:, 1], following)
    return kept, chosen[:, 0], second


def chi_square_z(observed: torch.Tensor, expected: torch.Tensor) -> float:
    """The chi-square statistic of ``observed`` against ``expected`` counts.

    Over the cells that expect at least five, as a standard normal deviate by
    the Wilson-Hilferty transformation.
    """
    cells = expected >= 5
    statistic = float((((observed - expected) ** 2) / expected)[cells].sum())
    freedom = int(cells.sum()) - 1
    scaled = (statistic / freedom) ** (1 / 3)
    mean, spread = 1 - 2 / (9 * freedom), math.sqrt(2 / (9 * freedom))
    return (scaled - mean) / spread


def assert_target_distributed(
    first: torch.Tensor, second: torch.Tensor, target: torch.Tensor
) -> None:
    """The first two committed tokens follow ``target[0] x target[1]``."""
    observed = torch.bincount(
        first * VOCABULARY + second, minlength=VOCABULARY * VOCABULARY
    ).to(torch.float64)
    expected = (target[0][:, None] * target[1][None, :]).reshape(
        -1
    ).double() * SAMPLES
    assert chi_square_z(observed, expected) < 4.5


@pytest.mark.parametrize("rule", [STANDARD, BLOCK])
def test_sampled_drafts_commit_the_target_s_distribution(
    kernel: ModuleType, rule: int
) -> None:
    generator = torch.Generator().manual_seed(11 + rule)
    target = distributions(generator, 1.0)
    draft = distributions(generator, 1.0)

    kept, first, second = verify(kernel, rule, target, draft, generator)
    assert_target_distributed(first, second, target)

    # Speculative sampling keeps the first draft with probability
    # sum(min(p, q)) at its parent; block verification keeps at least as many
    # drafts in expectation.
    if rule == STANDARD:
        rate = float(torch.minimum(target[0], draft[0]).sum())
        error = math.sqrt(rate * (1 - rate) / SAMPLES)
        assert abs(float((kept >= 1).double().mean()) - rate) < 4.5 * error
    else:
        sampled, _, _ = verify(kernel, STANDARD, target, draft, generator)
        spread = float(kept.double().std()) / math.sqrt(SAMPLES)
        assert (
            float(kept.double().mean())
            >= float(sampled.double().mean()) - 4.5 * spread
        )


def test_block_verified_argmax_drafts_commit_the_target_s_distribution(
    kernel: ModuleType,
) -> None:
    generator = torch.Generator().manual_seed(17)
    target = distributions(generator, 1.0)

    _, first, second = verify(kernel, BLOCK, target, None, generator)
    assert_target_distributed(first, second, target)


@pytest.mark.parametrize("rule", [STANDARD, BLOCK])
def test_a_greedy_target_keeps_exactly_the_drafts_its_argmax_equals(
    kernel: ModuleType, rule: int
) -> None:
    # One-hot target distributions (a request at temperature zero): the drafts
    # stand while they are the target's argmax, and the token after them is the
    # argmax, whatever the drafter's distribution and the draws.
    generator = torch.Generator().manual_seed(23)
    argmax = [3, 5, 1, 6]
    target = torch.nn.functional.one_hot(
        torch.tensor(argmax), VOCABULARY
    ).float()
    draft = distributions(generator, 0.5)

    kept, first, second = verify(kernel, rule, target, draft, generator)
    assert bool((first == argmax[0]).all())
    assert bool((second == argmax[1]).all())
