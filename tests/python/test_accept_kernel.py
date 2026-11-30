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
drafter's distribution, which a chi-square test over many rows checks. They
read the distribution each draft was drawn from in place, in the table the
request slots keep (``AcceptArgs::draft``), at the row each token names
(``AcceptArgs::draft_rows``), which the base's ``commit`` operator installs
with each row's proposal.
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import subprocess
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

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
    ROOT / "builtin-kernels" / "kernels" / "sequence" / "commit" / "commit.cu"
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


def _checked(result):
    from cuda.bindings import driver

    err = result[0] if isinstance(result, tuple) else result
    assert err == driver.CUresult.CUDA_SUCCESS, f"CUDA driver error {err}"
    return (
        result[1]
        if isinstance(result, tuple) and len(result) == 2
        else result[1:]
    )


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The acceptance kernel's module."""
    return load(ACCEPT)


@pytest.fixture(scope="module")
def commit_kernels(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[dict[str, Any]]:
    """The compiled ``evoserve_commit`` and ``evoserve_commit_distributions``
    CUDA functions on the active GPU.
    """  # noqa: D205
    from cuda.bindings import driver
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, (
        "CUDA toolkit is required to compile commit.cu"
    )
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
    cubin = tmp_path_factory.mktemp("commit") / "commit.cubin"
    subprocess.run(
        [
            str(Path(CUDA_HOME) / "bin" / "nvcc"),
            "-cubin",
            f"-arch={arch}",
            "-O3",
            "-std=c++17",
            "-o",
            str(cubin),
            str(COMMIT),
        ],
        check=True,
    )
    torch.empty(1, device="cuda")
    mod = _checked(driver.cuModuleLoad(str(cubin).encode()))
    try:
        yield {
            "commit": _checked(
                driver.cuModuleGetFunction(mod, b"evoserve_commit")
            ),
            "distributions": _checked(
                driver.cuModuleGetFunction(
                    mod, b"evoserve_commit_distributions"
                )
            ),
        }
    finally:
        _checked(driver.cuModuleUnload(mod))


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
        i32([-1]),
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
    kernel: ModuleType, commit_kernels: dict[str, Any]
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

    slots = Slots(1, 64)
    slots.lengths[0] = 40
    committed_positions, _, cache_from, cache_into = launch_commit(
        commit_kernels,
        slots,
        rows=[[0, 0, WIDTH, WIDTH, 0, NONE]],
        sampled=[[0, WIDTH, 1]],
        tokens=committed[0],
        flags=flags[0],
        prepared=([40, 41, 41, 42], [41, 42, 42, 43], parents[0], ids[0]),
    )
    assert ints(committed_positions) == [3]
    assert ints(cache_from) == [-1, 2, 3, -1]
    assert ints(cache_into) == [-1, 1, 2, -1]
    # The slot continues after token 3 with the token chosen there, the
    # drafts 21 and 22 and that token counted.
    assert ints(slots.lengths) == [43, 0]
    assert ints(slots.future[0]) == [23, NONE, NONE, NONE]
    assert ints(slots.logical) == [43, 0]
    assert [int(v) for v in slots.penalties[0, [21, 22, 23]].cpu()] == [1, 1, 1]


class Slots:
    """The request slots' progress ``commit`` advances, zeroed: ``count`` slots
    and the padding row, of ``WIDTH`` future tokens over ``vocabulary``
    tokens, with the draft distributions table when ``distributions``.
    """  # noqa: D205

    def __init__(
        self, count: int, vocabulary: int, distributions: bool = False
    ) -> None:
        held = count + 1
        self.vocabulary = vocabulary
        self.lengths = i32([0] * held)
        self.future = u32([0] * held * WIDTH).reshape(held, WIDTH)
        self.future_parents = i32([0] * held * WIDTH).reshape(held, WIDTH)
        self.logical = i32([0] * held)
        self.sampling = i32([0] * held)
        self.penalties = i32([0] * count * vocabulary).reshape(
            count, vocabulary
        )
        self.distributions = (
            torch.full(
                (held, WIDTH - 1, vocabulary), -1.0, dtype=torch.float32
            ).cuda()
            if distributions
            else None
        )


def launch_commit(
    commit_kernels: dict[str, Any],
    slots: Slots,
    rows: list[list[int]],
    sampled: list[list[int]],
    tokens: list[int],
    flags: list[int],
    prepared: tuple[list[int], list[int], list[int], list[int]],
    proposal: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """The step's ``commit`` into ``slots``, as the base's launcher issues it.

    ``rows`` and ``sampled`` are the step's rows and their logits rows,
    ``tokens`` and ``flags`` each logits row's chosen token and commit flag,
    ``prepared`` each token's rotary and draw positions, parent and id, and
    ``proposal`` each row's proposed tokens, their parents and the
    distributions they were drawn from. A model of no token history. Where
    ``slots`` keep the draft distributions and the step proposes, the copy of
    the proposal's distributions follows on the stream. Returns the rows'
    committed counts and state sources and the tokens' entry moves.
    """
    from cuda.bindings import driver

    positions, drawn, parents, ids = prepared
    count, token_count, logit_count = len(rows), len(parents), len(tokens)
    out = [
        u32([9] * count),
        i32([9] * count),
        i32([9] * token_count),
        i32([9] * token_count),
    ]
    stated = u32(tokens)
    flags_of = u32(flags)
    positions_of = i32(positions)
    drawn_of = i32(drawn)
    parents_of = i32(parents)
    ids_of = u32(ids)
    rows_of = u32(sum(rows, [])).reshape(count, 6)
    sampled_of = u32(sum(sampled, [])).reshape(count, 3)
    prop_tokens = proposal[0] if proposal else stated
    prop_parents = proposal[1] if proposal else parents_of
    args = [
        ctypes.c_void_p(rows_of.data_ptr()),
        ctypes.c_void_p(sampled_of.data_ptr()),
        ctypes.c_void_p(stated.data_ptr()),
        ctypes.c_void_p(flags_of.data_ptr()),
        ctypes.c_void_p(prop_tokens.data_ptr()),
        ctypes.c_void_p(prop_parents.data_ptr()),
        ctypes.c_void_p(positions_of.data_ptr()),
        ctypes.c_void_p(drawn_of.data_ptr()),
        ctypes.c_void_p(parents_of.data_ptr()),
        ctypes.c_void_p(ids_of.data_ptr()),
        ctypes.c_void_p(slots.lengths.data_ptr()),
        ctypes.c_void_p(slots.future.data_ptr()),
        ctypes.c_void_p(slots.future_parents.data_ptr()),
        ctypes.c_void_p(slots.logical.data_ptr()),
        ctypes.c_void_p(slots.sampling.data_ptr()),
        ctypes.c_void_p(slots.penalties.data_ptr()),
        ctypes.c_void_p(stated.data_ptr()),
        ctypes.c_void_p(out[0].data_ptr()),
        ctypes.c_void_p(out[1].data_ptr()),
        ctypes.c_void_p(out[2].data_ptr()),
        ctypes.c_void_p(out[3].data_ptr()),
        ctypes.c_int64(slots.penalties.shape[0]),
        ctypes.c_int64(token_count),
        ctypes.c_int64(logit_count),
        ctypes.c_int64(slots.vocabulary),
        ctypes.c_int32(WIDTH),
        ctypes.c_int32(0),
        ctypes.c_int32(int(proposal is not None)),
        ctypes.c_int32(0),
    ]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    stream = torch.cuda.current_stream().cuda_stream
    _checked(
        driver.cuLaunchKernel(
            commit_kernels["commit"],
            count,
            1,
            1,
            32,
            1,
            1,
            0,
            stream,
            ptrs,
            0,
        )
    )
    if proposal is not None and slots.distributions is not None:
        # Tiles of 32 tokens, so a distribution spans several CTAs.
        tile = 32
        dist_args = [
            ctypes.c_void_p(rows_of.data_ptr()),
            ctypes.c_void_p(sampled_of.data_ptr()),
            ctypes.c_void_p(out[0].data_ptr()),
            ctypes.c_void_p(proposal[2].data_ptr()),
            ctypes.c_void_p(slots.distributions.data_ptr()),
            ctypes.c_int64(slots.penalties.shape[0]),
            ctypes.c_int64(slots.vocabulary),
            ctypes.c_int64(WIDTH),
            ctypes.c_int64(tile),
        ]
        dist_ptrs = (ctypes.c_void_p * len(dist_args))(
            *[ctypes.addressof(a) for a in dist_args]
        )
        _checked(
            driver.cuLaunchKernel(
                commit_kernels["distributions"],
                count,
                WIDTH - 1,
                -(-slots.vocabulary // tile),
                256,
                1,
                1,
                0,
                stream,
                dist_ptrs,
                0,
            )
        )
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("vocabulary", [80, 77])
def test_commit_installs_each_proposal_s_distributions_in_its_slot(
    commit_kernels: dict[str, Any], vocabulary: int
) -> None:
    # Three slots over aligned (80) and unaligned (77) vocabularies. Row 0
    # continues slot 2 from the device and keeps its first draft; row 1 is a
    # prompt chunk of slot 0 that samples; row 2 is a bucket's padding; row 3
    # continues slot 1, and its standing tokens are no path from its root, a
    # row error.
    slots = Slots(3, vocabulary, distributions=True)
    generator = torch.Generator().manual_seed(5)
    drawn_from = torch.rand(
        (4, WIDTH - 1, vocabulary), generator=generator
    ).cuda()
    proposal = (
        u32([7, 8, 9] * 4).reshape(4, WIDTH - 1),
        i32([-1, 0, 1] * 4).reshape(4, WIDTH - 1),
        drawn_from,
    )
    committed, _, _, _ = launch_commit(
        commit_kernels,
        slots,
        rows=[
            [2, 0, WIDTH, WIDTH, 0, NONE],
            [0, 4, 3, 3, 10, 10],
            [NONE, 7, 0, 0, 0, NONE],
            [1, 7, WIDTH, WIDTH, 0, NONE],
        ],
        sampled=[[0, WIDTH, 0], [4, 1, 0], [5, 0, 0], [5, WIDTH, 0]],
        tokens=[11, 12, 13, 14, 15, 16, 17, 18, 19],
        flags=[1, 1, 0, 0, 1, 0, 1, 0, 0],
        prepared=(
            [0, 1, 2, 3, 10, 11, 12, 0, 1, 2, 3],
            [0, 1, 2, 3, 10, 11, 12, 0, 1, 2, 3],
            [-1, 0, 1, 2, -1, 0, 1, -1, 0, 1, 2],
            [3, 4, 5, 6, 3, 4, 5, 3, 4, 5, 6],
        ),
        proposal=proposal,
    )

    assert ints(committed) == [2, 3, 0, NONE]
    table = slots.distributions.cpu()
    assert torch.equal(table[2], drawn_from[0].cpu())
    assert torch.equal(table[0], drawn_from[1].cpu())
    # The row error's slot and the padding row keep what they held.
    assert bool((table[1] == -1.0).all())
    assert bool((table[3] == -1.0).all())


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
    ``None``): ``[WIDTH, VOCABULARY]``, one distribution a depth for every
    row, or ``[SAMPLES, WIDTH - 1, VOCABULARY]``, each row's own. They are
    verified against ``target``, the target's distribution at every position
    whatever the prefix, the drafts' distributions read in place from a table
    of slots as the request slots keep them: row ``r``'s on a slot of a
    random permutation, the padding row a distribution no draft was drawn
    from. Returns each row's drafts kept, ``[SAMPLES]``, and the first two
    tokens the row's generation commits, ``[SAMPLES, 2]``: the second, when
    the row kept no draft, drawn from the target at position 1 as the next
    step would.
    """
    rows, tokens = SAMPLES, SAMPLES * WIDTH
    if draft is None:
        drafts = target.new_zeros((rows, WIDTH - 1), dtype=torch.int64)
        drafts[:] = target[: WIDTH - 1].argmax(dim=1)
        drawn_from = None
    else:
        if draft.dim() == 2:
            draft = (
                draft[: WIDTH - 1]
                .expand(rows, WIDTH - 1, VOCABULARY)
                .contiguous()
            )
        drafts = torch.stack(
            [
                torch.multinomial(
                    draft[:, depth], 1, generator=generator
                ).squeeze(1)
                for depth in range(WIDTH - 1)
            ],
            dim=1,
        )
        drawn_from = draft

    # The slots' table, `[rows + 1, WIDTH - 1, VOCABULARY]`, and each token's
    # row of it: `slot * (WIDTH - 1) + j - 1` for draft `j`, -1 for the root.
    slot = torch.randperm(rows, generator=generator)
    table = torch.full(
        (rows + 1, WIDTH - 1, VOCABULARY), 1.0 / VOCABULARY, dtype=torch.float32
    )
    if drawn_from is not None:
        table[slot] = drawn_from.float()
    depth = torch.arange(WIDTH - 1).unsqueeze(0)
    draft_rows = torch.cat(
        [
            torch.full((rows, 1), -1, dtype=torch.int64),
            slot.unsqueeze(1) * (WIDTH - 1) + depth,
        ],
        dim=1,
    )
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
        table.reshape(-1, VOCABULARY).contiguous().cuda(),
        draft_rows.reshape(-1).to(torch.int32).cuda(),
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


@pytest.mark.parametrize("rule", [STANDARD, BLOCK])
def test_drafts_drawn_from_each_row_s_own_distributions_commit_the_target_s(
    kernel: ModuleType, rule: int
) -> None:
    # Each row's drafts are drawn from distributions of its own, which the
    # kernel reads from the row's slot of the table: a row judged by another
    # row's distributions would no longer commit the target's.
    generator = torch.Generator().manual_seed(29 + rule)
    target = distributions(generator, 1.0)
    gamma = torch.distributions.Gamma(torch.full((VOCABULARY,), 0.3), 1.0)
    torch.manual_seed(int(torch.randint(1 << 30, (1,), generator=generator)))
    own = gamma.sample((SAMPLES, WIDTH - 1))
    own = own / own.sum(dim=2, keepdim=True)

    kept, first, second = verify(kernel, rule, target, own, generator)
    assert_target_distributed(first, second, target)

    # Speculative sampling keeps row r's first draft with probability
    # sum(min(p, q_r)) at its root.
    if rule == STANDARD:
        rates = torch.minimum(target[0], own[:, 0]).sum(dim=1).double()
        error = math.sqrt(float((rates * (1 - rates)).sum())) / SAMPLES
        mean = float((kept >= 1).double().mean())
        assert abs(mean - float(rates.mean())) < 4.5 * error
