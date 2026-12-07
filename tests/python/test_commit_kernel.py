"""The ``commit`` and ``compact_entries`` kernels on a GPU.

After every step's forward the base applies the step's commit flags and
proposal to the requests' progress on the device (``hlse::progress``):
a staged row commits its positions, a row on the device the root-to-node path
of its proposal tree that stands, compacted to a prefix of the row when it
is a branch, whose cache entries ``compact_entries`` then moves for every
appended context. Each case holds the kernels to a reference written here
from the operator's contract.
"""

from __future__ import annotations

import copy
import ctypes
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from hlse_testing.devices import check_cuda as _checked
from hlse_testing.kernels import u32

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

#: The kernels' directory, as the package compiles it.
KERNELS = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "sequence"
    / "commit"
)

NONE = 0xFFFFFFFF

#: The views one `compact_entries` launch binds at most.
VIEWS = 32
#: Words per `compact_entries` CTA (`kBlock` in `compact_entries.cu`).
COMPACT_BLOCK = 256


def _compile_cubin(tmp_path_factory, source: Path, stem: str):
    from cuda.bindings import driver
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, f"CUDA toolkit required to compile {source}"
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
    cubin = tmp_path_factory.mktemp(stem) / f"{stem}.cubin"
    subprocess.run(
        [
            str(Path(CUDA_HOME) / "bin" / "nvcc"),
            "-cubin",
            f"-arch={arch}",
            "-O3",
            "-std=c++17",
            "-o",
            str(cubin),
            str(source),
        ],
        check=True,
    )
    torch.empty(1, device="cuda")
    return _checked(driver.cuModuleLoad(str(cubin).encode()))


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    """The compiled ``commit`` CUDA function on the active GPU."""
    from cuda.bindings import driver

    mod = _compile_cubin(tmp_path_factory, KERNELS / "commit.cu", "commit")
    return _checked(driver.cuModuleGetFunction(mod, b"hlse_commit"))


@pytest.fixture(scope="module")
def compact(tmp_path_factory):
    """The compiled ``compact_entries`` CUDA functions on the active GPU."""
    from cuda.bindings import driver

    mod = _compile_cubin(
        tmp_path_factory, KERNELS / "compact_entries.cu", "compact_entries"
    )
    return {
        "u32": _checked(
            driver.cuModuleGetFunction(mod, b"hlse_compact_entries_u32")
        ),
        "u8": _checked(
            driver.cuModuleGetFunction(mod, b"hlse_compact_entries_u8")
        ),
    }


def i32(values: list[int]) -> torch.Tensor:
    """An I32 device tensor of ``values``."""
    return torch.tensor(values, dtype=torch.int32).cuda()


def ints(tensor: torch.Tensor) -> list:
    """The values of an integer device tensor, nested as its shape."""
    return tensor.to(torch.int64).cpu().tolist()


@dataclass
class Progress:
    """The slots' progress the operator advances, as host lists."""

    lengths: list[int]
    future: list[list[int]]
    future_parents: list[list[int]]
    logical: list[int]
    sampling: list[int]
    penalties: list[list[int]]
    #: The ids before each slot's next token, the oldest first, for a model
    #: whose layers read them; ``None`` for one that reads none.
    history: list[list[int]] | None = None
    #: The ring page each slot's recurrent state stands at, for a model that
    #: keeps one, and the padding row's.
    rotation: list[int] = field(default_factory=list)

    @classmethod
    def blank(
        cls, slots: int, width: int, vocabulary: int, history: int = 0
    ) -> Progress:
        """Progress of ``slots`` slots and the padding row, with values a
        commit that writes nothing leaves as they are, and a history of
        ``history`` ids a slot when it is not 0.
        """  # noqa: D205
        return cls(
            lengths=[100 + s for s in range(slots + 1)],
            future=[[7] * width for _ in range(slots + 1)],
            future_parents=[[5] * width for _ in range(slots + 1)],
            logical=[200 + s for s in range(slots + 1)],
            sampling=[300 + s for s in range(slots + 1)],
            penalties=[[0] * vocabulary for _ in range(slots)],
            history=[
                [400 + 10 * s + c for c in range(history)]
                for s in range(slots + 1)
            ]
            if history
            else None,
            rotation=[s % 3 for s in range(slots + 1)],
        )


@dataclass
class Step:
    """One step's inputs to ``commit``, as host lists."""

    rows: list[list[int]]
    sampled: list[list[int]]
    tokens: list[int]
    positions: list[int]
    drawn: list[int]
    parents: list[int]
    commit: list[int] | None = None
    proposal: list[list[int]] | None = None
    proposal_parents: list[list[int]] | None = None
    #: Each token's id; zeros when the step states none.
    ids: list[int] | None = None
    vocabulary: int = 64
    width: int = 4
    #: The pages of each slot's recurrent-state ring.
    ring: int = 4
    outputs: dict = field(default_factory=dict)

    def id_column(self) -> list[int]:
        """Each token's id, as the kernel reads them."""
        return self.ids if self.ids is not None else [0] * len(self.positions)


def reference(step: Step, progress: Progress) -> tuple[Progress, dict]:
    """The progress and outputs the operator's contract states for ``step``."""
    after = copy.deepcopy(progress)
    rows = len(step.rows)
    tokens = len(step.positions)
    committed = [0] * rows
    # A token of no row keeps what it held (`run` starts it at 9); every
    # token of a row moves nothing unless its row compacts a path.
    moves = [[9] * tokens, [9] * tokens]
    for _, first, count, *_ in step.rows:
        for at in range(first, min(first + count, tokens)):
            moves[0][at] = moves[1][at] = -1
    ids = step.id_column()

    def remember(slot: int, committed_ids: list[int]) -> None:
        # The slot's history continues with the ids its row commits.
        if after.history is not None:
            held = len(after.history[slot])
            after.history[slot] = (after.history[slot] + committed_ids)[-held:]

    def propose(row: int, slot: int) -> None:
        for column in range(step.width - 1):
            after.future[slot][1 + column] = NONE
            after.future_parents[slot][1 + column] = -1
        if step.proposal is None:
            return
        for column in range(step.width - 1):
            token = step.proposal[row][column]
            if token >= step.vocabulary:
                break
            after.future[slot][1 + column] = token
            after.future_parents[slot][1 + column] = (
                step.proposal_parents[row][column] + 1
            )

    for row, (fields, (logits, logits_rows, flags)) in enumerate(
        zip(step.rows, step.sampled)
    ):
        slot, first, count, _, _, start = fields[:6]
        counts = flags & 1 != 0
        if slot >= len(progress.penalties):
            continue
        if first + count > tokens:
            committed[row] = NONE
            continue

        if start != NONE:
            samples = logits_rows > 0 and count > 0
            token = step.tokens[logits + logits_rows - 1] if samples else 0
            if samples and (
                logits + logits_rows > len(step.tokens)
                or token >= step.vocabulary
            ):
                committed[row] = NONE
                continue
            committed[row] = count
            after.lengths[slot] = start + count
            remember(slot, ids[first : first + count])
            if samples:
                last = first + count - 1
                after.future[slot][0] = token
                after.future_parents[slot][0] = -1
                after.logical[slot] = step.positions[last] + 1
                after.sampling[slot] = step.drawn[last] + 1
                if counts:
                    after.penalties[slot][token] += 1
                propose(row, slot)
            continue

        held = min(count, logits_rows)
        if logits + held > len(step.tokens):
            committed[row] = NONE
            continue
        standing = [
            t
            for t in range(held)
            if step.commit is None or step.commit[logits + t] != 0
        ]
        path = (
            bool(standing)
            and standing[0] == 0
            and step.parents[first] == -1
            and all(
                step.parents[first + standing[k]] == standing[k - 1]
                for k in range(1, len(standing))
            )
            and all(step.tokens[logits + t] < step.vocabulary for t in standing)
        )
        if not path:
            committed[row] = NONE
            continue

        last = standing[-1]
        committed[row] = len(standing)
        after.lengths[slot] += len(standing)
        remember(slot, [ids[first + t] for t in standing])
        after.future[slot][0] = step.tokens[logits + last]
        after.future_parents[slot][0] = -1
        after.logical[slot] = step.positions[first + last] + 1
        after.sampling[slot] = step.drawn[first + last] + 1
        # The ring turns to the page that keeps the state after the last
        # standing token, which is the page the step read when every token
        # stands.
        if count > 1 and step.ring > 1 and last + 1 < count:
            after.rotation[slot] = (after.rotation[slot] + 1 + last) % step.ring
        propose(row, slot)
        for t in standing:
            if counts:
                after.penalties[slot][step.tokens[logits + t]] += 1
        for k, t in enumerate(standing):
            if t != k:
                moves[0][first + k] = first + t
                moves[1][first + k] = first + k

    return after, {
        "committed": committed,
        "cache_from": moves[0],
        "cache_into": moves[1],
    }


def run(
    kernel: Any, step: Step, progress: Progress, block: int = 4
) -> tuple[Progress, dict]:
    """The progress and outputs the kernel computes for ``step``."""
    rows = len(step.rows)
    tokens = len(step.positions)
    width = step.width
    lengths = i32(progress.lengths)
    future = u32(sum(progress.future, [])).reshape(-1, width)
    future_parents = i32(sum(progress.future_parents, [])).reshape(-1, width)
    logical = i32(progress.logical)
    sampling = i32(progress.sampling)
    penalties = i32(sum(progress.penalties, [])).reshape(-1, step.vocabulary)
    rotation = u32(progress.rotation)
    # The outputs start at values no rule writes.
    committed = u32([9] * rows)
    cache_from = i32([9] * tokens)
    cache_into = i32([9] * tokens)

    tokens_u32 = u32(step.tokens)
    history = (
        u32(sum(progress.history, [])).reshape(len(progress.history), -1)
        if progress.history is not None
        else None
    )
    held = history.shape[1] if history is not None else 0
    # A tensor the kernel does not read stands in for an unbound one.
    commit = u32(step.commit) if step.commit is not None else tokens_u32
    proposal = (
        u32(sum(step.proposal, [])) if step.proposal is not None else tokens_u32
    )
    proposal_parents = (
        i32(sum(step.proposal_parents, []))
        if step.proposal_parents is not None
        else lengths
    )

    from cuda.bindings import driver

    rows_t = u32(sum(step.rows, [])).reshape(rows, 6)
    sampled_t = u32(sum(step.sampled, [])).reshape(rows, 3)
    positions_t = i32(step.positions)
    drawn_t = i32(step.drawn)
    parents_t = i32(step.parents)
    ids_t = u32(step.id_column())
    history_t = history if history is not None else tokens_u32

    args = [
        ctypes.c_void_p(rows_t.data_ptr()),
        ctypes.c_void_p(sampled_t.data_ptr()),
        ctypes.c_void_p(tokens_u32.data_ptr()),
        ctypes.c_void_p(commit.data_ptr()),
        ctypes.c_void_p(proposal.data_ptr()),
        ctypes.c_void_p(proposal_parents.data_ptr()),
        ctypes.c_void_p(positions_t.data_ptr()),
        ctypes.c_void_p(drawn_t.data_ptr()),
        ctypes.c_void_p(parents_t.data_ptr()),
        ctypes.c_void_p(ids_t.data_ptr()),
        ctypes.c_void_p(lengths.data_ptr()),
        ctypes.c_void_p(future.data_ptr()),
        ctypes.c_void_p(future_parents.data_ptr()),
        ctypes.c_void_p(logical.data_ptr()),
        ctypes.c_void_p(sampling.data_ptr()),
        ctypes.c_void_p(penalties.data_ptr()),
        ctypes.c_void_p(history_t.data_ptr()),
        ctypes.c_void_p(committed.data_ptr()),
        ctypes.c_void_p(rotation.data_ptr()),
        ctypes.c_void_p(cache_from.data_ptr()),
        ctypes.c_void_p(cache_into.data_ptr()),
        ctypes.c_int64(len(progress.penalties)),
        ctypes.c_int64(tokens),
        ctypes.c_int64(len(step.tokens)),
        ctypes.c_int64(step.vocabulary),
        ctypes.c_int32(width),
        ctypes.c_int32(int(step.commit is None)),
        ctypes.c_int32(int(step.proposal is not None)),
        ctypes.c_int32(held),
        ctypes.c_int32(step.ring),
    ]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    stream = torch.cuda.current_stream().cuda_stream
    _checked(
        driver.cuLaunchKernel(kernel, rows, 1, 1, 32, 1, 1, 0, stream, ptrs, 0)
    )
    torch.cuda.synchronize()
    after = Progress(
        lengths=ints(lengths),
        future=ints(future),
        future_parents=ints(future_parents),
        logical=ints(logical),
        sampling=ints(sampling),
        penalties=ints(penalties),
        history=ints(history) if history is not None else None,
        rotation=ints(rotation),
    )
    outputs = {
        "committed": ints(committed),
        "cache_from": ints(cache_from),
        "cache_into": ints(cache_into),
    }
    step.outputs = outputs
    return after, outputs


def device_row(
    slot: int, first: int, count: int, logits: int, flags: int = 1
) -> tuple[list[int], list[int]]:
    """A row that continues from its slot's progress, and its logits rows."""
    return [slot, first, count, count, 0, NONE], [logits, count, flags]


def staged_row(
    slot: int, first: int, count: int, start: int, logits: int, samples: bool
) -> tuple[list[int], list[int]]:
    """A prompt chunk at cache position ``start``, and its logits row."""
    return (
        [slot, first, count, count, 0, start],
        [logits, int(samples), 1],
    )


def tree_step(
    parents: list[int], commit: list[int], vocabulary: int = 64
) -> Step:
    """A verification of one row on slot 1 whose proposal tree is
    ``parents`` and whose standing flags are ``commit``, at length 40 and
    rotary position 40: each token's rotary and draw positions are its depth
    after 40 and 41.
    """  # noqa: D205
    count = len(parents)
    depth = [0] * count
    for t in range(1, count):
        depth[t] = depth[parents[t]] + 1 if parents[t] >= 0 else 0
    fields, sampled = device_row(1, 0, count, 0)
    return Step(
        rows=[fields],
        sampled=[sampled],
        tokens=[10 + t for t in range(count)],
        positions=[40 + d for d in depth],
        drawn=[41 + d for d in depth],
        parents=parents,
        commit=commit,
        proposal=[[30 + column for column in range(count - 1)]],
        proposal_parents=[list(range(-1, count - 2))],
        vocabulary=vocabulary,
        width=count,
        ring=count,
    )


def check(
    kernel: Any, step: Step, slots: int, block: int = 4, history: int = 0
) -> dict:
    """Runs ``step`` on fresh progress of ``slots`` slots, with a history of
    ``history`` ids a slot when it is not 0, and holds the kernel's progress
    and outputs to the reference's; returns the outputs, with the slots'
    rotations after the step.
    """  # noqa: D205
    progress = Progress.blank(slots, step.width, step.vocabulary, history)
    expected, outputs = reference(step, progress)
    after, computed = run(kernel, step, progress, block)
    assert computed == outputs
    assert after == expected
    return {**computed, "rotation": after.rotation}


def test_a_chain_commits_its_standing_prefix(kernel: Any) -> None:
    # Slot 0 verifies a chain of three drafts of which two stand; slot 2 one
    # of which none stands, its future token alone.
    first, first_sampled = device_row(0, 0, 4, 0)
    second, second_sampled = device_row(2, 4, 4, 4)
    step = Step(
        rows=[first, second],
        sampled=[first_sampled, second_sampled],
        tokens=[11, 12, 13, 14, 21, 22, 23, 24],
        positions=[9, 10, 11, 12, 30, 31, 32, 33],
        drawn=[10, 11, 12, 13, 31, 32, 33, 34],
        parents=[-1, 0, 1, 2, -1, 0, 1, 2],
        commit=[1, 1, 1, 0, 1, 0, 0, 0],
        proposal=[[61, 62, 63], [5, 6, 63]],
        proposal_parents=[[-1, 0, 1], [-1, -1, 0]],
    )
    outputs = check(kernel, step, slots=3)

    assert outputs["committed"] == [3, 1]
    # Each ring turns to the page that keeps the state after its row's last
    # standing token: slot 0 from page 0 by three, slot 2 from page 2 by one.
    assert outputs["rotation"] == [3, 1, 3, 0]
    # A prefix moves no entry.
    assert outputs["cache_from"] == [-1] * 8
    assert outputs["cache_into"] == [-1] * 8


@pytest.mark.parametrize("standing", [1, 2, 3, 4])
@pytest.mark.parametrize("ring", [1, 4])
def test_the_ring_turns_to_the_state_after_the_last_standing_token(
    kernel: Any, standing: int, ring: int
) -> None:
    # Slot 1, at ring page 1, verifies a chain of three drafts of which the
    # first `standing - 1` stand. Token `t < 3` kept its state in ring page
    # `(1 + 1 + t) % ring` and token 3 in the page the step read, so the ring
    # turns past the last standing token unless every draft stands. A ring of
    # one page (no spares) never turns.
    fields, sampled = device_row(1, 0, 4, 0)
    step = Step(
        rows=[fields],
        sampled=[sampled],
        tokens=[11, 12, 13, 14],
        positions=[40, 41, 42, 43],
        drawn=[41, 42, 43, 44],
        parents=[-1, 0, 1, 2],
        commit=[1] * standing + [0] * (4 - standing),
        proposal=[[61, 62, 63]],
        proposal_parents=[[-1, 0, 1]],
        ring=ring,
    )
    outputs = check(kernel, step, slots=2)

    expected = (1 + standing) % 4 if ring == 4 and standing < 4 else 1
    assert outputs["committed"] == [standing]
    assert outputs["rotation"] == [0, expected, 2]


def test_a_tree_branch_is_compacted_to_a_prefix(kernel: Any) -> None:
    # Tokens 1 and 2 follow the root, 3 follows 2, 4 follows 1; the branch
    # 0, 2, 3 stands. Its tokens move to row indices 0, 1, 2, and the slot
    # continues after token 3, whose state its live pages take.
    step = tree_step([-1, 0, 0, 2, 1], [1, 0, 1, 1, 0])
    outputs = check(kernel, step, slots=2)

    assert outputs["committed"] == [3]
    assert outputs["cache_from"] == [-1, 2, 3, -1, -1]
    assert outputs["cache_into"] == [-1, 1, 2, -1, -1]
    # Slot 1's ring of five turns from page 1 by four, past token 3.
    assert outputs["rotation"] == [0, 0, 2]


def test_a_branch_compacts_across_the_blocks_of_a_row(
    kernel: Any,
) -> None:
    # A chain of tokens 0..2, then a branch at 3 the path skips: 0, 1, 2, 4,
    # 5, 6, 7 stand, read four tokens at a time.
    step = tree_step([-1, 0, 1, 2, 2, 4, 5, 6], [1, 1, 1, 0, 1, 1, 1, 1])
    outputs = check(kernel, step, slots=2, block=4)

    assert outputs["committed"] == [7]
    assert outputs["cache_from"] == [-1, -1, -1, 4, 5, 6, 7, -1]
    assert outputs["cache_into"] == [-1, -1, -1, 3, 4, 5, 6, -1]


@pytest.mark.parametrize(
    ("parents", "commit"),
    [
        # Token 3 follows token 1, not the standing token 2 before it.
        ([-1, 0, 0, 1], [1, 0, 1, 1]),
        # Two siblings stand.
        ([-1, 0, 0, 1], [1, 1, 1, 0]),
        # The root does not stand.
        ([-1, 0, 0, 1], [0, 1, 0, 1]),
        # Nothing stands.
        ([-1, 0, 1, 2], [0, 0, 0, 0]),
        # A column that held no proposal has no parent: it is no path's.
        ([-1, -1, 1, 2], [1, 1, 0, 0]),
    ],
)
def test_a_standing_set_that_is_no_path_is_a_row_error(
    kernel: Any, parents: list[int], commit: list[int]
) -> None:
    outputs = check(kernel, tree_step(parents, commit), slots=2)

    assert outputs["committed"] == [NONE]
    # A row error keeps the ring where the step read it.
    assert outputs["rotation"] == [0, 1, 2]
    assert outputs["cache_from"] == [-1] * 4


def test_flags_past_a_rows_tokens_commit_none_of_them(
    kernel: Any,
) -> None:
    # A verification of two tokens laid over four logits rows (a stride
    # wider than its count), whose function states flags that are no 0/1
    # prefix: values other than one, and flags set on the logits rows past
    # its tokens. The row commits its two tokens and no position past them:
    # a flag counts a position, not its value, and only the row's own.
    fields = [1, 0, 2, 2, 0, NONE]
    step = Step(
        rows=[fields],
        sampled=[[0, 4, 1]],
        tokens=[11, 12, 13, 14],
        positions=[40, 41],
        drawn=[41, 42],
        parents=[-1, 0],
        commit=[7, 3, 1, 1],
    )
    progress = Progress.blank(2, step.width, step.vocabulary)
    after, outputs = run(kernel, step, progress, block=4)

    assert outputs["committed"] == [2]
    assert after.lengths[1] == progress.lengths[1] + 2
    # The slot continues after its last token, from the token chosen there.
    assert after.logical[1] == 42
    assert after.future[1][0] == 12
    assert check(kernel, step, slots=2) == {
        **outputs,
        "rotation": after.rotation,
    }


def test_a_staged_row_commits_its_chunk_and_samples_after_it(
    kernel: Any,
) -> None:
    # Slot 0 computes a middle chunk of six tokens from cache position 8 and
    # samples nothing; slot 1 its prompt's last chunk of three from 4, whose
    # token after it is 44; slot 2, padding, holds a chunk on no slot.
    middle, middle_sampled = staged_row(0, 0, 6, 8, 0, samples=False)
    last, last_sampled = staged_row(1, 6, 3, 4, 0, samples=True)
    padding = [NONE, 9, 0, 1, 0, 0]
    step = Step(
        rows=[middle, last, padding],
        sampled=[middle_sampled, last_sampled, [0, 0, 0]],
        tokens=[44],
        positions=[8, 9, 10, 11, 12, 13, 4, 5, 6, 0],
        drawn=[9, 10, 11, 12, 13, 14, 5, 6, 7, 0],
        parents=[-1, 0, 1, 2, 3, 4, -1, 0, 1, -1],
        proposal=[[1, 2, 3], [33, 34, 64]],
        proposal_parents=[[-1, 0, 1], [-1, 0, 1]],
    )
    outputs = check(kernel, step, slots=3)

    assert outputs["committed"] == [6, 3, 0]
    assert outputs["cache_from"] == [-1] * 9 + [9]


def test_every_logits_row_stands_without_commit_flags(
    kernel: Any,
) -> None:
    # Decode rows of one token, no flags and no proposal: each commits its
    # token, and its future holds the token it chose alone.
    first, first_sampled = device_row(0, 0, 1, 0)
    second, second_sampled = device_row(1, 1, 1, 1)
    step = Step(
        rows=[first, second],
        sampled=[first_sampled, second_sampled],
        tokens=[17, 18],
        positions=[5, 9],
        drawn=[6, 10],
        parents=[-1, -1],
    )
    outputs = check(kernel, step, slots=2)

    assert outputs["committed"] == [1, 1]
    # A step of one token a row writes its state in its live page.
    assert outputs["rotation"] == [0, 1, 2]


def test_a_token_past_the_vocabulary_is_a_row_error(
    kernel: Any,
) -> None:
    # A verification whose standing token 1 chose a token past the
    # vocabulary, and a prompt chunk that sampled one.
    verified, verified_sampled = device_row(0, 0, 2, 0)
    chunk, chunk_sampled = staged_row(1, 2, 2, 0, 2, samples=True)
    step = Step(
        rows=[verified, chunk],
        sampled=[verified_sampled, chunk_sampled],
        tokens=[3, 64, 70],
        positions=[7, 8, 0, 1],
        drawn=[8, 9, 1, 2],
        parents=[-1, 0, -1, 0],
        commit=[1, 1, 1],
    )
    outputs = check(kernel, step, slots=2)

    assert outputs["committed"] == [NONE, NONE]


def test_penalties_count_only_the_rows_that_count_them(
    kernel: Any,
) -> None:
    # Two rows commit the same tokens; only the first counts its penalties,
    # and its two standing tokens of one id count twice.
    counted, counted_sampled = device_row(0, 0, 3, 0, flags=1)
    uncounted, uncounted_sampled = device_row(1, 3, 3, 3, flags=2)
    step = Step(
        rows=[counted, uncounted],
        sampled=[counted_sampled, uncounted_sampled],
        tokens=[5, 5, 6, 5, 5, 6],
        positions=[1, 2, 3, 1, 2, 3],
        drawn=[2, 3, 4, 2, 3, 4],
        parents=[-1, 0, 1, -1, 0, 1],
        commit=[1, 1, 1, 1, 1, 1],
    )
    progress = Progress.blank(2, step.width, step.vocabulary)
    after, _ = run(kernel, step, progress)

    assert after == reference(step, progress)[0]
    assert after.penalties[0][5] == 2
    assert after.penalties[0][6] == 1
    assert after.penalties[1] == [0] * step.vocabulary


def test_a_slots_history_takes_the_ids_of_the_positions_its_row_commits(
    kernel: Any,
) -> None:
    # Histories of three ids. Slot 0 verifies a chain of three drafts of
    # which two stand, slot 1 one whose drafts all fall; slot 2 computes a
    # middle chunk of five prompt tokens, slot 3 a last chunk of two; a
    # padding row commits nothing. Slot s's history starts at 400 + 10 s.
    accepted, accepted_sampled = device_row(0, 0, 4, 0)
    rejected, rejected_sampled = device_row(1, 4, 4, 4)
    middle, middle_sampled = staged_row(2, 8, 5, 16, 8, samples=False)
    last, last_sampled = staged_row(3, 13, 2, 3, 8, samples=True)
    padding = [NONE, 15, 0, 0, 0, 0]
    step = Step(
        rows=[accepted, rejected, middle, last, padding],
        sampled=[
            accepted_sampled,
            rejected_sampled,
            middle_sampled,
            last_sampled,
            [0, 0, 0],
        ],
        tokens=[11, 12, 13, 14, 21, 22, 23, 24, 44],
        positions=[9, 10, 11, 12, 30, 31, 32, 33, 16, 17, 18, 19, 20, 3, 4],
        drawn=[10, 11, 12, 13, 31, 32, 33, 34, 17, 18, 19, 20, 21, 4, 5],
        parents=[-1, 0, 1, 2, -1, 0, 1, 2, -1, 0, 1, 2, 3, -1, 0],
        commit=[1, 1, 1, 0, 1, 0, 0, 0, 1],
        ids=[50, 51, 52, 53, 60, 61, 62, 63, 70, 71, 72, 73, 74, 80, 81],
    )
    progress = Progress.blank(4, step.width, step.vocabulary, history=3)
    after, outputs = run(kernel, step, progress)

    assert outputs["committed"] == [3, 1, 5, 2, 0]
    assert after.history == [
        # The root and the two drafts that stand.
        [50, 51, 52],
        # The root alone: the slot's last two ids, then it.
        [411, 412, 60],
        # A chunk of more tokens than the history: its last three.
        [72, 73, 74],
        [432, 80, 81],
        # The padding row is as it was.
        [440, 441, 442],
    ]
    assert check(kernel, step, slots=4, history=3) == {
        **outputs,
        "rotation": after.rotation,
    }


def test_a_slots_history_continues_across_verifications(
    kernel: Any,
) -> None:
    # Slot 0 verifies a chain of three drafts of which one stands, then a
    # chain of which every draft stands, then one of which none does: each
    # step's history is the one the step before left, which the host never
    # names.
    progress = Progress.blank(1, 4, 64, history=4)
    expected = [400, 401, 402, 403]
    for ids, commit in [
        ([20, 21, 22, 23], [1, 1, 0, 0]),
        ([30, 31, 32, 33], [1, 1, 1, 1]),
        ([40, 41, 42, 43], [1, 0, 0, 0]),
    ]:
        fields, sampled = device_row(0, 0, 4, 0)
        step = Step(
            rows=[fields],
            sampled=[sampled],
            tokens=[ids[1], ids[2], ids[3], 9],
            positions=[5, 6, 7, 8],
            drawn=[6, 7, 8, 9],
            parents=[-1, 0, 1, 2],
            commit=commit,
            ids=ids,
        )
        progress, _ = run(kernel, step, progress)
        standing = [ids[t] for t, flag in enumerate(commit) if flag]
        expected = (expected + standing)[-4:]
        assert progress.history[0] == expected

    assert progress.history[0] == [31, 32, 33, 40]


def test_a_compacted_branch_appends_its_path_to_the_history(
    kernel: Any,
) -> None:
    # The branch 0, 2, 3 of a tree of five tokens stands: the history takes
    # its ids in path order. A path read four tokens at a time across the
    # blocks of a row takes its last ids from the second block.
    branch = tree_step([-1, 0, 0, 2, 1], [1, 0, 1, 1, 0])
    branch.ids = [90, 91, 92, 93, 94]
    progress = Progress.blank(2, branch.width, branch.vocabulary, history=4)
    after, _ = run(kernel, branch, progress)
    assert after.history[1] == [413, 90, 92, 93]
    check(kernel, branch, slots=2, history=4)

    across = tree_step([-1, 0, 1, 2, 2, 4, 5, 6], [1, 1, 1, 0, 1, 1, 1, 1])
    across.ids = [60 + t for t in range(8)]
    progress = Progress.blank(2, across.width, across.vocabulary, history=3)
    after, _ = run(kernel, across, progress, block=4)
    assert after.history[1] == [65, 66, 67]
    check(kernel, across, slots=2, block=4, history=3)


def test_a_row_that_commits_nothing_leaves_its_history(
    kernel: Any,
) -> None:
    # A verification whose standing set is no path, and a prompt chunk that
    # sampled a token past the vocabulary: both row errors.
    broken = tree_step([-1, 0, 0, 1], [1, 1, 1, 0])
    chunk, chunk_sampled = staged_row(2, 4, 2, 0, 4, samples=True)
    step = Step(
        rows=broken.rows + [chunk],
        sampled=broken.sampled + [chunk_sampled],
        tokens=broken.tokens + [70],
        positions=broken.positions + [0, 1],
        drawn=broken.drawn + [1, 2],
        parents=broken.parents + [-1, 0],
        commit=broken.commit + [1],
        ids=[1, 2, 3, 4, 5, 6],
        width=broken.width,
    )
    progress = Progress.blank(3, step.width, step.vocabulary, history=2)
    after, outputs = run(kernel, step, progress)

    assert outputs["committed"] == [NONE, NONE]
    assert after.history == progress.history


def entries(units: int, page: int, entry: int) -> torch.Tensor:
    """An arena of ``units`` pages, each one layer's keys then values of a
    block, ``[units, 2, page, entry]`` I32, each word naming its own place.
    """  # noqa: D205
    shape = (units, 2, page, entry)
    return (
        torch.arange(int(torch.tensor(shape).prod()), dtype=torch.int32)
        .reshape(shape)
        .cuda()
    )


def apply_moves(
    cache: torch.Tensor,
    rows: list[list[int]],
    slots: list[list[int]],
    cache_from: list[int],
    cache_into: list[int],
) -> torch.Tensor:
    """The arena after the moves of every layer, one at a time in each row's
    order, through each layer's own cache slots (``slots[layer]``).
    """  # noqa: D205
    moved = cache.clone()
    page = cache.shape[2]
    for layer_slots in slots:
        for slot, first, count, *_ in rows:
            if slot == NONE:
                continue
            for at in range(first, first + count):
                source, destination = cache_from[at], cache_into[at]
                if source < 0 or destination < 0:
                    continue
                read, written = layer_slots[source], layer_slots[destination]
                moved[written // page, :, written % page] = moved[
                    read // page, :, read % page
                ]
    return moved


def launch_compact(
    compact: Any,
    contexts: list[tuple[torch.Tensor, list[list[int]]]],
    rows: list[list[int]],
    cache_from: list[int],
    cache_into: list[int],
    words: torch.dtype = torch.int32,
) -> None:
    """One ``compact_entries`` launch over the keys and values of every layer
    of every appended context, each context an arena ``cache`` with its
    layers' cache slots: each field a ``[units, page, entry]`` view of
    ``words`` whose unit stride is a page's, with its layer's slots, as the
    base lends every context's views to one call.
    """  # noqa: D205
    from cuda.bindings import driver

    held = []
    for cache, slots in contexts:
        as_words = cache.view(words)
        for layer_slots in slots:
            slots_t = torch.tensor(layer_slots, dtype=torch.int64).cuda()
            held.extend((as_words[:, half], slots_t) for half in (0, 1))
    assert len(held) <= VIEWS
    widest = max(view.shape[2] for view, _ in held)

    rows_t = u32(sum(rows, [])).reshape(len(rows), 6)
    into_t = i32(cache_into)
    from_t = i32(cache_from)
    fn = compact["u32"] if words == torch.int32 else compact["u8"]

    args = []
    for view, slots_t in held:
        units, page, entry = view.shape
        args += [
            ctypes.c_void_p(view.data_ptr()),
            ctypes.c_void_p(slots_t.data_ptr()),
            ctypes.c_int64(view.stride(0)),
            ctypes.c_int64(view.stride(1)),
            ctypes.c_int64(units),
            ctypes.c_int64(entry),
            ctypes.c_int64(page),
        ]
    for _ in range(VIEWS - len(held)):
        args += [ctypes.c_void_p(0), ctypes.c_void_p(0)]
        args += [ctypes.c_int64(0)] * 4 + [ctypes.c_int64(1)]
    args += [
        ctypes.c_void_p(rows_t.data_ptr()),
        ctypes.c_void_p(into_t.data_ptr()),
        ctypes.c_void_p(from_t.data_ptr()),
        ctypes.c_int64(len(cache_into)),
    ]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    stream = torch.cuda.current_stream().cuda_stream
    _checked(
        driver.cuLaunchKernel(
            fn,
            len(rows),
            len(held),
            -(-widest // COMPACT_BLOCK),
            32,
            1,
            1,
            0,
            stream,
            ptrs,
            0,
        )
    )
    torch.cuda.synchronize()


def test_compacted_entries_land_at_consecutive_positions(
    kernel: Any, compact: Any
) -> None:
    # Row 0 on slot 1: the tree branch 0, 2, 3 of five tokens stands, which
    # moves 2 to 1 and then 3 to 2 (the second reads where the first wrote
    # beside it). Row 1 on slot 2: a chain prefix. The context's own cache
    # slots of the tokens are its pages' (pages of four; row 0 at length 6,
    # so its tokens lie across two pages), each layer's pages its own.
    tree = tree_step([-1, 0, 0, 2, 1], [1, 0, 1, 1, 0])
    chain, chain_sampled = device_row(2, 5, 3, 5)
    step = Step(
        rows=tree.rows + [chain],
        sampled=tree.sampled + [chain_sampled],
        tokens=tree.tokens + [21, 22, 23],
        positions=tree.positions + [7, 8, 9],
        drawn=tree.drawn + [8, 9, 10],
        parents=tree.parents + [-1, 0, 1],
        commit=tree.commit + [1, 1, 0],
        width=5,
    )
    outputs = check(kernel, step, slots=3)
    assert outputs["cache_from"] == [-1, 2, 3, -1, -1, -1, -1, -1]
    assert outputs["cache_into"] == [-1, 1, 2, -1, -1, -1, -1, -1]

    slots = [[6, 7, 8, 9, 10, 17, 18, 19], [22, 23, 24, 25, 26, 1, 2, 3]]
    cache = entries(units=7, page=4, entry=6)
    expected = apply_moves(
        cache, step.rows, slots, outputs["cache_from"], outputs["cache_into"]
    )
    launch_compact(
        compact,
        [(cache, slots)],
        step.rows,
        outputs["cache_from"],
        outputs["cache_into"],
    )
    assert torch.equal(cache, expected)

    # Both fields of every layer hold the path's entries at positions 6, 7
    # and 8, the tokens' own at the slots of indices 0, 2 and 3 before.
    original = entries(units=7, page=4, entry=6)
    for layer_slots in slots:
        for k, t in enumerate([0, 2, 3]):
            written, read = layer_slots[k], layer_slots[t]
            assert torch.equal(
                cache[written // 4, :, written % 4],
                original[read // 4, :, read % 4],
            )
    # Nothing else moved: the chain's prefix, the other slots, and no layer's
    # entries in another layer's pages.
    changed = (cache != original).any(dim=(1, 3))
    assert changed.nonzero().tolist() == [[1, 3], [2, 0], [5, 3], [6, 0]]


def test_compaction_moves_bytes_of_any_entry_width(
    compact: Any,
) -> None:
    # Entries of six bytes read as bytes: the moves of a path 0, 2, 3, 5 of
    # a row of six tokens on its own pages.
    rows = [[0, 0, 6, 6, 0, NONE]]
    cache_from = [-1, 2, 3, 5, -1, -1]
    cache_into = [-1, 1, 2, 3, -1, -1]
    slots = [[4, 5, 6, 7, 8, 9]]
    cache = entries(units=4, page=4, entry=6).to(torch.uint8).contiguous()
    expected = apply_moves(cache, rows, slots, cache_from, cache_into)

    launch_compact(
        compact,
        [(cache, slots)],
        rows,
        cache_from,
        cache_into,
        words=torch.uint8,
    )
    assert torch.equal(cache, expected)


def test_compaction_leaves_rows_without_moves_alone(
    compact: Any,
) -> None:
    # A row on no slot names moves no commit wrote (a padding row's
    # outputs), and a prefix moves nothing.
    rows = [
        [NONE, 0, 2, 2, 0, NONE],
        [1, 2, 2, 2, 0, NONE],
    ]
    cache = entries(units=3, page=4, entry=4)
    original = cache.clone()

    launch_compact(
        compact, [(cache, [[1, 2, 3, 4]])], rows, [1, 0, -1, -1], [0, 1, -1, -1]
    )
    assert torch.equal(cache, original)


def test_a_step_of_chains_moves_nothing_in_any_context(compact: Any) -> None:
    # Two rows of chains of four tokens each: every path stands as a prefix,
    # so the commit names no move (every ``cache_into`` −1), and no context
    # of either layout changes, whatever its slots.
    rows = [[0, 0, 4, 4, 0, NONE], [1, 4, 4, 4, 0, NONE]]
    narrow = entries(units=5, page=4, entry=6)
    wide = entries(units=9, page=2, entry=300)
    originals = (narrow.clone(), wide.clone())
    contexts = [
        (narrow, [[0, 1, 2, 3, 8, 9, 10, 11], [12, 13, 14, 15, 4, 5, 6, 7]]),
        (wide, [[1, 2, 3, 4, 9, 10, 11, 12]]),
    ]

    launch_compact(compact, contexts, rows, [-1] * 8, [-1] * 8)
    assert torch.equal(narrow, originals[0])
    assert torch.equal(wide, originals[1])


def test_one_launch_moves_each_contexts_entries_as_its_own_moves_would(
    compact: Any,
) -> None:
    # Row 0's tree path 0, 2, 3 of five tokens stands (2 to 1, then 3 to 2);
    # row 1 is a chain. Three contexts of other page sizes, entry widths
    # (one wider than a CTA's 256 words) and layer counts, each layer under
    # its own slots (the pages of no two layers shared), move in one launch
    # exactly as each context's moves through its own slots alone.
    rows = [[0, 0, 5, 5, 0, NONE], [1, 5, 3, 3, 0, NONE]]
    cache_from = [-1, 2, 3, -1, -1, -1, -1, -1]
    cache_into = [-1, 1, 2, -1, -1, -1, -1, -1]
    contexts = [
        (
            entries(units=7, page=4, entry=6),
            [[6, 7, 8, 9, 10, 17, 18, 19], [22, 23, 24, 25, 26, 1, 2, 3]],
        ),
        (entries(units=6, page=2, entry=300), [[3, 4, 5, 6, 7, 8, 9, 10]]),
        (
            entries(units=4, page=8, entry=2),
            [
                [0, 1, 2, 3, 4, 16, 17, 18],
                [5, 6, 7, 8, 9, 19, 20, 21],
                [24, 25, 26, 27, 28, 29, 30, 31],
            ],
        ),
    ]
    expected = [
        apply_moves(cache, rows, slots, cache_from, cache_into)
        for cache, slots in contexts
    ]
    originals = [cache.clone() for cache, _ in contexts]

    launch_compact(compact, contexts, rows, cache_from, cache_into)
    for (cache, _), moved, original in zip(
        contexts, expected, originals, strict=True
    ):
        assert torch.equal(cache, moved)
        assert not torch.equal(cache, original)


def test_a_row_outside_the_slots_or_the_step_writes_nothing_past_them(
    kernel: Any,
) -> None:
    # Row 0 names the slot tables' padding row (slot 2 of 2 slots); row 1
    # claims tokens past the step's; row 2 logits rows past the step's.
    padding, padding_sampled = device_row(2, 0, 1, 0)
    past, past_sampled = device_row(0, 1, 4, 1)
    beyond, beyond_sampled = device_row(1, 2, 1, 3)
    step = Step(
        rows=[padding, past, beyond],
        sampled=[padding_sampled, past_sampled, beyond_sampled],
        tokens=[3, 4, 5],
        positions=[1, 2, 3],
        drawn=[2, 3, 4],
        parents=[-1, -1, -1],
    )
    outputs = check(kernel, step, slots=2)

    assert outputs["committed"] == [0, NONE, NONE]
