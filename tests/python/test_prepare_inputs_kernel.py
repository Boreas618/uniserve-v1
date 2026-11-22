"""The ``prepare_inputs`` kernel on a GPU (``builtin-kernels``).

Every step's inputs come from the requests' progress on the device: a staged
row takes its prompt tokens and positions, any other row its next token and
its proposals, at its length's cache positions, its page table's cache slots
and its stream's draws (``evoserve::progress``). The draws are the base's
Philox addressing (``backends/engine/src/batch/philox.rs``), checked here
against the Random123 known-answer vectors the base's own test states.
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
    / "progress"
    / "prepare_inputs.py"
)

NONE = 0xFFFFFFFF
MASK = 0xFFFFFFFF


def philox4x32_10(counter: list[int], key: list[int]) -> list[int]:
    """Philox4x32-10 as the base computes it (``philox.rs``)."""
    c = list(counter)
    k = list(key)
    for round in range(10):
        if round > 0:
            k = [(k[0] + 0x9E3779B9) & MASK, (k[1] + 0xBB67AE85) & MASK]
        p0 = 0xD2511F53 * c[0]
        p1 = 0xCD9E8D57 * c[2]
        c = [
            ((p1 >> 32) ^ c[1] ^ k[0]) & MASK,
            p1 & MASK,
            ((p0 >> 32) ^ c[3] ^ k[1]) & MASK,
            p0 & MASK,
        ]
    return c


def uniform(key: int, position: int, stage: int) -> float:
    """The base's draw of stream ``key`` at ``position`` and ``stage``."""
    words = philox4x32_10(
        [position & MASK, position >> 32, stage, 0], [key & MASK, key >> 32]
    )
    return (words[0] >> 8) * (1.0 / 16777216.0)


def test_the_reference_philox_is_random123s() -> None:
    assert philox4x32_10([0, 0, 0, 0], [0, 0]) == [
        0x6627E8D5,
        0xE169C58D,
        0xBC57AC4C,
        0x9B00DBD8,
    ]
    assert philox4x32_10([MASK] * 4, [MASK] * 2) == [
        0x408F276D,
        0x41C83B0E,
        0xA20BC7C6,
        0x6D5451FD,
    ]


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The kernel's module, loaded from its file."""
    spec = importlib.util.spec_from_file_location("prepare_inputs", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def u32(values: list[int]) -> torch.Tensor:
    """A U32 device tensor of ``values``."""
    return torch.tensor(values, dtype=torch.int64).to(torch.uint32).cuda()


def i32(values: list[int]) -> torch.Tensor:
    """An I32 device tensor of ``values``."""
    return torch.tensor(values, dtype=torch.int32).cuda()


def as_int(tensor: torch.Tensor) -> list[int]:
    """The values of an integer device tensor."""
    return [int(value) for value in tensor.to(torch.int64).cpu()]


def test_rows_take_their_staged_tokens_or_their_progress(
    kernel: ModuleType,
) -> None:
    page, pages, width = 4, 8, 4
    # Slot 0 continues a verification from length 9 at rotary 9: its future
    # token 70 and a chain of proposals 71, 72, 73. Slot 1 computes a prompt
    # chunk from length 0. Slot 2, the padding row, holds nothing.
    lengths = torch.tensor([9, 0, 0], dtype=torch.int32).cuda()
    logical = torch.tensor([9, 0, 0], dtype=torch.int32).cuda()
    sampling = torch.tensor([10, 0, 0], dtype=torch.int32).cuda()
    future = u32([70, 71, 72, 73] + [0] * 8).reshape(3, width)
    future_parents = (
        torch.tensor([-1, 0, 1, 2] + [-1] * 8, dtype=torch.int32)
        .cuda()
        .reshape(3, width)
    )
    # Row 0's pages are units 5, 6, 7, 0, ...; row 1's 3, 0, ...
    tables = u32(
        [5, 6, 7, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0] + [0] * 7
    ).reshape(3, pages)
    # Row 0: the verification, 4 tokens at stride 4; row 1: the prompt's 3
    # tokens, drawn from position 1, and a padding token; row 2: padding.
    rows = u32(
        [
            0, 0, 4, 4, 0, NONE, 0, 0,
            1, 4, 3, 4, 1, 0, 0, 0,
            2, 8, 0, 2, 0, NONE, 0, 0,
        ]
    ).reshape(3, 8)  # fmt: skip
    tokens = 10
    staged = u32([NONE] * 4 + [11, 12, 13] + [NONE] * 3)
    staged_positions = torch.tensor(
        [0] * 4 + [0, 1, 2] + [0] * 3, dtype=torch.int32
    ).cuda()
    # The prompt's cache slots are the host's: its unit 3's first entries.
    staged_slots = u32([NONE] * 4 + [12, 13, 14] + [NONE] * 3)
    keys = [0x1234_5678_9ABC_DEF0, 7, 0]
    seeds = u32(
        [word for key in keys for word in (key & MASK, key >> 32)]
    ).reshape(3, 2)

    ids = u32([9] * tokens)
    parents = torch.full((tokens,), 9, dtype=torch.int32).cuda()
    positions = torch.full((tokens,), 9, dtype=torch.int32).cuda()
    slots = u32([9] * tokens)
    draws = torch.full((2, tokens), 9.0, dtype=torch.float32).cuda()
    seq_lens = u32([9] * 3)
    checkpoints = u32([9] * 3)
    checkpoint_blocks = u32([9] * 3)
    refused = u32([9] * 3)
    # The prompt continues after row 1's chunk with token 14.
    staged_following = u32([NONE, 14, NONE])
    following = u32([9] * tokens)
    drawn = torch.full((tokens,), 9, dtype=torch.int32).cuda()

    kernel.prepare_inputs[(3,)](
        lengths,
        future,
        future_parents,
        logical,
        sampling,
        rows,
        staged,
        staged_positions,
        staged_slots,
        tables,
        tables,
        seeds,
        tables,
        staged_following,
        ids,
        parents,
        positions,
        slots,
        draws,
        seq_lens,
        checkpoints,
        checkpoint_blocks,
        refused,
        following,
        drawn,
        tokens,
        pages,
        pages,
        0,
        width=width,
        page_tokens=page,
        block=4,
    )

    assert as_int(ids) == [70, 71, 72, 73, 11, 12, 13, 0, 0, 0]
    assert as_int(parents) == [-1, 0, 1, 2, -1, 0, 1, -1, -1, -1]
    assert as_int(positions) == [9, 10, 11, 12, 0, 1, 2, 0, 0, 0]
    # Cache positions 9..12 of slot 0 lie in its pages 2 and 3 (units 7 and
    # none): entries 7·4 + 1 and on; 0..2 of slot 1 in its unit 3.
    assert as_int(slots) == [29, 30, 31, NONE, 12, 13, 14, NONE, NONE, NONE]
    assert as_int(seq_lens) == [13, 3, 0]
    # The verification's tokens precede the tokens it chooses; the prompt
    # chunk's precede its next staged token, and its last the prompt's 14.
    assert as_int(following) == [NONE] * 4 + [12, 13, 14] + [NONE] * 3
    assert as_int(drawn) == [10, 11, 12, 13, 1, 2, 3, 0, 0, 0]
    # Slot 0's position 12 names a page without a unit: the row is refused.
    # The prompt's slots are the host's, and the padding row places nothing.
    assert as_int(refused) == [1, 0, 0]

    expected = [
        [uniform(keys[0], position + 1, stage) for position in (9, 10, 11, 12)]
        + [uniform(keys[1], position + 1, stage) for position in (0, 1, 2)]
        + [0.0, 0.0, 0.0]
        for stage in (0, 1)
    ]
    # A uniform is a 24-bit dyadic value, exact in FP32: the device's draw
    # equals the base's.
    assert draws.cpu().tolist() == expected


def test_a_tree_of_proposals_takes_positions_by_depth(
    kernel: ModuleType,
) -> None:
    width = 4
    # Proposals 1 and 2 follow the future token; proposal 3 follows proposal 1.
    lengths = torch.tensor([4, 0], dtype=torch.int32).cuda()
    logical = torch.tensor([20, 0], dtype=torch.int32).cuda()
    sampling = torch.tensor([21, 0], dtype=torch.int32).cuda()
    future = u32([50, 51, 52, 53, 0, 0, 0, 0]).reshape(2, width)
    future_parents = (
        torch.tensor([-1, 0, 0, 1, -1, -1, -1, -1], dtype=torch.int32)
        .cuda()
        .reshape(2, width)
    )
    tables = u32([1, 2, 0, 0]).reshape(1, 4)
    rows = u32([0, 0, 4, 4, 0, NONE, 0, 0]).reshape(1, 8)
    staged = u32([NONE] * 4)
    staged_positions = torch.zeros(4, dtype=torch.int32).cuda()
    staged_slots = u32([NONE] * 4)
    seeds = u32([3, 0]).reshape(1, 2)
    ids = u32([0] * 4)
    parents = torch.zeros(4, dtype=torch.int32).cuda()
    positions = torch.zeros(4, dtype=torch.int32).cuda()
    slots = u32([0] * 4)
    draws = torch.zeros((2, 4), dtype=torch.float32).cuda()
    seq_lens = u32([0])
    checkpoints = u32([0])
    checkpoint_blocks = u32([0])
    refused = u32([9])
    following = u32([0] * 4)
    drawn = torch.zeros(4, dtype=torch.int32).cuda()

    kernel.prepare_inputs[(1,)](
        lengths,
        future,
        future_parents,
        logical,
        sampling,
        rows,
        staged,
        staged_positions,
        staged_slots,
        tables,
        tables,
        seeds,
        tables,
        u32([NONE]),
        ids,
        parents,
        positions,
        slots,
        draws,
        seq_lens,
        checkpoints,
        checkpoint_blocks,
        refused,
        following,
        drawn,
        4,
        4,
        4,
        0,
        width=width,
        page_tokens=4,
        block=4,
    )

    assert as_int(ids) == [50, 51, 52, 53]
    assert as_int(parents) == [-1, 0, 0, 1]
    assert as_int(positions) == [20, 21, 21, 22]
    # A token draws at the position of the token its choice is, by depth too.
    assert as_int(drawn) == [21, 22, 22, 23]
    assert as_int(following) == [NONE] * 4
    # Cache positions 4..7 take the slot's second page, unit 2, in order.
    assert as_int(slots) == [8, 9, 10, 11]
    assert as_int(refused) == [0]


def test_a_slot_without_proposals_still_reserves_its_positions(
    kernel: ModuleType,
) -> None:
    width = 3
    # The slot holds its future token 40 and no proposal; the row asks for
    # five positions, past the future columns: each embeds id 0, continues
    # the chain and takes its cache slot.
    lengths = torch.tensor([6, 0], dtype=torch.int32).cuda()
    logical = torch.tensor([6, 0], dtype=torch.int32).cuda()
    sampling = torch.tensor([7, 0], dtype=torch.int32).cuda()
    future = u32([40, NONE, NONE, 0, 0, 0]).reshape(2, width)
    future_parents = (
        torch.tensor([-1, 0, 1, -1, -1, -1], dtype=torch.int32)
        .cuda()
        .reshape(2, width)
    )
    tables = u32([1, 2, 3, 0]).reshape(1, 4)
    rows = u32([0, 0, 5, 5, 0, NONE, 0, 0]).reshape(1, 8)
    staged = u32([NONE] * 5)
    outputs = [
        u32([9] * 5),
        torch.zeros(5, dtype=torch.int32).cuda(),
        torch.zeros(5, dtype=torch.int32).cuda(),
        u32([9] * 5),
        torch.zeros((2, 5), dtype=torch.float32).cuda(),
        u32([0]),
        u32([0]),
        u32([0]),
        u32([9]),
    ]
    ids, parents, positions, slots, _, seq_lens, _, _, refused = outputs
    following = u32([0] * 5)
    drawn = torch.zeros(5, dtype=torch.int32).cuda()

    kernel.prepare_inputs[(1,)](
        lengths,
        future,
        future_parents,
        logical,
        sampling,
        rows,
        staged,
        torch.zeros(5, dtype=torch.int32).cuda(),
        u32([NONE] * 5),
        tables,
        tables,
        u32([3, 0]).reshape(1, 2),
        tables,
        u32([NONE]),
        *outputs,
        following,
        drawn,
        5,
        4,
        4,
        0,
        width=width,
        page_tokens=4,
        block=8,
    )

    assert as_int(ids) == [40, 0, 0, 0, 0]
    assert as_int(parents) == [-1, -1, -1, 2, 3]
    assert as_int(positions) == [6, 6, 6, 9, 10]
    # Cache positions 6..10: unit 2's offsets 2, 3, then unit 3's 0..2.
    assert as_int(slots) == [10, 11, 12, 13, 14]
    assert as_int(seq_lens) == [11]
    assert as_int(drawn) == [7, 7, 7, 10, 11]
    assert as_int(refused) == [0]


def test_a_page_whose_writable_bit_is_clear_takes_no_slot_and_refuses_its_row(
    kernel: ModuleType,
) -> None:
    width, page = 1, 4
    # Two decode rows of one token: slot 0's position 5 lies in its writable
    # unit 7, slot 1's position 6 in unit 8, a shared block whose bit is clear.
    lengths = torch.tensor([5, 6, 0], dtype=torch.int32).cuda()
    positions_of = torch.tensor([5, 6, 0], dtype=torch.int32).cuda()
    future = u32([11, 12, 0]).reshape(3, width)
    future_parents = torch.full((3, width), -1, dtype=torch.int32).cuda()
    tables = u32([0, 7, 0, 8]).reshape(2, 2)
    writable = u32([0, 1, 0, 0]).reshape(2, 2)
    rows = u32(
        [
            0, 0, 1, 1, 0, NONE, 0, 0,
            1, 1, 1, 1, 0, NONE, 0, 0,
        ]
    ).reshape(2, 8)  # fmt: skip
    slots = u32([9, 9])
    refused = u32([9, 9])

    kernel.prepare_inputs[(2,)](
        lengths,
        future,
        future_parents,
        positions_of,
        positions_of,
        rows,
        u32([NONE, NONE]),
        torch.zeros(2, dtype=torch.int32).cuda(),
        u32([NONE, NONE]),
        tables,
        writable,
        u32([1, 0, 1, 0]).reshape(2, 2),
        tables,
        u32([NONE, NONE]),
        u32([0, 0]),
        torch.zeros(2, dtype=torch.int32).cuda(),
        torch.zeros(2, dtype=torch.int32).cuda(),
        slots,
        torch.zeros((2, 2), dtype=torch.float32).cuda(),
        u32([0, 0]),
        u32([0, 0]),
        u32([0, 0]),
        refused,
        u32([0, 0]),
        torch.zeros(2, dtype=torch.int32).cuda(),
        2,
        2,
        2,
        0,
        width=width,
        page_tokens=page,
        block=4,
    )

    assert as_int(slots) == [7 * 4 + 1, NONE]
    assert as_int(refused) == [0, 1]


def test_a_staged_token_is_followed_by_the_next_prompt_token(
    kernel: ModuleType,
) -> None:
    # Row 0 computes the chunk 31, 32, 33 of a prompt that continues with 34;
    # row 1 the last chunk 41, 42 of another prompt, which ends there, so the
    # token after its last is the one the step samples.
    rows = u32(
        [
            0, 0, 3, 3, 5, 5, 0, 0,
            1, 3, 2, 2, 0, 0, 0, 0,
        ]
    ).reshape(2, 8)  # fmt: skip
    staged = u32([31, 32, 33, 41, 42])
    tables = u32([1, 2, 3, 4, 5, 6, 7, 8]).reshape(2, 4)
    following = u32([9] * 5)
    drawn = torch.full((5,), 9, dtype=torch.int32).cuda()

    kernel.prepare_inputs[(2,)](
        torch.zeros(3, dtype=torch.int32).cuda(),
        u32([0] * 6).reshape(3, 2),
        torch.full((3, 2), -1, dtype=torch.int32).cuda(),
        torch.zeros(3, dtype=torch.int32).cuda(),
        torch.zeros(3, dtype=torch.int32).cuda(),
        rows,
        staged,
        torch.tensor([5, 6, 7, 0, 1], dtype=torch.int32).cuda(),
        u32([21, 22, 23, 4, 5]),
        tables,
        tables,
        u32([1, 0, 2, 0]).reshape(2, 2),
        tables,
        u32([34, NONE]),
        u32([0] * 5),
        torch.zeros(5, dtype=torch.int32).cuda(),
        torch.zeros(5, dtype=torch.int32).cuda(),
        u32([0] * 5),
        torch.zeros((2, 5), dtype=torch.float32).cuda(),
        u32([0, 0]),
        u32([0, 0]),
        u32([0, 0]),
        u32([9, 9]),
        following,
        drawn,
        5,
        4,
        4,
        0,
        width=2,
        page_tokens=4,
        block=4,
    )

    assert as_int(following) == [32, 33, 34, 42, NONE]
    # Each staged token draws from its row's first draw position on.
    assert as_int(drawn) == [5, 6, 7, 0, 1]
