"""The ``prepare_inputs`` kernel on a GPU (``builtin-kernels``).

Every step's inputs come from the requests' progress on the device: a staged
row takes its prompt tokens and positions, any other row its next token and
its proposals, at its length's cache positions, each layer's page table's
cache slots and its stream's draws (``hlse::progress``), and every row the
pages of its recurrent state (``hlse::context::Field``). The draws are the
base's Philox addressing (``backends/engine/src/batch/philox.rs``), checked here
against the Random123 known-answer vectors the base's own test states.
"""

from __future__ import annotations

import ctypes
import subprocess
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

#: The kernel's CUDA source, as the package compiles it.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "sequence"
    / "progress"
    / "prepare_inputs.cu"
)

NONE = 0xFFFFFFFF
MASK = 0xFFFFFFFF
#: A page column's value that names no page, as an int64.
NO_PAGE = -1
#: A cache slot that names no entry, as an int64.
NO_SLOT = -1
#: The bits of a row's ``refused`` word: a token names an entry it may not
#: write; an entry names a page past the arena's bound.
DENIED = 1
BEYOND = 2
#: An arena bound past every page a test's tables name.
UNBOUNDED = 1 << 62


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
def kernel(tmp_path_factory):
    """The compiled ``prepare_inputs`` CUDA function on the active GPU."""
    from cuda.bindings import driver
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, (
        "CUDA toolkit is required to compile prepare_inputs.cu"
    )
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
    cubin = tmp_path_factory.mktemp("prepare_inputs") / "prepare_inputs.cubin"
    subprocess.run(
        [
            str(Path(CUDA_HOME) / "bin" / "nvcc"),
            "-cubin",
            f"-arch={arch}",
            "-O3",
            "-std=c++20",
            str(SOURCE),
            "-o",
            str(cubin),
        ],
        check=True,
    )
    torch.zeros(1, device="cuda")
    module = _checked(driver.cuModuleLoadData(cubin.read_bytes()))
    function = _checked(driver.cuModuleGetFunction(module, b"prepare_inputs"))
    yield function
    _checked(driver.cuModuleUnload(module))


def as_int(tensor: torch.Tensor) -> list[int]:
    """The values of an integer device tensor."""
    return [int(value) for value in tensor.to(torch.int64).cpu()]


def i64(values: list[int]) -> torch.Tensor:
    """An I64 device tensor of ``values``."""
    return torch.tensor(values, dtype=torch.int64).cuda()


def launch(
    kernel: Any,
    *,
    rows: torch.Tensor,
    tables: torch.Tensor,
    tokens: int,
    width: int,
    page: int,
    lengths: torch.Tensor | None = None,
    future: torch.Tensor | None = None,
    future_parents: torch.Tensor | None = None,
    logical: torch.Tensor | None = None,
    sampling: torch.Tensor | None = None,
    staged: torch.Tensor | None = None,
    staged_positions: torch.Tensor | None = None,
    writable: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    state_tables: torch.Tensor | None = None,
    state_aligns: torch.Tensor | None = None,
    state_bytes: torch.Tensor | None = None,
    staged_following: torch.Tensor | None = None,
    bound: int = UNBOUNDED,
    steps: tuple[int, int] = (0, UNBOUNDED),
    spares: torch.Tensor | None = None,
    rotation: torch.Tensor | None = None,
    step_tokens: int = 0,
    align: int = 256,
    page_bytes: int = 256,
    block: int = 4,
    draft_draws: int = 0,
) -> dict[str, torch.Tensor]:
    """One launch over ``rows`` and ``tables``, its outputs by name.

    ``rows`` is ``[rows, 6]`` and ``tables`` ``[layers, rows, pages]``; every
    input the call is not given is empty or inert, and every output is filled
    with a sentinel first. ``bound`` is the bytes of the arena a table entry
    may name, ``align`` and ``page_bytes`` a KV page's alignment and bytes;
    a state page's bytes default to its field's alignment. ``steps`` is the
    first byte and the end of the mapped step pages. ``spares`` is
    ``[fields, slots, ring - 1]`` the byte offsets of each slot's spare ring
    pages and ``rotation`` ``[slots]`` the ring page each slot's state stands
    at, a ring of the live block alone at page 0 by default; ``step_tokens``
    is the step's token columns, none by default.
    ``draft_draws`` is the draws a drafter that draws its drafts takes after
    each token beside the token's own two.
    """
    count = rows.shape[0]
    layers, _, pages = tables.shape
    slots_count = count + 1
    lengths = (
        torch.zeros(slots_count, dtype=torch.int32).cuda()
        if lengths is None
        else lengths
    )
    if future is None:
        future = u32([0] * (slots_count * width)).reshape(slots_count, width)
    if future_parents is None:
        future_parents = torch.full(
            (slots_count, width), -1, dtype=torch.int32
        ).cuda()
    logical = torch.zeros_like(lengths) if logical is None else logical
    sampling = torch.zeros_like(lengths) if sampling is None else sampling
    staged = u32([NONE] * tokens) if staged is None else staged
    if staged_positions is None:
        staged_positions = torch.zeros(tokens, dtype=torch.int32).cuda()
    if writable is None:
        writable = u32([1] * (count * pages)).reshape(count, pages)
    seeds = u32([0] * (count * 2)).reshape(count, 2) if seeds is None else seeds
    if state_tables is None:
        state_tables = u32([NONE]).reshape(1, 1, 1)
        state_aligns = u32([256])
        fields, columns = 0, 1
    else:
        _, columns, fields = state_tables.shape
    if state_bytes is None:
        state_bytes = state_aligns.to(torch.int64)
    if staged_following is None:
        staged_following = u32([NONE] * count)
    if spares is None:
        spares = torch.empty(
            (max(fields, 1), slots_count - 1, 0), dtype=torch.int64
        ).cuda()
    _, spare_slots, spared = spares.shape
    if rotation is None:
        rotation = u32([0] * spare_slots)

    outputs = {
        "ids": u32([9] * tokens),
        "parents": torch.full((tokens,), 9, dtype=torch.int32).cuda(),
        "positions": torch.full((tokens,), 9, dtype=torch.int32).cuda(),
        "slots": torch.full((layers, tokens), 9, dtype=torch.int64).cuda(),
        "draws": torch.full(
            (2 + draft_draws, tokens), 9.0, dtype=torch.float32
        ).cuda(),
        "seq_lens": u32([9] * count),
        "checkpoints": u32([9] * count),
        "state_pages": torch.full(
            (max(fields, 1), count), 9, dtype=torch.int64
        ).cuda(),
        "checkpoint_pages": torch.full(
            (max(fields, 1), count), 9, dtype=torch.int64
        ).cuda(),
        "refused": u32([9] * count),
        "following": u32([9] * tokens),
        "drawn": torch.full((tokens,), 9, dtype=torch.int32).cuda(),
        "draft_rows": torch.full((tokens,), 9, dtype=torch.int32).cuda(),
    }
    step_pages = torch.full(
        (max(fields, 1), step_tokens), 9, dtype=torch.int64
    ).cuda()
    from cuda.bindings import driver

    bound_tensor = i64([bound, *steps])
    ptr_args = [
        lengths,
        future,
        future_parents,
        logical,
        sampling,
        rows,
        staged,
        staged_positions,
        tables,
        writable,
        seeds,
        state_tables,
        state_aligns,
        staged_following,
        *outputs.values(),
        bound_tensor,
        state_bytes,
        spares,
        rotation,
        step_pages,
    ]
    scalar_args = [
        step_tokens,
        spare_slots,
        spared + 1,
        align,
        page_bytes,
        tokens,
        layers,
        pages,
        fields,
        columns,
        width,
        page,
        draft_draws,
    ]
    c_args = [ctypes.c_uint64(t.data_ptr()) for t in ptr_args] + [
        ctypes.c_int64(int(v)) for v in scalar_args
    ]
    c_ptrs = (ctypes.c_void_p * len(c_args))(
        *(ctypes.addressof(a) for a in c_args)
    )
    _checked(
        driver.cuLaunchKernel(
            kernel,
            count,
            1,
            1,
            128,
            1,
            1,
            0,
            torch.cuda.current_stream().cuda_stream,
            ctypes.addressof(c_ptrs),
            0,
        )
    )
    torch.cuda.synchronize()
    outputs["step_pages"] = step_pages
    return outputs


def test_rows_take_their_staged_tokens_or_their_progress(
    kernel: Any,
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
    # Two layers, each page of a layer at an index of its own. Layer 0: row
    # 0's pages are 5, 6, 7, none; row 1's 3. Layer 1: row 0's 20, 0, 11,
    # none (index 0 is a page like any other); row 1's 2.
    tables = u32(
        [5, 6, 7, NONE] + [NONE] * 4
        + [3] + [NONE] * 7
        + [NONE] * 8
        + [20, 0, 11, NONE] + [NONE] * 4
        + [2] + [NONE] * 7
        + [NONE] * 8
    ).reshape(2, 3, pages)  # fmt: skip
    # Row 0: the verification, 4 tokens at stride 4; row 1: the prompt's 3
    # tokens, drawn from position 1, from cache position 0, and a padding
    # token; row 2: padding.
    rows = u32(
        [
            0, 0, 4, 4, 0, NONE,
            1, 4, 3, 4, 1, 0,
            2, 8, 0, 2, 0, NONE,
        ]
    ).reshape(3, 6)  # fmt: skip
    tokens = 10
    staged = u32([NONE] * 4 + [11, 12, 13] + [NONE] * 3)
    staged_positions = torch.tensor(
        [0] * 4 + [0, 1, 2] + [0] * 3, dtype=torch.int32
    ).cuda()
    keys = [0x1234_5678_9ABC_DEF0, 7, 0]
    seeds = u32(
        [word for key in keys for word in (key & MASK, key >> 32)]
    ).reshape(3, 2)

    out = launch(
        kernel,
        rows=rows,
        tables=tables,
        tokens=tokens,
        width=width,
        page=page,
        lengths=lengths,
        future=future,
        future_parents=future_parents,
        logical=logical,
        sampling=sampling,
        staged=staged,
        staged_positions=staged_positions,
        seeds=seeds,
        # The prompt continues after row 1's chunk with token 14.
        staged_following=u32([NONE, 14, NONE]),
    )

    assert as_int(out["ids"]) == [70, 71, 72, 73, 11, 12, 13, 0, 0, 0]
    assert as_int(out["parents"]) == [-1, 0, 1, 2, -1, 0, 1, -1, -1, -1]
    assert as_int(out["positions"]) == [9, 10, 11, 12, 0, 1, 2, 0, 0, 0]
    # Cache positions 9..12 of slot 0 lie in its pages 2 and 3 (layer 0's
    # index 7 and none, layer 1's 11 and none): entries 7·4 + 1 and on in
    # layer 0, 11·4 + 1 and on in layer 1. The prompt's positions 0..2 lie in
    # row 1's page 0: index 3 in layer 0, 2 in layer 1.
    assert as_int(out["slots"][0]) == [
        29, 30, 31, NO_SLOT, 12, 13, 14, NO_SLOT, NO_SLOT, NO_SLOT
    ]  # fmt: skip
    assert as_int(out["slots"][1]) == [
        45, 46, 47, NO_SLOT, 8, 9, 10, NO_SLOT, NO_SLOT, NO_SLOT
    ]  # fmt: skip
    assert as_int(out["seq_lens"]) == [13, 3, 0]
    # The verification's tokens precede the tokens it chooses; the prompt
    # chunk's precede its next staged token, and its last the prompt's 14.
    assert as_int(out["following"]) == [NONE] * 4 + [12, 13, 14] + [NONE] * 3
    assert as_int(out["drawn"]) == [10, 11, 12, 13, 1, 2, 3, 0, 0, 0]
    assert as_int(out["draft_rows"]) == [-1, 0, 1, 2, -1, -1, -1, -1, -1, -1]
    # Slot 0's position 12 names an entry without a page: the row is refused.
    # The prompt and the padding row are not.
    assert as_int(out["refused"]) == [1, 0, 0]
    # No recurrent state: no checkpoint.
    assert as_int(out["checkpoints"]) == [0, 0, 0]

    expected = [
        [uniform(keys[0], position + 1, stage) for position in (9, 10, 11, 12)]
        + [uniform(keys[1], position + 1, stage) for position in (0, 1, 2)]
        + [0.0, 0.0, 0.0]
        for stage in (0, 1)
    ]
    # A uniform is a 24-bit dyadic value, exact in FP32: the device's draw
    # equals the base's.
    assert out["draws"].cpu().tolist() == expected


def test_a_tree_of_proposals_takes_positions_by_depth(
    kernel: Any,
) -> None:
    width = 4
    # Proposals 1 and 2 follow the future token; proposal 3 follows proposal 1.
    out = launch(
        kernel,
        rows=u32([0, 0, 4, 4, 0, NONE]).reshape(1, 6),
        tables=u32([1, 2, NONE, NONE]).reshape(1, 1, 4),
        tokens=4,
        width=width,
        page=4,
        lengths=torch.tensor([4, 0], dtype=torch.int32).cuda(),
        logical=torch.tensor([20, 0], dtype=torch.int32).cuda(),
        sampling=torch.tensor([21, 0], dtype=torch.int32).cuda(),
        future=u32([50, 51, 52, 53, 0, 0, 0, 0]).reshape(2, width),
        future_parents=torch.tensor(
            [-1, 0, 0, 1, -1, -1, -1, -1], dtype=torch.int32
        )
        .cuda()
        .reshape(2, width),
        seeds=u32([3, 0]).reshape(1, 2),
    )

    assert as_int(out["ids"]) == [50, 51, 52, 53]
    assert as_int(out["parents"]) == [-1, 0, 0, 1]
    assert as_int(out["positions"]) == [20, 21, 21, 22]
    # A token draws at the position of the token its choice is, by depth too.
    assert as_int(out["drawn"]) == [21, 22, 22, 23]
    assert as_int(out["following"]) == [NONE] * 4
    # Cache positions 4..7 take the slot's second page, index 2, in order.
    assert as_int(out["slots"][0]) == [8, 9, 10, 11]
    assert as_int(out["refused"]) == [0]


def test_a_slot_without_proposals_still_reserves_its_positions(
    kernel: Any,
) -> None:
    width = 3
    # The slot holds its future token 40 and no proposal; the row asks for
    # five positions, past the future columns: each embeds id 0, continues
    # the chain and takes its cache slot.
    out = launch(
        kernel,
        rows=u32([0, 0, 5, 5, 0, NONE]).reshape(1, 6),
        tables=u32([1, 2, 3, NONE]).reshape(1, 1, 4),
        tokens=5,
        width=width,
        page=4,
        lengths=torch.tensor([6, 0], dtype=torch.int32).cuda(),
        logical=torch.tensor([6, 0], dtype=torch.int32).cuda(),
        sampling=torch.tensor([7, 0], dtype=torch.int32).cuda(),
        future=u32([40, NONE, NONE, 0, 0, 0]).reshape(2, width),
        future_parents=torch.tensor([-1, 0, 1, -1, -1, -1], dtype=torch.int32)
        .cuda()
        .reshape(2, width),
        seeds=u32([3, 0]).reshape(1, 2),
        block=8,
    )

    assert as_int(out["ids"]) == [40, 0, 0, 0, 0]
    assert as_int(out["parents"]) == [-1, -1, -1, 2, 3]
    assert as_int(out["positions"]) == [6, 6, 6, 9, 10]
    # Cache positions 6..10: index 2's offsets 2, 3, then index 3's 0..2.
    assert as_int(out["slots"][0]) == [10, 11, 12, 13, 14]
    assert as_int(out["seq_lens"]) == [11]
    assert as_int(out["drawn"]) == [7, 7, 7, 10, 11]
    assert as_int(out["refused"]) == [0]


def test_a_page_whose_writable_bit_is_clear_refuses_a_device_row_alone(
    kernel: Any,
) -> None:
    width, page = 1, 4
    # Two decode rows of one token: slot 0's position 5 lies in its writable
    # index 7, slot 1's position 6 in index 8, a shared block whose bit is
    # clear. Row 2 recomputes a staged prompt's last token at position 3, in
    # a shared block too: it writes nothing and is not refused.
    lengths = torch.tensor([5, 6, 0, 0], dtype=torch.int32).cuda()
    positions_of = torch.tensor([5, 6, 0, 0], dtype=torch.int32).cuda()
    rows = u32(
        [
            0, 0, 1, 1, 0, NONE,
            1, 1, 1, 1, 0, NONE,
            2, 2, 1, 1, 3, 3,
        ]
    ).reshape(3, 6)  # fmt: skip
    out = launch(
        kernel,
        rows=rows,
        tables=u32([0, 7, 0, 8, 4, NONE]).reshape(1, 3, 2),
        tokens=3,
        width=width,
        page=page,
        lengths=lengths,
        logical=positions_of,
        sampling=positions_of,
        future=u32([11, 12, 0, 0]).reshape(4, width),
        future_parents=torch.full((4, width), -1, dtype=torch.int32).cuda(),
        staged=u32([NONE, NONE, 99]),
        writable=u32([1, 1, 1, 0, 0, 0]).reshape(3, 2),
    )

    assert as_int(out["slots"][0]) == [7 * 4 + 1, NO_SLOT, NO_SLOT]
    assert as_int(out["refused"]) == [0, 1, 0]


def test_a_staged_token_is_followed_by_the_next_prompt_token(
    kernel: Any,
) -> None:
    # Row 0 computes the chunk 31, 32, 33 of a prompt that continues with 34;
    # row 1 the last chunk 41, 42 of another prompt, which ends there, so the
    # token after its last is the one the step samples.
    rows = u32(
        [
            0, 0, 3, 3, 5, 5,
            1, 3, 2, 2, 0, 0,
        ]
    ).reshape(2, 6)  # fmt: skip
    out = launch(
        kernel,
        rows=rows,
        tables=u32([1, 2, 3, 4, 5, 6, 7, 8]).reshape(1, 2, 4),
        tokens=5,
        width=2,
        page=4,
        staged=u32([31, 32, 33, 41, 42]),
        staged_positions=torch.tensor(
            [5, 6, 7, 0, 1], dtype=torch.int32
        ).cuda(),
        seeds=u32([1, 0, 2, 0]).reshape(2, 2),
        staged_following=u32([34, NONE]),
    )

    assert as_int(out["following"]) == [32, 33, 34, 42, NONE]
    # Each staged token draws from its row's first draw position on.
    assert as_int(out["drawn"]) == [5, 6, 7, 0, 1]
    # Positions 5..7 of row 0 lie in its page 1 (index 2), 0..1 of row 1 in
    # its page 0 (index 5).
    assert as_int(out["slots"][0]) == [9, 10, 11, 20, 21]


def test_a_drafter_s_draws_are_its_requests_at_the_drafts_positions(
    kernel: Any,
) -> None:
    # Row 0 verifies its future token and two proposals from draw position
    # 20; row 1 computes the last chunk of a prompt, drawn from position 3;
    # its third token is padding. A drafter that draws its 3 drafts draws the
    # draft at depth d after the token a step chooses at token t at that
    # token's draw position plus 1 + d, in its own stage (2), whatever the
    # token: each could be the last that stands.
    width, drafts = 3, 3
    lengths = torch.tensor([19, 0, 0], dtype=torch.int32).cuda()
    sampling = torch.tensor([20, 0, 0], dtype=torch.int32).cuda()
    future = u32([50, 51, 52] + [0] * 6).reshape(3, width)
    future_parents = (
        torch.tensor([-1, 0, 1] + [-1] * 6, dtype=torch.int32)
        .cuda()
        .reshape(3, width)
    )
    rows = u32(
        [
            0, 0, 3, 3, 0, NONE,
            1, 3, 2, 3, 3, 2,
        ]
    ).reshape(2, 6)  # fmt: skip
    keys = [0x0BAD_CAFE_1234_5678, 0xFEED_0000_0042]
    out = launch(
        kernel,
        rows=rows,
        tables=u32(list(range(16))).reshape(1, 2, 8),
        tokens=6,
        width=width,
        page=4,
        lengths=lengths,
        future=future,
        future_parents=future_parents,
        sampling=sampling,
        staged=u32([NONE] * 3 + [61, 62, NONE]),
        staged_positions=torch.tensor(
            [0, 0, 0, 2, 3, 0], dtype=torch.int32
        ).cuda(),
        seeds=u32(
            [word for key in keys for word in (key & MASK, key >> 32)]
        ).reshape(2, 2),
        draft_draws=drafts,
    )

    drawn = as_int(out["drawn"])
    assert drawn == [20, 21, 22, 3, 4, 0]
    owners = [keys[0]] * 3 + [keys[1]] * 2
    expected = [
        [uniform(key, position + 1 + depth, 2) for key, position in
         zip(owners, drawn)] + [0.0]
        for depth in range(drafts)
    ]  # fmt: skip
    # The two draws of every token are the ones they were, the drafter's
    # after them, each a 24-bit dyadic value exact in FP32.
    assert out["draws"][2:].cpu().tolist() == expected
    assert out["draws"][0].cpu().tolist() == [
        uniform(key, position, 0) for key, position in zip(owners, drawn)
    ] + [0.0]


def test_a_row_states_its_live_pages_and_the_last_boundary_every_field_holds(
    kernel: Any,
) -> None:
    page = 4
    # Three layer fields of different alignments; tables of 4 columns: the
    # live page, then the pages after positions 4, 8 and 12.
    aligns = [256, 1024, 65536]
    columns = 4
    # Row 0 advances from 3 by 8 tokens to 11, crossing 4 and 8. Column 2
    # (after 8) lacks field 1's page, so the checkpoint is at 4. Row 1
    # advances from 8 by 6 to 14, crossing 12, which every field holds. Row 2
    # decodes one token from 5 to 6, crossing no boundary. Row 3, padding,
    # holds no page.
    tables = [
        [[10, 11, 12, NONE], [20, 21, NONE, NONE], [30, 31, 32, NONE]],
        [[40, NONE, NONE, 43], [50, NONE, NONE, 53], [60, NONE, NONE, 63]],
        [[70, 71, 72, 73], [80, 81, 82, 83], [90, 91, 92, 93]],
        [[NONE] * 4] * 3,
    ]
    # The kernel reads [rows, columns, fields]: a column's fields side by side.
    flat = [
        row[field][column]
        for row in tables
        for column in range(columns)
        for field in range(len(aligns))
    ]
    rows = u32(
        [
            0, 0, 8, 8, 0, NONE,
            1, 8, 6, 6, 0, NONE,
            2, 14, 1, 1, 0, NONE,
            3, 15, 0, 0, 0, NONE,
        ]
    ).reshape(4, 6)  # fmt: skip
    out = launch(
        kernel,
        rows=rows,
        tables=u32([NONE] * 16).reshape(1, 4, 4),
        tokens=15,
        width=1,
        page=page,
        lengths=torch.tensor([3, 8, 5, 0, 0], dtype=torch.int32).cuda(),
        state_tables=u32(flat).reshape(4, columns, 3),
        state_aligns=u32(aligns),
        block=8,
    )

    assert as_int(out["checkpoints"]) == [4, 12, 0, 0]
    assert as_int(out["state_pages"].flatten()) == [
        index * align if index != NONE else NO_PAGE
        for f, align in enumerate(aligns)
        for index in (tables[0][f][0], tables[1][f][0], tables[2][f][0], NONE)
    ]
    assert as_int(out["checkpoint_pages"].flatten()) == [
        index * align if index != NONE else NO_PAGE
        for f, align in enumerate(aligns)
        for index in (tables[0][f][1], tables[1][f][3], NONE, NONE)
    ]


def test_a_kv_page_past_the_arenas_bound_takes_no_slot_and_refuses_its_row(
    kernel: Any,
) -> None:
    page, align, page_bytes = 4, 1024, 3072
    # Three decode rows of one token at position 5, in each row's page 1. The
    # arena holds 10 · 1024 bytes: row 0's index 7 spans [7168, 10240), the
    # last page inside; row 1's index 8 spans [8192, 11264), reaching past the
    # bound by one page's tail; row 2's index 4000 lies far past it, as an
    # entry of a page the arena gave back does. Row 2 is staged: the bound
    # refuses a staged row too.
    lengths = torch.tensor([5, 5, 0, 0], dtype=torch.int32).cuda()
    positions_of = torch.tensor([5, 5, 0, 0], dtype=torch.int32).cuda()
    rows = u32(
        [
            0, 0, 1, 1, 0, NONE,
            1, 1, 1, 1, 0, NONE,
            2, 2, 1, 1, 5, 5,
        ]
    ).reshape(3, 6)  # fmt: skip
    out = launch(
        kernel,
        rows=rows,
        tables=u32([0, 7, 0, 8, 0, 4000]).reshape(1, 3, 2),
        tokens=3,
        width=1,
        page=page,
        lengths=lengths,
        logical=positions_of,
        sampling=positions_of,
        future=u32([11, 12, 0, 0]).reshape(4, 1),
        future_parents=torch.full((4, 1), -1, dtype=torch.int32).cuda(),
        staged=u32([NONE, NONE, 99]),
        bound=10 * 1024,
        align=align,
        page_bytes=page_bytes,
    )

    assert as_int(out["slots"][0]) == [7 * 4 + 1, NO_SLOT, NO_SLOT]
    assert as_int(out["refused"]) == [0, DENIED | BEYOND, BEYOND]


def test_a_state_page_past_the_arenas_bound_is_no_page_and_refuses_its_row(
    kernel: Any,
) -> None:
    page, columns = 4, 2
    # One layer field of pages aligned at 256 that span 512 bytes, in an arena
    # that holds 4096 bytes. Row 0's live page 7 spans [1792, 2304), inside;
    # row 1's live page 15 spans [3840, 4352), past the bound; row 2's live
    # page 3 is inside, its checkpoint after position 4 at page 64 past it.
    tables = [[[7], [NONE]], [[15], [NONE]], [[3], [64]]]
    flat = [entry for row in tables for column in row for entry in column]
    rows = u32(
        [
            0, 0, 1, 1, 0, NONE,
            1, 1, 1, 1, 0, NONE,
            2, 2, 2, 2, 0, NONE,
        ]
    ).reshape(3, 6)  # fmt: skip
    out = launch(
        kernel,
        rows=rows,
        tables=u32([NONE] * 3).reshape(1, 3, 1),
        tokens=4,
        width=2,
        page=page,
        lengths=torch.tensor([1, 1, 3, 0], dtype=torch.int32).cuda(),
        state_tables=u32(flat).reshape(3, columns, 1),
        state_aligns=u32([256]),
        state_bytes=i64([512]),
        bound=4096,
    )

    assert as_int(out["state_pages"].flatten()) == [7 * 256, NO_PAGE, 3 * 256]
    assert as_int(out["checkpoint_pages"].flatten()) == [
        NO_PAGE,
        NO_PAGE,
        NO_PAGE,
    ]
    # Every row writes no KV entry: their tables name no page, a denial of
    # each; rows 1 and 2 name a state page past the bound.
    assert as_int(out["refused"]) == [DENIED, DENIED | BEYOND, DENIED | BEYOND]


def ring_pages(
    rows: list[list[int]],
    live: list[list[int]],
    aligns: list[int],
    spares: list[list[list[int]]],
    rotation: list[int],
    tokens: int,
) -> list[list[int]]:
    """The step page of each layer field and token the operator's contract
    states for ``rows`` (``[slot, first, count, extent, ...]``), each with
    its live block ``live[row][field]``: token ``t`` of a row of ``count``
    keeps its state in its slot's ring page ``(rotation + 1 + t) % ring``,
    the last in page ``rotation`` it reads, where page 0 is the live block
    and page ``i`` the spare ``spares[field][slot][i - 1]``; a padding token
    and every token of a row of more tokens than its ring keep none.
    """  # noqa: D205
    ring = len(spares[0][0]) + 1
    pages = [[NO_PAGE] * tokens for _ in aligns]
    for row, (slot, first, count, extent, *_) in enumerate(rows):
        if count > ring:
            continue
        current = rotation[slot]
        for t in range(min(count, extent)):
            index = current if t + 1 == count else (current + 1 + t) % ring
            for f, align in enumerate(aligns):
                pages[f][first + t] = (
                    live[row][f] * align
                    if index == 0
                    else spares[f][slot][index - 1]
                )
    return pages


def test_each_token_keeps_its_state_in_its_slots_ring(kernel: Any) -> None:
    # One layer field of pages of 512 bytes; rings of four pages: the live
    # block and three spares a slot, mapped at [8192, 12800). Slot 0 stands
    # at ring page 2 and verifies four tokens; slot 1 at its live block
    # three, the fourth column padding; slot 2 at page 1 five, more than its
    # ring holds.
    spares = [[[8192 + (s * 3 + i) * 512 for i in range(3)] for s in range(3)]]
    rotation = [2, 0, 1]
    live = [[3], [4], [5]]
    rows = [
        [0, 0, 4, 4, 0, NONE],
        [1, 4, 3, 4, 0, NONE],
        [2, 8, 5, 5, 0, NONE],
    ]
    out = launch(
        kernel,
        rows=u32(sum(rows, [])).reshape(3, 6),
        tables=u32([5, 6, 7, 8, 9, 10]).reshape(1, 3, 2),
        tokens=13,
        width=5,
        page=4,
        state_tables=u32(sum(live, [])).reshape(3, 1, 1),
        state_aligns=u32([512]),
        steps=(8192, 12800),
        spares=i64(sum(sum(spares, []), [])).reshape(1, 3, 3),
        rotation=u32(rotation),
        step_tokens=13,
    )

    assert as_int(out["step_pages"].flatten()) == sum(
        ring_pages(rows, live, [512], spares, rotation, 13), []
    )
    # Slot 0's tokens: its spare 2, its live block, its spares 0 and 1, the
    # last the page it reads.
    assert as_int(out["step_pages"][0, :4]) == [9216, 1536, 8192, 8704]
    # Every row reads the ring page its rotation names.
    assert as_int(out["state_pages"].flatten()) == [8704, 2048, 11264]
    assert as_int(out["refused"]) == [0, 0, BEYOND]


def test_a_spare_page_outside_the_mapped_step_pages_is_no_page_and_refuses(
    kernel: Any,
) -> None:
    # Two verification rows of two tokens over two layer fields of pages of
    # 512 bytes, in rings of two pages whose spares are mapped at
    # [8192, 10240). Slot 0 stands at its live block: its token 0 keeps its
    # state in its spare. Slot 1 stands at its spare, which for field 0 is a
    # page 150 GiB past the mapping, as a wild offset into a reserved spare
    # segment would be: its token 0 keeps its state in the live block, and
    # its token 1 and the state it reads name no page of field 0.
    wild = 8192 + 150 * (1 << 30)
    rows = u32(
        [
            0, 0, 2, 2, 0, NONE,
            1, 2, 2, 2, 0, NONE,
        ]
    ).reshape(2, 6)  # fmt: skip
    out = launch(
        kernel,
        rows=rows,
        tables=u32([5, NONE, 6, NONE]).reshape(1, 2, 2),
        tokens=4,
        width=2,
        page=4,
        state_tables=u32([3, 3, NONE, NONE, 4, 4, NONE, NONE]).reshape(2, 2, 2),
        state_aligns=u32([512, 512]),
        steps=(8192, 10240),
        spares=i64([8192, wild, 9216, 9728]).reshape(2, 2, 1),
        rotation=u32([0, 1]),
        step_tokens=4,
    )

    assert as_int(out["step_pages"].flatten()) == [
        8192, 1536, 2048, NO_PAGE,
        9216, 1536, 2048, 9728,
    ]  # fmt: skip
    assert as_int(out["state_pages"].flatten()) == [1536, NO_PAGE, 1536, 9728]
    assert as_int(out["refused"]) == [0, BEYOND]


def test_wide_prefill_and_many_field_decode_match_contract(
    kernel: Any,
) -> None:
    # Exercise both the decode parallel path (extent <= 16, 60 recurrent fields,
    # 10 KV layers) and the wide prefill path (extent = 48 > 16) in one launch,
    # including non-zero slot `draft_rows` and `draft_draws = 3`.
    page, pages, width, layers, fields, columns = 16, 8, 4, 10, 60, 6
    rows = u32(
        [
            2, 0, 4, 4, 0, NONE,
            1, 4, 44, 48, 10, 16,
        ]
    ).reshape(2, 6)  # fmt: skip
    tokens = 52
    lengths = torch.tensor([0, 0, 31, 0], dtype=torch.int32).cuda()
    logical = torch.tensor([0, 0, 31, 0], dtype=torch.int32).cuda()
    sampling = torch.tensor([0, 0, 32, 0], dtype=torch.int32).cuda()
    future = u32([0] * 8 + [100, 101, NONE, 103] + [0] * 4).reshape(4, width)
    future_parents = (
        torch.tensor([-1] * 8 + [-1, 0, -1, 1] + [-1] * 4, dtype=torch.int32)
        .cuda()
        .reshape(4, width)
    )
    staged = u32([NONE] * 4 + [200 + i for i in range(44)] + [NONE] * 4)
    staged_positions = torch.tensor(
        [0] * 4 + [16 + i for i in range(44)] + [0] * 4, dtype=torch.int32
    ).cuda()
    tables = u32(
        [
            1 + layer * 100 + r * 20 + p
            for layer in range(layers)
            for r in range(2)
            for p in range(pages)
        ]
    ).reshape(layers, 2, pages)
    state_tables = u32(
        [
            10 + r * 1000 + col * 100 + f
            for r in range(2)
            for col in range(columns)
            for f in range(fields)
        ]
    ).reshape(2, columns, fields)
    state_aligns = u32([512] * fields)
    # Rings of 48 pages, the live block and 47 spares a slot; slot 2 stands
    # at ring page 5, slot 1 at its live block.
    ring = 48
    spares = [
        [
            [4096 + ((f * 3 + s) * (ring - 1) + i) * 512 for i in range(47)]
            for s in range(3)
        ]
        for f in range(fields)
    ]
    rotation = [0, 0, 5]
    out = launch(
        kernel,
        rows=rows,
        tables=tables,
        tokens=tokens,
        width=width,
        page=page,
        lengths=lengths,
        future=future,
        future_parents=future_parents,
        logical=logical,
        sampling=sampling,
        staged=staged,
        staged_positions=staged_positions,
        seeds=u32([11, 22, 33, 44]).reshape(2, 2),
        state_tables=state_tables,
        state_aligns=state_aligns,
        staged_following=u32([NONE, 999]),
        steps=(4096, 4096 + fields * 3 * (ring - 1) * 512),
        spares=i64(sum(sum(spares, []), [])).reshape(fields, 3, ring - 1),
        rotation=u32(rotation),
        step_tokens=tokens,
        draft_draws=3,
    )
    # Row 0 (slot 2) advances 31 -> 35, crossing page boundary 32 (column 2);
    # Row 1 advances 16 -> 60, crossing 32 and 48 (highest complete column 3).
    assert as_int(out["checkpoints"]) == [32, 48]
    assert as_int(out["refused"]) == [0, 0]
    assert as_int(out["ids"][:4]) == [100, 101, 0, 103]
    assert as_int(out["ids"][4:48]) == [200 + i for i in range(44)]
    assert as_int(out["ids"][48:]) == [0, 0, 0, 0]
    # Slot 2 has draft rows `2 * (4 - 1) + t - 1 = 6, 7, 8`; token 2 has NONE.
    assert as_int(out["draft_rows"][:4]) == [-1, 6, -1, 8]
    assert as_int(out["draft_rows"][4:]) == [-1] * 48
    assert out["draws"][2:, 48:].cpu().tolist() == [[0.0] * 4] * 3
    assert int(out["following"][47].item()) == 999
    assert as_int(out["slots"][9, :4]) == [
        tables[9, 0, 1].item() * page + 15,
        tables[9, 0, 2].item() * page + 0,
        tables[9, 0, 2].item() * page + 1,
        tables[9, 0, 2].item() * page + 2,
    ]
    assert as_int(out["slots"][9, 48:]) == [NO_SLOT] * 4
    live = [[10 + r * 1000 + f for f in range(fields)] for r in range(2)]
    assert out["step_pages"].cpu().tolist() == ring_pages(
        rows.cpu().tolist(), live, [512] * fields, spares, rotation, tokens
    )
