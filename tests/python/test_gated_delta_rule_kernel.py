"""The gated delta rule's kernels on a GPU.

The kernels are ``packages/kernels/builtin-kernels``' ``recurrent`` sources.
A packed step runs the chunked rule (``gdn_chunk.cu``) over every row, which
solves a row of several new tokens in chunks and advances a row of one by the
FP32 recurrence, so a row's outputs and state are the same numbers whatever
else its step holds; a step of few rows may cut its rows into segments, which
its transfer kernel and scan start from their own states, and a row no longer
than a segment computes as it does unsplit; a decode or a verification runs
the recurrence
(``gated_delta_rule.py``, ``gdn_cuda.cu``). A request's state is a page of the
device arena, named by its byte offset (``hlse::context::Field``): the
kernels read and write exactly the pages a step's columns name, wherever they
lie, and leave every other byte of the arena as it was.

These tests launch the Triton programs as the operator does, and the CUDA
kernels compiled by nvcc as their builds state them, and compare bit for bit
where the arithmetic is the same and against the rule in float64 where the
chunked rule's 16-bit products round it. The reference layout puts page ``i``
at ``i · page_bytes``, the layout of a pool of fixed-size blocks; the
scattered layout puts the same pages in a permuted order at 256-byte-aligned
offsets with gaps of noise between them.
"""

from __future__ import annotations

import ctypes
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest
from hlse_testing.devices import check_cuda as _checked
from hlse_testing.packages import load_module

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

#: The kernels' sources, as the package compiles them.
KERNELS = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "recurrent"
)
SOURCE = KERNELS / "gated_delta_rule.py"
CUDA_SOURCE = KERNELS / "gdn_cuda.cu"
CHUNK_SOURCE = KERNELS / "gdn_chunk.cu"
INCLUDE = (
    Path(__file__).resolve().parents[2]
    / "backends"
    / "builder"
    / "python"
    / "kernels"
    / "src"
    / "hlse_kernels"
    / "include"
)

#: Qwen3.6's head widths, over a quarter of its heads (one tensor-parallel
#: rank's share).
KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM = 2, 4, 128, 128

#: The tokens the chunked rule solves together, and the value columns one of
#: its CTAs owns; the norm's cluster joins a head's CTAs.
CHUNK, BLOCK_V = 64, 32

#: The chunked rule's dynamic shared memory for 16-bit activations, as
#: ``gdn_chunk_build.py`` states it: ``sizeof(OutputTiles)`` of the outputs'
#: kernel, ``sizeof(StateTiles)`` of the transfer kernel and
#: ``sizeof(FixupTiles)`` of the scan.
CHUNK_SHARED = 126976
TRANSFER_SHARED = 76288
SCAN_SHARED = 143360

#: The value columns one CTA of the scan owns, and its threads.
SCAN_COLUMNS, SCAN_THREADS = 16, 256

#: Each kernel of ``gdn_chunk.cu`` by its ``HLSE_PASS``.
CHUNK_PASSES = {
    "gdn_chunk_kernel": 0,
    "gdn_chunk_transfer_kernel": 1,
    "gdn_chunk_fixup_kernel": 2,
}

#: The alignment of every page in the arena (`hlse::context::PAGE_ALIGN`).
PAGE_ALIGN = 256

#: A page column's entry that names no page: `u64::MAX`, which an int64
#: column holds as −1.
NO_PAGE = -1


@dataclass(frozen=True)
class Row:
    """One request of a step.

    Its new tokens end at position ``end``; it continues from the fixture's
    state ``state`` (``None`` for a padding request, which names no page) and
    keeps a checkpoint at position ``checkpoint`` (zero for none).
    """

    count: int
    end: int
    state: int | None
    checkpoint: int = 0


@dataclass
class Step:
    """One step's results.

    Every token's output, the arena before and after the step, and the byte
    offsets of the pages its columns named, by role.
    """

    out: torch.Tensor
    arena: torch.Tensor
    before: torch.Tensor
    live: list[int]
    kept: list[int]
    tokens: list[int]

    def page(self, offset: int, dtype: torch.dtype) -> torch.Tensor:
        """The bytes of the state the page at ``offset`` holds after the step.

        Compared as bytes: a page the step leaves unwritten holds noise, whose
        floating-point reading may be a NaN, which equals nothing.
        """
        size = VALUE_HEADS * KEY_DIM * VALUE_DIM * dtype.itemsize
        return self.arena[offset : offset + size]

    def untouched(self, dtype: torch.dtype) -> bool:
        """Whether every byte outside the pages the step named is as it was."""
        size = VALUE_HEADS * KEY_DIM * VALUE_DIM * dtype.itemsize
        outside = torch.ones_like(self.arena, dtype=torch.bool)
        for offset in self.live + self.kept + self.tokens:
            if offset >= 0:
                outside[offset : offset + size] = False
        return torch.equal(self.arena[outside], self.before[outside])


def place(
    pages: int, page_bytes: int, scattered: bool, seed: int
) -> tuple[list[int], int]:
    """Places ``pages`` pages of ``page_bytes`` each in an arena.

    Returns:
        The byte offset of each page and the arena's bytes: page ``i`` at
        ``i · stride`` in the reference layout, and in the scattered one in a
        permuted order, each after a gap of one to eight alignment units.
    """
    stride = -(-page_bytes // PAGE_ALIGN) * PAGE_ALIGN
    if not scattered:
        return [index * stride for index in range(pages)], pages * stride

    chooser = random.Random(seed)
    order = list(range(pages))
    chooser.shuffle(order)
    offsets = [0] * pages
    at = 0
    for index in order:
        at += chooser.randrange(1, 9) * PAGE_ALIGN
        offsets[index] = at
        at += stride
    return offsets, at + PAGE_ALIGN


@pytest.fixture(scope="module")
def kernels() -> ModuleType:
    """The kernels' module, loaded from its file."""
    return load_module("gated_delta_rule", SOURCE)


@pytest.fixture(scope="module")
def inputs() -> dict[str, torch.Tensor]:
    """Per-token inputs of every position a row draws from, and its states.

    A row's tokens are taken by position from these tables, so a row holds
    the same inputs in every step it appears in.
    """
    generator = torch.Generator(device="cuda").manual_seed(0)
    positions = 512
    width = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM

    def normal(*shape: int, scale: float = 1.0) -> torch.Tensor:
        values = torch.randn(*shape, device="cuda", generator=generator)
        return (values * scale).to(torch.bfloat16)

    states = torch.randn(
        4, VALUE_HEADS, KEY_DIM, VALUE_DIM, device="cuda", generator=generator
    )
    return {
        "qkv": normal(positions, width),
        "a": normal(positions, VALUE_HEADS),
        "b": normal(positions, VALUE_HEADS),
        "a_log": normal(VALUE_HEADS, scale=0.5),
        "dt_bias": normal(VALUE_HEADS, scale=0.5),
        "z": normal(positions, VALUE_HEADS * VALUE_DIM),
        "norm": normal(VALUE_DIM, scale=0.5) + 1.0,
        "states": states * 0.05,
    }


def _layout(
    inputs: dict[str, torch.Tensor],
    rows: list[Row],
    tokens: int,
    scattered: bool,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, list[int], list[int], list[int]]:
    """The arena of a step over ``rows`` of ``tokens`` tokens.

    The arena holds one page a row, one a row's checkpoint, one a token and
    one the step never names, each holding the same bytes in either layout: a
    row's page its state, every other its own noise. The scattered layout's
    gaps hold noise too.

    Returns:
        The arena's bytes, and the byte offsets of each row's page, each
        row's checkpoint page and the page after each token (``NO_PAGE`` for
        none).
    """
    page_bytes = VALUE_HEADS * KEY_DIM * VALUE_DIM * dtype.itemsize
    pages = 2 * len(rows) + tokens + 1
    seed = len(rows) * 131 + tokens
    offsets, size = place(pages, page_bytes, scattered, seed)

    generator = torch.Generator(device="cuda").manual_seed(7)
    arena = torch.randint(
        0, 256, (size,), dtype=torch.uint8, device="cuda", generator=generator
    )
    noise = torch.randint(
        0, 256, (pages, page_bytes), dtype=torch.uint8, device="cuda",
        generator=generator,
    )  # fmt: skip
    for index, offset in enumerate(offsets):
        arena[offset : offset + page_bytes] = noise[index]
    for index, row in enumerate(rows):
        if row.state is not None:
            state = inputs["states"][row.state].to(dtype).contiguous()
            at = offsets[index]
            arena[at : at + page_bytes] = state.view(torch.uint8).flatten()

    live = [
        offsets[index] if row.state is not None else NO_PAGE
        for index, row in enumerate(rows)
    ]
    kept = [
        offsets[len(rows) + index]
        if row.checkpoint and row.state is not None
        else NO_PAGE
        for index, row in enumerate(rows)
    ]
    after = offsets[2 * len(rows) : 2 * len(rows) + tokens]
    return arena, live, kept, after


def _columns(rows: list[Row], span: int) -> dict[str, torch.Tensor]:
    """The span and checkpoint columns of a step over ``rows`` (u32)."""

    def column(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + (span or row.count))
    return {
        "offsets": column(offsets),
        "queries": column([row.count for row in rows]),
        "lengths": column([row.end for row in rows]),
        "checkpoints": column([row.checkpoint for row in rows]),
    }


def _pages(values: list[int]) -> torch.Tensor:
    """A page column: u64 byte offsets, held as int64."""
    return torch.tensor(values, dtype=torch.int64, device="cuda")


def _activations(
    inputs: dict[str, torch.Tensor], rows: list[Row], span: int
) -> dict[str, torch.Tensor]:
    """The activations of a step over ``rows``.

    A row's tokens are the first of its span; the rest of a span holds no
    row's tokens, whose inputs are any position's.
    """
    picked = []
    for row in rows:
        picked.append(torch.arange(row.end - row.count, row.end))
        picked.append(torch.zeros((span or row.count) - row.count))
    picked = torch.cat(picked).long().cuda()

    # Queries, keys and values share one row stride with their heads packed in
    # a row, as the operator requires; the gates share another.
    qkv = inputs["qkv"][picked].contiguous()
    keys = KEY_HEADS * KEY_DIM
    return {
        "qkv": qkv,
        "query": qkv[:, :keys],
        "key": qkv[:, keys : 2 * keys],
        "value": qkv[:, 2 * keys :],
        "a": inputs["a"][picked].contiguous(),
        "b": inputs["b"][picked].contiguous(),
        "z": inputs["z"][picked].contiguous(),
    }


def _step(
    kernels: ModuleType,
    chunked,
    inputs: dict[str, torch.Tensor],
    rows: list[Row],
    span: int = 0,
    scattered: bool = True,
    dtype: torch.dtype = torch.float32,
    value_rows: bool = False,
    norm: bool = False,
    length: int | None = None,
) -> Step:
    """One step over ``rows``, launched as the operator launches it.

    A packed step (``span`` zero) runs the chunked rule, with the gated norm
    fused when ``norm`` and its rows cut into segments of ``length`` tokens
    when one is given; a step of one stride runs the Triton recurrence, which
    lays every row's span of ``span`` tokens out whole and, above one token,
    keeps the state after each token (a verification).
    """
    columns = _columns(rows, span)
    tokens = int(columns["offsets"][-1])
    per_token = span > 1
    arena, live, kept, after = _layout(inputs, rows, tokens, scattered, dtype)
    before = arena.clone()
    act = _activations(inputs, rows, span)
    out = torch.empty(
        tokens, VALUE_HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda"
    )

    if span == 0:
        _chunk(
            chunked, act, inputs, columns, (live, kept), arena, out,
            (norm, value_rows, dtype), length,
        )  # fmt: skip
        return Step(out, arena, before, live, kept, [])

    live_t, kept_t = _pages(live), _pages(kept)
    token_t = _pages(after if per_token else [NO_PAGE] * tokens)
    # The programs address the whole arena in the state's element type.
    state = arena.view(dtype)
    row_stride, gate_stride = act["qkv"].stride(0), act["a"].stride(0)
    block = 64
    grid = (VALUE_DIM // block, VALUE_HEADS, len(rows))
    kernels._gated_delta_rule_kernel[grid](
        act["query"], act["key"], act["value"], act["a"], act["b"],
        inputs["a_log"], inputs["dt_bias"], columns["offsets"],
        columns["queries"], columns["lengths"], live_t, columns["checkpoints"],
        kept_t, token_t, state, out, row_stride, gate_stride, KEY_DIM**-0.5,
        int(per_token), tokens, KEY_HEADS=KEY_HEADS, VALUE_HEADS=VALUE_HEADS,
        KEY_DIM=KEY_DIM, VALUE_DIM=VALUE_DIM, BLOCK=block,
        VALUE_ROWS=value_rows, num_warps=4,
    )  # fmt: skip
    torch.cuda.synchronize()
    return Step(out, arena, before, live, kept, after if per_token else [])


#: A prompt row resuming mid-chunk (positions 70 .. 220 from state 0) that
#: keeps a checkpoint at the chunk end 192, a decode from state 1, a padding
#: request, and a verification of three tokens from state 2 that keeps a
#: checkpoint after its second token.
PROMPT = Row(count=150, end=220, state=0, checkpoint=192)
DECODE = Row(count=1, end=301, state=1)
PADDING = Row(count=1, end=40, state=None)
VERIFY = Row(count=3, end=303, state=2, checkpoint=302)


def _same_pages(left: Step, right: Step, dtype: torch.dtype) -> None:
    """Asserts that every page both steps name holds the same bytes."""
    for role in ("live", "kept", "tokens"):
        pairs = zip(getattr(left, role), getattr(right, role), strict=True)
        for ours, theirs in pairs:
            assert (ours < 0) == (theirs < 0), role
            if ours >= 0:
                assert torch.equal(
                    left.page(ours, dtype), right.page(theirs, dtype)
                ), role


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"]
)
@pytest.mark.parametrize(
    ("rows", "span", "value_rows"),
    [
        ([PROMPT, DECODE, PADDING], 0, False),
        ([PROMPT, DECODE, PADDING], 0, True),
        ([VERIFY, PADDING], 3, False),
    ],
    ids=["packed", "packed-value-rows", "verification"],
)
def test_scattered_pages_compute_what_the_block_layout_does(
    kernels, chunked, inputs, rows, span, value_rows, dtype
):
    step = (kernels, chunked, inputs, rows, span)
    dense = _step(*step, False, dtype, value_rows)
    scattered = _step(*step, True, dtype, value_rows)

    assert torch.equal(dense.out, scattered.out)
    _same_pages(dense, scattered, dtype)
    assert scattered.untouched(dtype)
    # A padding request's outputs are finite zeros.
    first = sum(span or row.count for row in rows[:-1])
    padded = scattered.out[first:]
    assert torch.equal(padded, torch.zeros_like(padded))


def test_a_prompt_computes_the_same_values_beside_a_decode(
    kernels, chunked, inputs
):
    alone = _step(kernels, chunked, inputs, [PROMPT])
    mixed = _step(kernels, chunked, inputs, [PROMPT, DECODE])

    assert torch.equal(alone.out, mixed.out[: PROMPT.count])
    for role in ("live", "kept"):
        ours, theirs = getattr(alone, role)[0], getattr(mixed, role)[0]
        assert torch.equal(
            alone.page(ours, torch.float32), mixed.page(theirs, torch.float32)
        )


def test_a_one_token_row_computes_the_same_values_beside_a_prompt(
    kernels, chunked, inputs
):
    alone = _step(kernels, chunked, inputs, [DECODE])
    mixed = _step(kernels, chunked, inputs, [PROMPT, DECODE])

    assert torch.equal(alone.out, mixed.out[PROMPT.count :])
    assert torch.equal(
        alone.page(alone.live[0], torch.float32),
        mixed.page(mixed.live[1], torch.float32),
    )


#: A position inside the chunk 128 .. 192 of the prompt's positions 70 .. 220.
SPLIT = 150


def test_a_checkpoint_inside_a_chunk_holds_what_a_step_ending_there_leaves(
    kernels, chunked, inputs
):
    """A checkpoint at any position, and the step's numbers around it.

    A row cuts its chunks at its checkpoint, so the prompt that keeps a
    checkpoint at ``SPLIT`` computes what a step ending at ``SPLIT`` and the
    step resuming from its page compute, bit for bit: the same chunks over the
    same FP32 state.
    """
    whole = Row(count=PROMPT.count, end=PROMPT.end, state=0, checkpoint=SPLIT)
    head = Row(count=SPLIT - (PROMPT.end - PROMPT.count), end=SPLIT, state=0)
    one = _step(kernels, chunked, inputs, [whole])
    first = _step(kernels, chunked, inputs, [head])

    resumed = dict(inputs)
    resumed["states"] = inputs["states"].clone()
    left = first.page(first.live[0], torch.float32).view(torch.float32)
    resumed["states"][3] = left.view(VALUE_HEADS, KEY_DIM, VALUE_DIM)
    tail = Row(count=PROMPT.end - SPLIT, end=PROMPT.end, state=3)
    second = _step(kernels, chunked, resumed, [tail])

    assert torch.equal(
        one.page(one.kept[0], torch.float32),
        first.page(first.live[0], torch.float32),
    )
    assert torch.equal(one.out[: head.count], first.out)
    assert torch.equal(one.out[head.count :], second.out)
    assert torch.equal(
        one.page(one.live[0], torch.float32),
        second.page(second.live[0], torch.float32),
    )


#: The BF16 roundings one chunk's state and outputs pass through on the
#: chunked rule's path (``gdn_chunk.cu``): q̂ and k̂, M, the inverse's 8 × 8
#: blocks and the two intermediates of each of its three merges, T diag(β),
#: the staged state, γ ⊙ K̂S and V − γ ⊙ K̂S, the two roundings of U, the
#: scores and the output.
CHUNK_ROUNDINGS = 18

#: BF16's unit roundoff.
BF16_UNIT = 2.0**-8


def test_the_chunked_rule_computes_the_rule_within_its_bf16_roundings(
    kernels, chunked, inputs
):
    """The prompt's outputs and state against the rule in float64.

    The rule's step is non-expansive in the state, so the roundings of the
    prompt's chunks add: by the probabilistic bound (``LAMBDA``) the state
    stays within ``λ·√(n)·u`` of the float64 rule relative to the largest
    ``‖S‖_F + ‖v‖₂`` a head reaches, and each head's outputs within the same
    of their own norm, for ``n`` the BF16 roundings of all the prompt's
    chunks and ``u`` BF16's unit roundoff.
    """
    step = _step(kernels, chunked, inputs, [PROMPT])
    first = PROMPT.end - PROMPT.count
    state, _, magnitude, outputs = _reference(
        inputs, inputs["states"][0], first, PROMPT.end
    )

    chunks = -(-PROMPT.end // CHUNK) - first // CHUNK
    bound = LAMBDA * (chunks * CHUNK_ROUNDINGS) ** 0.5 * BF16_UNIT
    shape = (VALUE_HEADS, KEY_DIM, VALUE_DIM)
    held = step.page(step.live[0], torch.float32).view(torch.float32)
    error = (held.view(shape).double() - state).flatten(1).norm(dim=1)
    assert (error / magnitude <= bound).all()

    computed = step.out.double().transpose(0, 1).flatten(1)
    expected = outputs.transpose(0, 1).flatten(1)
    error = (computed - expected).norm(dim=1) / expected.norm(dim=1)
    assert (error <= bound).all()


def test_the_fused_norm_computes_the_gated_norm_of_the_outputs(
    kernels, chunked, inputs
):
    """The chunked rule's fused norm, against the norm of its outputs.

    The norm of ``gated_rms_norm.py`` over each head's columns, in FP32 on
    the rounded outputs: the fused kernel sums a token's squares over its
    cluster's CTAs in another order, which can move the BF16 result by one
    unit in the last place. The state is the same either way.
    """
    rows = [PROMPT, DECODE, PADDING]
    plain = _step(kernels, chunked, inputs, rows)
    fused = _step(kernels, chunked, inputs, rows, norm=True)

    o = plain.out.float()
    z = _activations(inputs, rows, 0)["z"].float().view(o.shape)
    variance = (o * o).mean(-1, keepdim=True)
    normalized = o * torch.rsqrt(variance + 1e-6) * inputs["norm"].float()
    expected = (normalized * torch.nn.functional.silu(z)).to(torch.bfloat16)

    bf16_ulp = 2**-7
    torch.testing.assert_close(
        fused.out.float(),
        expected.float(),
        rtol=bf16_ulp,
        atol=bf16_ulp * expected.float().abs().max().item(),
    )
    _same_pages(plain, fused, torch.float32)
    padded = fused.out[PROMPT.count + DECODE.count :]
    assert torch.equal(padded, torch.zeros_like(padded))


def test_a_decode_computes_the_same_values_in_a_wider_stride(
    kernels, chunked, inputs
):
    alone = _step(kernels, chunked, inputs, [DECODE], span=1)
    strided = _step(kernels, chunked, inputs, [DECODE], span=2)

    assert torch.equal(alone.out[0], strided.out[0])
    assert torch.equal(
        alone.page(alone.live[0], torch.float32),
        strided.page(strided.live[0], torch.float32),
    )
    # The span's token past the row's queries is no row's: a finite zero.
    assert torch.equal(strided.out[1], torch.zeros_like(strided.out[1]))


#: A prompt resuming mid-chunk at position 70 that keeps a checkpoint at 300.
#: Cut into segments of ``SEGMENT`` tokens counted from its first, it is four
#: segments (70, 198, 326 and 454 .. 470), the checkpoint inside the second,
#: none of them starting at a chunk boundary.
LONG = Row(count=400, end=470, state=0, checkpoint=300)
SEGMENT = 128


def test_a_split_request_computes_the_rule_within_its_bf16_roundings(
    kernels, chunked, inputs
):
    """A request cut into segments, against the rule in float64.

    A segment's transfer and local state are its chunks' products from the
    identity and from zero, rounded as the state is; the scan composes them
    in FP32. Each segment's state therefore carries the roundings of the
    chunks before it twice over, once through the transfers and once through
    the local states, and the bound of the unsplit rule holds over twice the
    request's chunks: each segment's at most two partial chunks besides its
    whole ones, and the checkpoint's cut.
    """
    step = _step(kernels, chunked, inputs, [LONG], length=SEGMENT)
    first = LONG.end - LONG.count
    initial = inputs["states"][0]
    state, _, magnitude, outputs = _reference(inputs, initial, first, LONG.end)
    kept, _, _, _ = _reference(inputs, initial, first, LONG.checkpoint)

    segments = -(-LONG.count // SEGMENT)
    chunks = LONG.count // CHUNK + 2 * segments + 1
    bound = LAMBDA * (2 * chunks * CHUNK_ROUNDINGS) ** 0.5 * BF16_UNIT
    shape = (VALUE_HEADS, KEY_DIM, VALUE_DIM)
    for page, expected in ((step.live[0], state), (step.kept[0], kept)):
        held = step.page(page, torch.float32).view(torch.float32)
        error = (held.view(shape).double() - expected).flatten(1).norm(dim=1)
        assert (error / magnitude <= bound).all()

    computed = step.out.double().transpose(0, 1).flatten(1)
    expected = outputs.transpose(0, 1).flatten(1)
    error = (computed - expected).norm(dim=1) / expected.norm(dim=1)
    assert (error <= bound).all()
    assert step.untouched(torch.float32)


@pytest.mark.parametrize(
    ("dtype", "value_rows", "norm"),
    [
        (torch.float32, False, False),
        (torch.bfloat16, True, False),
        (torch.float32, False, True),
    ],
    ids=["f32", "bf16-value-rows", "f32-norm"],
)
def test_rows_within_one_segment_compute_the_same_values_in_a_split_step(
    kernels, chunked, inputs, dtype, value_rows, norm
):
    """The rows a split leaves whole, bit for bit as the unsplit step.

    Segments of 192 tokens cut ``LONG`` into three; the prompt beside it, of
    150 tokens, and the decode are one segment each, which starts from and
    writes the row's own page as the unsplit step does. A padding row's
    outputs stay finite zeros, and no byte outside the named pages changes.
    """
    rows = [LONG, PROMPT, DECODE, PADDING]
    step = (kernels, chunked, inputs, rows)
    variant = {"dtype": dtype, "value_rows": value_rows, "norm": norm}
    whole = _step(*step, **variant)
    split = _step(*step, **variant, length=3 * CHUNK)

    kept = slice(LONG.count, LONG.count + PROMPT.count + DECODE.count)
    assert torch.equal(whole.out[kept], split.out[kept])
    for role in ("live", "kept"):
        # The pages of the prompt and the decode, the second and third rows.
        pairs = zip(getattr(whole, role)[1:3], getattr(split, role)[1:3])
        for ours, theirs in pairs:
            assert (ours < 0) == (theirs < 0), role
            if ours >= 0:
                assert torch.equal(
                    whole.page(ours, dtype), split.page(theirs, dtype)
                ), role
    padded = split.out[kept.stop :]
    assert torch.equal(padded, torch.zeros_like(padded))
    assert split.untouched(dtype)


# ---- The CUDA recurrence (`gdn_cuda.cu`) ----

#: The element-type codes of the CUDA build (`gdn_cuda_build.py`).
CUDA_TYPES = {torch.float32: 0, torch.bfloat16: 1}

#: The value columns one CTA of `gdn_recurrent_kernel` owns.
TILE_V = 32


@pytest.fixture(scope="module")
def recurrence(tmp_path_factory):
    """The CUDA recurrence's modules by state layout and state element type.

    Each module holds ``gdn_recurrent_kernel`` and
    ``gdn_recurrent_norm_kernel``, compiled by nvcc from the package's source
    with the definitions its build states, once on first use.
    """
    from cuda.bindings import driver
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, "the CUDA toolkit compiles the program"
    major, minor = torch.cuda.get_device_capability()
    directory = tmp_path_factory.mktemp("gdn_cuda")
    modules: dict[tuple[bool, torch.dtype], object] = {}

    def module(value_rows: bool, dtype: torch.dtype) -> object:
        if (value_rows, dtype) in modules:
            return modules[value_rows, dtype]

        cubin = directory / f"gdn_{int(value_rows)}_{CUDA_TYPES[dtype]}.cubin"
        definitions = {
            "HLSE_DTYPE": 1,
            "HLSE_STATE_DTYPE": CUDA_TYPES[dtype],
            "HLSE_KEY_HEADS": KEY_HEADS,
            "HLSE_VALUE_HEADS": VALUE_HEADS,
            "HLSE_KEY_DIM": KEY_DIM,
            "HLSE_VALUE_DIM": VALUE_DIM,
            "HLSE_TILE_V": TILE_V,
            "HLSE_VALUE_ROWS": int(value_rows),
        }
        nvcc = Path(CUDA_HOME) / "bin" / "nvcc"
        subprocess.run(
            [
                str(nvcc),
                "-cubin",
                f"-arch=sm_{major}{minor}a",
                "-std=c++20",
                f"-I{INCLUDE}",
                *[f"-D{name}={value}" for name, value in definitions.items()],
                str(CUDA_SOURCE),
                "-o",
                str(cubin),
            ],
            check=True,
        )
        # The module loads into torch's primary context, made current by its
        # first allocation on the device.
        torch.zeros(1, device="cuda")
        loaded = _checked(driver.cuModuleLoadData(cubin.read_bytes()))
        modules[value_rows, dtype] = loaded
        return loaded

    yield module
    for loaded in modules.values():
        _checked(driver.cuModuleUnload(loaded))


def _cuda_step(
    recurrence,
    inputs: dict[str, torch.Tensor],
    rows: list[Row],
    span: int,
    scattered: bool,
    kernel: str,
    value_rows: bool,
    dtype: torch.dtype,
) -> Step:
    """One step of the CUDA recurrence ``kernel`` over ``rows``.

    The rows are laid out at a stride of ``span`` tokens and keep the state
    after each token when ``span`` is above one. The fused kernel also applies
    the gated RMS norm to its outputs. A state of value rows reads the
    fixture's key-row bytes as its own: any state serves.
    """
    from cuda.bindings import driver

    columns = _columns(rows, span)
    tokens = int(columns["offsets"][-1])
    per_token = span > 1
    arena, live, kept, after = _layout(inputs, rows, tokens, scattered, dtype)
    before = arena.clone()

    act = _activations(inputs, rows, span)
    out = torch.empty(
        tokens, VALUE_HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda"
    )
    token_pages = after if per_token else [NO_PAGE] * tokens
    pointers = [
        act["query"], act["key"], act["value"], act["a"], act["b"],
        inputs["a_log"], inputs["dt_bias"], columns["offsets"],
        columns["queries"], columns["lengths"], _pages(live),
        columns["checkpoints"], _pages(kept), _pages(token_pages), arena, out,
    ]  # fmt: skip
    # Kept alive until the launch completes: the driver reads their addresses.
    arguments = [(tensor.data_ptr(), ctypes.c_void_p) for tensor in pointers]
    arguments += [
        (act["qkv"].stride(0), ctypes.c_int32),
        (act["a"].stride(0), ctypes.c_int32),
        (KEY_DIM**-0.5, ctypes.c_float),
        (int(per_token), ctypes.c_int32),
        (tokens, ctypes.c_int32),
    ]
    fused = kernel == "gdn_recurrent_norm_kernel"
    if fused:
        arguments += [
            (act["z"].data_ptr(), ctypes.c_void_p),
            (inputs["norm"].data_ptr(), ctypes.c_void_p),
            (act["z"].stride(0), ctypes.c_int32),
            (1e-6, ctypes.c_float),
            (0, ctypes.c_int32),
        ]

    module = recurrence(value_rows, dtype)
    function = _checked(driver.cuModuleGetFunction(module, kernel.encode()))
    columns_x = 1 if fused else VALUE_DIM // TILE_V
    threads = 256 if fused else 128
    values, types = zip(*arguments, strict=True)
    stream = torch.cuda.current_stream().cuda_stream
    _checked(
        driver.cuLaunchKernel(
            function, columns_x, VALUE_HEADS, len(rows), threads, 1, 1, 0,
            stream, (values, types), 0,
        )
    )  # fmt: skip
    torch.cuda.synchronize()
    return Step(out, arena, before, live, kept, after if per_token else [])


@pytest.mark.parametrize(
    ("kernel", "value_rows", "dtype"),
    [
        ("gdn_recurrent_kernel", False, torch.float32),
        ("gdn_recurrent_kernel", False, torch.bfloat16),
        ("gdn_recurrent_kernel", True, torch.float32),
        ("gdn_recurrent_norm_kernel", False, torch.float32),
    ],
    ids=["key-rows-f32", "key-rows-bf16", "value-rows-f32", "fused-norm-f32"],
)
@pytest.mark.parametrize("span", [1, 3], ids=["decode", "verification"])
def test_the_cuda_recurrence_over_scattered_pages_matches_the_block_layout(
    recurrence, inputs, kernel, value_rows, dtype, span
):
    rows = [DECODE, PADDING] if span == 1 else [VERIFY, PADDING]
    step = (recurrence, inputs, rows, span)
    dense = _cuda_step(*step, False, kernel, value_rows, dtype)
    scattered = _cuda_step(*step, True, kernel, value_rows, dtype)

    assert torch.equal(dense.out, scattered.out)
    _same_pages(dense, scattered, dtype)
    assert scattered.untouched(dtype)
    # A padding request's outputs are finite zeros.
    padded = scattered.out[span:]
    assert torch.equal(padded, torch.zeros_like(padded))


# ---- The fused convolution and recurrence (`gdn_conv_recurrent_norm*`) ----

#: The causal convolution's source, whose program the fused kernels replace.
CONV_SOURCE = KERNELS / "causal_conv1d_cuda.cu"

#: The channels the convolution mixes: the queries', keys' and values'.
CHANNELS = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM

#: The value heads that share one key head, whose CTAs form one cluster.
GROUP = VALUE_HEADS // KEY_HEADS

#: A request that starts at position zero, from no window and no state.
FRESH = Row(count=1, end=1, state=3)


def _nvcc(source: Path, cubin: Path, definitions: dict[str, int]) -> None:
    """Compiles ``source`` into ``cubin`` for this device, as a build does."""
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, "the CUDA toolkit compiles the program"
    major, minor = torch.cuda.get_device_capability()
    subprocess.run(
        [
            str(Path(CUDA_HOME) / "bin" / "nvcc"),
            "-cubin",
            f"-arch=sm_{major}{minor}a",
            "-std=c++20",
            f"-I{INCLUDE}",
            *[f"-D{name}={value}" for name, value in definitions.items()],
            str(source),
            "-o",
            str(cubin),
        ],
        check=True,
    )


@pytest.fixture(scope="module")
def fusion(tmp_path_factory):
    """The modules of the fused kernels and of the two programs they replace.

    ``fusion(name, cluster_v, dtype)`` is the module of ``gdn_cuda.cu`` for
    the state element type ``dtype`` and ``cluster_v`` CTAs a value head;
    ``fusion("conv", 1, None)`` the convolution's, for BF16 inputs of four
    taps and a SiLU.
    """
    from cuda.bindings import driver

    directory = tmp_path_factory.mktemp("gdn_fusion")
    modules: dict[tuple, object] = {}

    def module(name: str, cluster_v: int, dtype: torch.dtype | None) -> object:
        key = (name, cluster_v, dtype)
        if key in modules:
            return modules[key]

        cubin = directory / f"{name}_{cluster_v}_{len(modules)}.cubin"
        if name == "conv":
            definitions = {
                "HLSE_DTYPE": 1,
                "HLSE_WIDTH": 4,
                "HLSE_DILATION": 1,
                "HLSE_ACTIVATION": 1,
            }
            _nvcc(CONV_SOURCE, cubin, definitions)
        else:
            definitions = {
                "HLSE_DTYPE": 1,
                "HLSE_STATE_DTYPE": CUDA_TYPES[dtype],
                "HLSE_KEY_HEADS": KEY_HEADS,
                "HLSE_VALUE_HEADS": VALUE_HEADS,
                "HLSE_KEY_DIM": KEY_DIM,
                "HLSE_VALUE_DIM": VALUE_DIM,
                "HLSE_TILE_V": TILE_V,
                "HLSE_VALUE_ROWS": 0,
                "HLSE_CLUSTER_V": cluster_v,
            }
            _nvcc(CUDA_SOURCE, cubin, definitions)
        torch.zeros(1, device="cuda")
        loaded = _checked(driver.cuModuleLoadData(cubin.read_bytes()))
        modules[key] = loaded
        return loaded

    yield module
    for loaded in modules.values():
        _checked(driver.cuModuleUnload(loaded))


def _launch(
    module,
    name: str,
    grid: tuple,
    threads: int,
    arguments: list,
    cluster=1,
    shared: int = 0,
) -> None:
    """Launches ``name`` of ``module`` over ``grid`` in clusters of
    ``cluster`` CTAs along x, and waits for it.
    """  # noqa: D205
    from cuda.bindings import driver

    function = _checked(driver.cuModuleGetFunction(module, name.encode()))
    if shared > 48 * 1024:
        _checked(
            driver.cuFuncSetAttribute(
                function,
                driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                shared,
            )
        )
    values = tuple(
        value.data_ptr() if isinstance(value, torch.Tensor) else value
        for value, _ in arguments
    )
    types = tuple(kind for _, kind in arguments)
    config = driver.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = grid
    config.blockDimX, config.blockDimY, config.blockDimZ = threads, 1, 1
    config.sharedMemBytes = shared
    config.hStream = torch.cuda.current_stream().cuda_stream
    if cluster > 1:
        attribute = driver.CUlaunchAttribute()
        attribute.id = (
            driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        )
        attribute.value.clusterDim.x = cluster
        attribute.value.clusterDim.y = 1
        attribute.value.clusterDim.z = 1
        config.attrs = [attribute]
        config.numAttrs = 1
    _checked(driver.cuLaunchKernelEx(config, function, (values, types), 0))
    torch.cuda.synchronize()


@pytest.fixture(scope="module")
def chunked(tmp_path_factory):
    """The chunked rule's modules by kernel, norm, state layout and type.

    ``chunked(kernel, norm, value_rows, dtype, split)`` is the module of
    ``gdn_chunk.cu`` holding ``kernel`` for BF16 activations and a state of
    element type ``dtype``, the outputs' kernel of a split step when
    ``split``, compiled by nvcc with the definitions its build states, once
    on first use.
    """
    from cuda.bindings import driver

    directory = tmp_path_factory.mktemp("gdn_chunk")
    modules: dict[tuple, object] = {}

    def module(
        kernel: str,
        norm: bool,
        value_rows: bool,
        dtype: torch.dtype,
        split: bool = False,
    ) -> object:
        key = (kernel, norm, value_rows, dtype, split)
        if key in modules:
            return modules[key]

        cubin = directory / f"chunk_{len(modules)}.cubin"
        definitions = {
            "HLSE_PASS": CHUNK_PASSES[kernel],
            "HLSE_DTYPE": 1,
            "HLSE_STATE_DTYPE": CUDA_TYPES[dtype],
            "HLSE_KEY_HEADS": KEY_HEADS,
            "HLSE_VALUE_HEADS": VALUE_HEADS,
            "HLSE_VALUE_DIM": VALUE_DIM,
            "HLSE_VALUE_ROWS": int(value_rows),
            "HLSE_NORM": int(norm),
            "HLSE_SPLIT": int(split),
        }
        _nvcc(CHUNK_SOURCE, cubin, definitions)
        torch.zeros(1, device="cuda")
        loaded = _checked(driver.cuModuleLoadData(cubin.read_bytes()))
        modules[key] = loaded
        return loaded

    yield module
    for loaded in modules.values():
        _checked(driver.cuModuleUnload(loaded))


def _chunk(
    chunked,
    act: dict[str, torch.Tensor],
    inputs: dict[str, torch.Tensor],
    columns: dict[str, torch.Tensor],
    pages: tuple[list[int], list[int]],
    arena: torch.Tensor,
    out: torch.Tensor,
    variant: tuple[bool, bool, torch.dtype],
    length: int | None = None,
) -> None:
    """Launches the chunked rule over a packed step, as the operator does.

    ``pages`` are each row's page and checkpoint page; ``variant`` is the
    norm, state layout and state type: with the norm the kernel applies the
    gated norm (SiLU gate, Qwen3.6's) to its outputs, a head's CTAs one
    cluster. With ``length`` the step's rows are cut into segments of
    ``length`` tokens: the transfer kernel and the scan compute each
    segment's initial state, in a workspace of one slot a row and one more
    for every further ``length`` tokens, and the outputs' kernel advances
    every segment at once.
    """
    pointer, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    norm, value_rows, dtype = variant
    live, kept = pages
    rows, tokens = len(live), out.shape[0]
    live_t, kept_t = _pages(live), _pages(kept)

    split = []
    slots = rows
    if length is not None:
        slots = rows + (tokens - 1) // length
        transfers = torch.empty(
            slots, VALUE_HEADS, KEY_DIM, KEY_DIM, device="cuda"
        )
        states = torch.empty(
            slots, VALUE_HEADS, KEY_DIM, VALUE_DIM, device="cuda"
        )
        name = "gdn_chunk_transfer_kernel"
        _launch(
            chunked(name, False, False, torch.float32),
            name,
            ((KEY_DIM + VALUE_DIM) // BLOCK_V, VALUE_HEADS, slots),
            128,
            [
                (act["key"], pointer),
                (act["value"], pointer),
                (act["a"], pointer),
                (act["b"], pointer),
                (inputs["a_log"], pointer),
                (inputs["dt_bias"], pointer),
                (columns["offsets"], pointer),
                (columns["queries"], pointer),
                (columns["lengths"], pointer),
                (live_t, pointer),
                (transfers, pointer),
                (states, pointer),
                (act["qkv"].stride(0), i32),
                (act["a"].stride(0), i32),
                (rows, i32),
                (length, i32),
            ],
            shared=TRANSFER_SHARED,
        )
        name = "gdn_chunk_fixup_kernel"
        _launch(
            chunked(name, False, value_rows, dtype),
            name,
            (VALUE_DIM // SCAN_COLUMNS, VALUE_HEADS, rows),
            SCAN_THREADS,
            [
                (columns["queries"], pointer),
                (columns["lengths"], pointer),
                (live_t, pointer),
                (arena, pointer),
                (transfers, pointer),
                (states, pointer),
                (length, i32),
            ],
            shared=SCAN_SHARED,
        )
        split = [(states, pointer), (rows, i32), (length, i32)]

    arguments = [
        (act["query"], pointer),
        (act["key"], pointer),
        (act["value"], pointer),
        (act["a"], pointer),
        (act["b"], pointer),
        (inputs["a_log"], pointer),
        (inputs["dt_bias"], pointer),
        (columns["offsets"], pointer),
        (columns["queries"], pointer),
        (columns["lengths"], pointer),
        (live_t, pointer),
        (columns["checkpoints"], pointer),
        (kept_t, pointer),
        (arena, pointer),
        (out, pointer),
        (act["qkv"].stride(0), i32),
        (act["a"].stride(0), i32),
        (KEY_DIM**-0.5, f32),
        (tokens, i32),
        *split,
    ]
    if norm:
        arguments += [
            (act["z"], pointer),
            (inputs["norm"], pointer),
            (act["z"].stride(0), i32),
            (1e-6, f32),
            (0, i32),
        ]
    name = "gdn_chunk_kernel"
    blocks = VALUE_DIM // BLOCK_V
    _launch(
        chunked(name, norm, value_rows, dtype, length is not None),
        name,
        (blocks, VALUE_HEADS, slots),
        128,
        arguments,
        blocks if norm else 1,
        shared=CHUNK_SHARED,
    )


def _windows(
    rows: list[Row], tokens: int
) -> tuple[torch.Tensor, list[int], list[int], list[int]]:
    """The arena of the convolution's windows, as `_layout` places states.

    A row's page holds a window of its own (three inputs of every channel),
    every other page and gap noise.
    """
    window_bytes = 3 * CHANNELS * 2
    pages = 2 * len(rows) + tokens + 1
    offsets, size = place(pages, window_bytes, True, len(rows) * 17 + tokens)
    generator = torch.Generator(device="cuda").manual_seed(11)
    arena = torch.randint(
        0, 256, (size,), dtype=torch.uint8, device="cuda", generator=generator
    )
    for index, row in enumerate(rows):
        if row.state is not None:
            window = torch.randn(
                3, CHANNELS, device="cuda", generator=generator
            ).to(torch.bfloat16)
            at = offsets[index]
            arena[at : at + window_bytes] = window.view(torch.uint8).flatten()

    live = [
        offsets[index] if row.state is not None else NO_PAGE
        for index, row in enumerate(rows)
    ]
    kept = [
        offsets[len(rows) + index]
        if row.checkpoint and row.state is not None
        else NO_PAGE
        for index, row in enumerate(rows)
    ]
    after = offsets[2 * len(rows) : 2 * len(rows) + tokens]
    return arena, live, kept, after


def _fusion_step(
    fusion,
    inputs,
    rows: list[Row],
    span: int,
    dtype,
    cluster_v: int | None,
    kernel_name: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One step over ``rows``: the fused kernel with ``cluster_v`` CTAs a
    value head, or, for ``None``, the convolution and then the recurrence
    with its norm, the two programs the fused kernel replaces.

    Returns:
        The outputs, the arena of states and the arena of windows.
    """  # noqa: D205
    pointer, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    columns = _columns(rows, span)
    tokens = int(columns["offsets"][-1])
    per_token = span > 1
    states, live, kept, after = _layout(inputs, rows, tokens, True, dtype)
    windows, w_live, w_kept, w_after = _windows(rows, tokens)
    act = _activations(inputs, rows, span)
    weight = inputs["conv"]
    out = torch.empty(
        tokens, VALUE_HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda"
    )
    token_pages = _pages(after if per_token else [NO_PAGE] * tokens)
    w_token_pages = _pages(w_after if per_token else [NO_PAGE] * tokens)
    span_columns = [
        (columns[name], pointer) for name in ("offsets", "queries", "lengths")
    ]
    norm = [
        (act["z"], pointer),
        (inputs["norm"], pointer),
        (act["z"].stride(0), i32),
        (1e-6, f32),
        (0, i32),
    ]

    if cluster_v is None:
        mixed = torch.empty(
            tokens, CHANNELS, dtype=torch.bfloat16, device="cuda"
        )
        conv = [(act["qkv"], pointer), (weight, pointer), (mixed, pointer)]
        conv += [*span_columns, (_pages(w_live), pointer)]
        conv += [(columns["checkpoints"], pointer), (_pages(w_kept), pointer)]
        conv += [(w_token_pages, pointer), (windows, pointer)]
        conv += [(CHANNELS, i32), (act["qkv"].stride(0), i32)]
        conv += [(int(per_token), i32)]
        _launch(
            fusion("conv", 1, None),
            "causal_conv1d_short",
            (-(-CHANNELS // 128), len(rows), 1),
            128,
            conv,
        )

        keys = KEY_HEADS * KEY_DIM
        rule = [
            (mixed[:, :keys], pointer),
            (mixed[:, keys : 2 * keys], pointer),
            (mixed[:, 2 * keys :], pointer),
            (act["a"], pointer),
            (act["b"], pointer),
            (inputs["a_log"], pointer),
            (inputs["dt_bias"], pointer),
            *span_columns,
            (_pages(live), pointer),
            (columns["checkpoints"], pointer),
            (_pages(kept), pointer),
            (token_pages, pointer),
            (states, pointer),
            (out, pointer),
            (CHANNELS, i32),
            (act["a"].stride(0), i32),
            (KEY_DIM**-0.5, f32),
            (int(per_token), i32),
            (tokens, i32),
            *norm,
        ]
        _launch(
            fusion("gdn", 1, dtype),
            "gdn_recurrent_norm_kernel",
            (1, VALUE_HEADS, len(rows)),
            256,
            rule,
        )
        return out, states, windows

    fused = [
        (act["qkv"], pointer),
        (weight, pointer),
        (act["a"], pointer),
        (act["b"], pointer),
        (inputs["a_log"], pointer),
        (inputs["dt_bias"], pointer),
        *span_columns,
        (_pages(live), pointer),
        (columns["checkpoints"], pointer),
        (_pages(kept), pointer),
        (token_pages, pointer),
        (states, pointer),
        (_pages(w_live), pointer),
        (_pages(w_kept), pointer),
        (w_token_pages, pointer),
        (windows, pointer),
        (out, pointer),
        (act["qkv"].stride(0), i32),
        (act["a"].stride(0), i32),
        (KEY_DIM**-0.5, f32),
        (int(per_token), i32),
        (int(per_token), i32),
        (tokens, i32),
        *norm,
    ]
    name = kernel_name or "gdn_conv_recurrent_norm_kernel"
    cluster = cluster_v * GROUP
    shared = (
        KEY_DIM * VALUE_DIM * 4
        if name == "gdn_conv_recurrent_norm_smem_kernel"
        and dtype == torch.float32
        else 0
    )
    _launch(
        fusion("gdn", cluster_v, dtype),
        name,
        (cluster, KEY_HEADS, len(rows)),
        256,
        fused,
        cluster,
        shared=shared,
    )
    return out, states, windows


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"]
)
@pytest.mark.parametrize(
    ("rows", "span"),
    [([DECODE, FRESH, PADDING], 1), ([VERIFY, PADDING], 3)],
    ids=["decode", "verification"],
)
@pytest.mark.parametrize(
    "cluster_v", [1, 2, 4], ids=["one-cta", "two-ctas", "four-ctas"]
)
def test_the_fused_convolution_computes_what_its_two_programs_do(
    fusion, inputs, rows, span, dtype, cluster_v
):
    """The fused kernels compute the convolution and then the recurrence.

    Every window page, the output and every state page hold what the
    convolution's program followed by the recurrence's write, and the bytes
    of either arena outside the step's pages stay as they were. One CTA a
    value head computes every number as the recurrence does, bit for bit; four
    CTAs a value head sum each key's products in other groups, an FP32
    reassociation, so their outputs and states agree to the BF16 precision
    the outputs are rounded to, one unit in the last place.
    """
    inputs = dict(inputs)
    generator = torch.Generator(device="cuda").manual_seed(5)
    inputs["conv"] = (
        torch.randn(CHANNELS, 4, device="cuda", generator=generator) * 0.5
    ).to(torch.bfloat16)

    out, states, windows = _fusion_step(fusion, inputs, rows, span, dtype, None)
    f_out, f_states, f_windows = _fusion_step(
        fusion, inputs, rows, span, dtype, cluster_v
    )

    assert torch.equal(f_windows, windows)
    if cluster_v == 1:
        assert torch.equal(f_out, out)
        assert torch.equal(f_states, states)
    else:
        bf16_ulp = 2**-7
        torch.testing.assert_close(
            f_out.float(),
            out.float(),
            rtol=bf16_ulp,
            atol=bf16_ulp * out.float().abs().max().item(),
        )
        reference = states.view(dtype).float()
        fused = f_states.view(dtype).float()
        torch.testing.assert_close(
            fused,
            reference,
            rtol=bf16_ulp,
            atol=bf16_ulp * reference[reference.isfinite()].abs().max().item(),
            equal_nan=True,
        )


# ---- The state's precision over a long request ----

#: A long request: prompt steps of the chunked rule, each continuing from the
#: page the step before it wrote, then one decode step a token on the CUDA
#: recurrence.
PROMPT_STEPS, PROMPT_STEP_TOKENS, DECODE_TOKENS = 4, 1024, 4096

#: The decode tokens after which the states are compared.
MEASURED = (64, 256, 1024, DECODE_TOKENS)

#: Each value head's step size `softplus(a + dt_bias)` at `a = 0`, with
#: `A_log = 0`: a decay of `exp(−dt)` a token, so the heads remember about
#: 1000, 100, 10 and 1 tokens. The long memories are those over which a
#: rounding of the stored state accumulates.
STEP_SIZES = (1e-3, 1e-2, 1e-1, 1.0)

#: FP32's unit roundoff.
FP32_UNIT = 2.0**-24

#: The probabilistic rounding-error bound's multiplier (Higham and Mary, "A
#: New Approach to Probabilistic Rounding Error Analysis", SIAM J. Sci.
#: Comput. 41(5), 2019, Theorem 2.4): `n` roundings of unit roundoff `u`
#: perturb a result by at most `λ·√n·u` relative with probability at least
#: `1 − 2n·exp(−λ²(1 − u)²/2)`, above `1 − 10⁻⁴` here for λ = 7.
LAMBDA = 7.0


@pytest.fixture(scope="module")
def long_inputs() -> dict[str, torch.Tensor]:
    """One request's per-token inputs over its prompt and decode, in BF16."""
    generator = torch.Generator(device="cuda").manual_seed(3)
    positions = PROMPT_STEPS * PROMPT_STEP_TOKENS + DECODE_TOKENS
    width = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM

    def normal(*shape: int, scale: float = 1.0) -> torch.Tensor:
        values = torch.randn(*shape, device="cuda", generator=generator)
        return (values * scale).to(torch.bfloat16)

    # `dt_bias` is the softplus' inverse of each head's step size.
    steps = torch.tensor(STEP_SIZES, dtype=torch.float64, device="cuda")
    return {
        "qkv": normal(positions, width),
        "a": normal(positions, VALUE_HEADS, scale=0.25),
        "b": normal(positions, VALUE_HEADS),
        "a_log": torch.zeros(VALUE_HEADS, dtype=torch.bfloat16, device="cuda"),
        "dt_bias": torch.log(torch.expm1(steps)).to(torch.bfloat16),
    }


def _reference(
    inputs: dict[str, torch.Tensor], state: torch.Tensor, first: int, last: int
) -> tuple[torch.Tensor, dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    """The rule over tokens ``first .. last`` from ``state`` in float64.

    Computes the formula of ``gated_delta_rule.py`` on the BF16 inputs the
    kernels read, each widened exactly to float64.

    Returns:
        The state after the last token, the state after each token count of
        ``MEASURED`` (counted from ``first``), the largest ``‖S‖_F + ‖v‖₂``
        of each head over the tokens (the magnitude the state's rounding
        errors are relative to), and each token's outputs,
        ``[tokens, value_heads, value_dim]``.
    """
    keys = KEY_HEADS * KEY_DIM
    group = VALUE_HEADS // KEY_HEADS
    scale = KEY_DIM**-0.5
    a_log = inputs["a_log"].double()
    dt_bias = inputs["dt_bias"].double()

    state = state.double().clone()
    measured = {}
    outputs = []
    magnitude = torch.zeros(VALUE_HEADS, dtype=torch.float64, device="cuda")
    for token in range(first, last):
        row = inputs["qkv"][token].double()
        q = row[:keys].view(KEY_HEADS, KEY_DIM).repeat_interleave(group, 0)
        k = row[keys : 2 * keys].view(KEY_HEADS, KEY_DIM)
        k = k.repeat_interleave(group, 0)
        v = row[2 * keys :].view(VALUE_HEADS, VALUE_DIM)
        x = inputs["a"][token].double() + dt_bias
        softplus = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
        g = -torch.exp(a_log) * softplus
        beta = torch.sigmoid(inputs["b"][token].double())

        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        state = state * torch.exp(g)[:, None, None]
        recalled = torch.einsum("hk,hkv->hv", k, state)
        delta = (v - recalled) * beta[:, None]
        state = state + k[:, :, None] * delta[:, None, :]
        outputs.append(torch.einsum("hk,hkv->hv", q, state))

        magnitude = torch.maximum(
            magnitude, state.flatten(1).norm(dim=1) + v.norm(dim=1)
        )
        if token + 1 - first in MEASURED:
            measured[token + 1 - first] = state.clone()
    return state, measured, magnitude, torch.stack(outputs)


def _prompt_step(
    chunked, inputs, arena: torch.Tensor, dtype, start: int, count: int
) -> None:
    """One prompt step of ``count`` tokens from position ``start``.

    The chunked rule over the step's one row, unsplit, continuing from and
    writing the arena's one page.
    """
    keys = KEY_HEADS * KEY_DIM
    qkv = inputs["qkv"][start : start + count]
    act = {
        "qkv": qkv,
        "query": qkv[:, :keys],
        "key": qkv[:, keys : 2 * keys],
        "value": qkv[:, 2 * keys :],
        "a": inputs["a"][start : start + count],
        "b": inputs["b"][start : start + count],
    }
    columns = _columns([Row(count=count, end=start + count, state=0)], 0)
    out = torch.empty(
        count, VALUE_HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda"
    )
    _chunk(
        chunked, act, inputs, columns, ([0], [NO_PAGE]), arena, out,
        (False, False, dtype),
    )  # fmt: skip


def _decode_step(
    recurrence, inputs, arena: torch.Tensor, dtype, position: int
) -> None:
    """One decode step of the token at ``position`` on the CUDA recurrence
    (``gdn_recurrent_kernel``), advancing the arena's one page in place.
    """  # noqa: D205
    from cuda.bindings import driver

    keys = KEY_HEADS * KEY_DIM
    qkv = inputs["qkv"][position : position + 1]
    a = inputs["a"][position : position + 1]
    b = inputs["b"][position : position + 1]
    columns = _columns([Row(count=1, end=position + 1, state=0)], 0)
    out = torch.empty(
        1, VALUE_HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda"
    )
    pointers = [
        qkv[:, :keys], qkv[:, keys : 2 * keys], qkv[:, 2 * keys :], a, b,
        inputs["a_log"], inputs["dt_bias"], columns["offsets"],
        columns["queries"], columns["lengths"], _pages([0]),
        columns["checkpoints"], _pages([NO_PAGE]), _pages([NO_PAGE]), arena,
        out,
    ]  # fmt: skip
    arguments = [(tensor.data_ptr(), ctypes.c_void_p) for tensor in pointers]
    arguments += [
        (qkv.stride(0), ctypes.c_int32),
        (a.stride(0), ctypes.c_int32),
        (KEY_DIM**-0.5, ctypes.c_float),
        (0, ctypes.c_int32),
        (1, ctypes.c_int32),
    ]
    function = _checked(
        driver.cuModuleGetFunction(
            recurrence(False, dtype), b"gdn_recurrent_kernel"
        )
    )
    values, types = zip(*arguments, strict=True)
    stream = torch.cuda.current_stream().cuda_stream
    _checked(
        driver.cuLaunchKernel(
            function, VALUE_DIM // TILE_V, VALUE_HEADS, 1, 128, 1, 1, 0,
            stream, (values, types), 0,
        )
    )  # fmt: skip
    # The launch reads the tensors' addresses: they live until it completes.
    torch.cuda.synchronize()


def _long_request(chunked, recurrence, inputs, dtype):
    """The request's prompt and decode with its state stored in ``dtype``.

    Returns:
        The state after the prompt and after each token count of
        ``MEASURED`` of the decode, as the page holds them, in float64.
    """
    shape = (VALUE_HEADS, KEY_DIM, VALUE_DIM)
    arena = torch.zeros(
        VALUE_HEADS * KEY_DIM * VALUE_DIM * dtype.itemsize,
        dtype=torch.uint8,
        device="cuda",
    )

    def page() -> torch.Tensor:
        return arena.view(dtype).view(shape).double().clone()

    for step in range(PROMPT_STEPS):
        start = step * PROMPT_STEP_TOKENS
        _prompt_step(chunked, inputs, arena, dtype, start, PROMPT_STEP_TOKENS)
    torch.cuda.synchronize()
    prompted = page()

    first = PROMPT_STEPS * PROMPT_STEP_TOKENS
    measured = {}
    for index in range(DECODE_TOKENS):
        _decode_step(recurrence, inputs, arena, dtype, first + index)
        if index + 1 in MEASURED:
            measured[index + 1] = page()
    return prompted, measured


def test_an_fp32_state_tracks_the_float64_rule_where_a_bf16_one_drifts(
    chunked, recurrence, long_inputs
):
    """The state a long request's decode keeps, against the rule in float64.

    The rule's step is non-expansive in the state (`exp(g) ≤ 1`, `β ≤ 1`
    and `‖k̂‖ ≤ 1` make `exp(g)(I − β k̂k̂ᵀ)` a contraction), so a rounding
    error of one step is never amplified by later ones, and the error after
    `T` steps is the sum of the steps' own. A step rounds each state element
    through a key-length dot product and a few more operations, about
    `K + 16` roundings relative to `‖S‖_F + ‖v‖`, so by the probabilistic
    bound an FP32 state stays within `λ·√(T·(K + 16))·u` of the float64 rule,
    relative to the largest such magnitude. Each decode starts from the state
    its own prompt left, so only the decode's arithmetic is measured.

    A BF16 state is rounded to eight significant bits after every token; on
    the head that remembers about a thousand tokens those roundings
    accumulate beyond what FP32 arithmetic explains, and grow with the
    decode's length.
    """
    first = PROMPT_STEPS * PROMPT_STEP_TOKENS
    last = first + DECODE_TOKENS
    zero = torch.zeros(VALUE_HEADS, KEY_DIM, VALUE_DIM, device="cuda")
    prompted, _, _, _ = _reference(long_inputs, zero, 0, first)

    errors = {}
    for dtype in (torch.float32, torch.bfloat16):
        state, measured = _long_request(chunked, recurrence, long_inputs, dtype)
        _, reference, magnitude, _ = _reference(long_inputs, state, first, last)
        prompt_error = (state - prompted).flatten(1).norm(dim=1)
        print(
            f"{dtype}: prompt of {first} tokens, ‖ΔS‖_F / ‖S‖_F a head "
            f"{(prompt_error / prompted.flatten(1).norm(dim=1)).tolist()}"
        )
        errors[dtype] = {}
        for count in MEASURED:
            error = (measured[count] - reference[count]).flatten(1).norm(dim=1)
            errors[dtype][count] = error / magnitude
            print(
                f"{dtype}: after {count} decode tokens, ‖ΔS‖_F relative a "
                f"head {errors[dtype][count].tolist()}"
            )

    bound = LAMBDA * (DECODE_TOKENS * (KEY_DIM + 16)) ** 0.5 * FP32_UNIT
    print(f"FP32 bound after {DECODE_TOKENS} tokens: {bound:.3e}")
    for count in MEASURED:
        bound_at = LAMBDA * (count * (KEY_DIM + 16)) ** 0.5 * FP32_UNIT
        assert (errors[torch.float32][count] <= bound_at).all(), count

    remembering = STEP_SIZES.index(min(STEP_SIZES))
    drift = errors[torch.bfloat16]
    assert drift[DECODE_TOKENS][remembering] > bound
    assert drift[DECODE_TOKENS][remembering] > drift[MEASURED[0]][remembering]


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float32], ids=["bf16", "f32"]
)
@pytest.mark.parametrize(
    "kernel_name",
    ["gdn_conv_recurrent_norm_kernel", "gdn_conv_recurrent_norm_smem_kernel"],
    ids=["reg", "smem-tma"],
)
@pytest.mark.parametrize(
    ("rows", "span"),
    [
        ([DECODE, FRESH, PADDING], 1),
        ([Row(count=4, end=12, state=0, checkpoint=10), FRESH, PADDING], 4),
        ([Row(count=5, end=15, state=0, checkpoint=14), PADDING], 5),
    ],
    ids=["decode", "verify4", "multichunk5"],
)
def test_fused_smem_and_multichunk_match_two_programs(
    fusion, inputs, dtype, kernel_name, rows, span
):
    """Register and TMA-SMEM fused kernels match the reference bit for bit.

    Covers single-token decode, 4-token speculative verification, and
    multi-chunk (`count > 4`) spans with fresh rows, padding rows, checkpoints,
    and per-token page writebacks for both BF16 and FP32 recurrent state.
    """
    inputs = dict(inputs)
    generator = torch.Generator(device="cuda").manual_seed(19)
    inputs["conv"] = (
        torch.randn(CHANNELS, 4, device="cuda", generator=generator) * 0.5
    ).to(torch.bfloat16)

    out, states, windows = _fusion_step(fusion, inputs, rows, span, dtype, None)
    f_out, f_states, f_windows = _fusion_step(
        fusion, inputs, rows, span, dtype, 1, kernel_name=kernel_name
    )

    assert torch.equal(f_windows, windows)
    assert torch.equal(f_out, out)
    assert torch.equal(f_states, states)


@pytest.mark.parametrize(
    "state_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "f32"]
)
def test_fused_qwen36_tp4_bs64_smem_matches_reg(tmp_path, state_dtype):
    """TMA-SMEM fused GDN matches register GDN at Qwen3.6 TP4 BS=64 shape.

    Exercises all 512 CTAs (KH=4, VH=8, BS=64, span=4) for both BF16 (32 KiB
    static SMEM, 4 blk/SM) and FP32 (64 KiB dynamic SMEM, 3 blk/SM) state and
    checks outputs, recurrent states, and conv windows bit for bit.
    """
    from cuda.bindings import driver

    kh, vh, kd, vd = 4, 8, 128, 128
    channels = 2 * kh * kd + vh * vd
    group = vh // kh
    bs, span = 64, 4
    tokens = bs * span
    state_code = CUDA_TYPES[state_dtype]
    cubin = tmp_path / f"gdn_qwen36_tp4_{state_code}.cubin"
    _nvcc(
        CUDA_SOURCE,
        cubin,
        {
            "HLSE_DTYPE": 1,
            "HLSE_STATE_DTYPE": state_code,
            "HLSE_KEY_HEADS": kh,
            "HLSE_VALUE_HEADS": vh,
            "HLSE_KEY_DIM": kd,
            "HLSE_VALUE_DIM": vd,
            "HLSE_TILE_V": 32,
            "HLSE_VALUE_ROWS": 0,
            "HLSE_CLUSTER_V": 1,
        },
    )
    torch.zeros(1, device="cuda")
    module = _checked(driver.cuModuleLoadData(cubin.read_bytes()))
    try:
        gen = torch.Generator(device="cuda").manual_seed(36)
        qkv = torch.randn(
            tokens, 3088, dtype=torch.bfloat16, device="cuda", generator=gen
        )
        cw = (
            torch.randn(
                channels, 4, dtype=torch.bfloat16, device="cuda", generator=gen
            )
            * 0.25
        )
        a = (
            torch.randn(
                tokens, vh, dtype=torch.bfloat16, device="cuda", generator=gen
            )
            * 0.25
        )
        b = (
            torch.randn(
                tokens, vh, dtype=torch.bfloat16, device="cuda", generator=gen
            )
            * 0.25
        )
        a_log = (
            torch.randn(vh, dtype=torch.bfloat16, device="cuda", generator=gen)
            * 0.25
        )
        dt_bias = (
            torch.randn(vh, dtype=torch.bfloat16, device="cuda", generator=gen)
            * 0.25
        )
        z = torch.randn(
            tokens, vh * vd, dtype=torch.bfloat16, device="cuda", generator=gen
        )
        nw = torch.randn(vd, dtype=torch.bfloat16, device="cuda", generator=gen)

        state_elem = state_dtype.itemsize
        state_bytes = vh * kd * vd * state_elem
        win_bytes = 3 * channels * 2
        st_init = (
            torch.randn(
                (bs + tokens) * (state_bytes // state_elem),
                dtype=state_dtype,
                device="cuda",
                generator=gen,
            )
            * 0.1
        )
        wn_init = (
            torch.randn(
                (bs + tokens) * (win_bytes // 2),
                dtype=torch.bfloat16,
                device="cuda",
                generator=gen,
            )
            * 0.1
        )
        offsets = torch.arange(
            0, tokens + 1, span, dtype=torch.int32, device="cuda"
        )
        queries = torch.full((bs,), span, dtype=torch.int32, device="cuda")
        lengths = torch.full((bs,), 64, dtype=torch.int32, device="cuda")
        ckpts = torch.full((bs,), -1, dtype=torch.int32, device="cuda")
        no_pages = torch.full((bs,), NO_PAGE, dtype=torch.int64, device="cuda")
        sp = torch.arange(bs, dtype=torch.int64, device="cuda") * state_bytes
        stp = (
            torch.arange(tokens, dtype=torch.int64, device="cuda") + bs
        ) * state_bytes
        wp = torch.arange(bs, dtype=torch.int64, device="cuda") * win_bytes
        wtp = (
            torch.arange(tokens, dtype=torch.int64, device="cuda") + bs
        ) * win_bytes

        pointer, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
        results = {}
        for name in (
            "gdn_conv_recurrent_norm_kernel",
            "gdn_conv_recurrent_norm_smem_kernel",
        ):
            st = st_init.clone()
            wn = wn_init.clone()
            out = torch.empty(
                tokens, vh, vd, dtype=torch.bfloat16, device="cuda"
            )
            args = [
                (qkv, pointer),
                (cw, pointer),
                (a, pointer),
                (b, pointer),
                (a_log, pointer),
                (dt_bias, pointer),
                (offsets, pointer),
                (queries, pointer),
                (lengths, pointer),
                (sp, pointer),
                (ckpts, pointer),
                (no_pages, pointer),
                (stp, pointer),
                (st, pointer),
                (wp, pointer),
                (no_pages, pointer),
                (wtp, pointer),
                (wn, pointer),
                (out, pointer),
                (3088, i32),
                (vh, i32),
                (kd**-0.5, f32),
                (1, i32),
                (1, i32),
                (tokens, i32),
                (z, pointer),
                (nw, pointer),
                (vh * vd, i32),
                (1e-6, f32),
                (0, i32),
            ]
            shared = (
                kd * vd * 4
                if name == "gdn_conv_recurrent_norm_smem_kernel"
                and state_dtype == torch.float32
                else 0
            )
            _launch(
                module, name, (group, kh, bs), 256, args, group, shared=shared
            )
            results[name] = (out, st, wn)

        o_r, s_r, w_r = results["gdn_conv_recurrent_norm_kernel"]
        o_s, s_s, w_s = results["gdn_conv_recurrent_norm_smem_kernel"]
        assert torch.equal(o_r, o_s)
        assert torch.equal(s_r, s_s)
        assert torch.equal(w_r, w_s)

        if state_dtype == torch.float32:
            # Verify the FP32 key-head single-CTA kernel (BS=64 1-wave path)
            # matches bit for bit in both single-chunk and general modes.
            for sc in (0, 1):
                sc_cubin = tmp_path / f"gdn_qwen36_khead_sc{sc}.cubin"
                _nvcc(
                    CUDA_SOURCE,
                    sc_cubin,
                    {
                        "HLSE_DTYPE": 1,
                        "HLSE_STATE_DTYPE": state_code,
                        "HLSE_KEY_HEADS": kh,
                        "HLSE_VALUE_HEADS": vh,
                        "HLSE_KEY_DIM": kd,
                        "HLSE_VALUE_DIM": vd,
                        "HLSE_TILE_V": 32,
                        "HLSE_VALUE_ROWS": 0,
                        "HLSE_CLUSTER_V": 1,
                        "HLSE_SINGLE_CHUNK": sc,
                    },
                )
                sc_mod = _checked(
                    driver.cuModuleLoadData(sc_cubin.read_bytes())
                )
                try:
                    st = st_init.clone()
                    wn = wn_init.clone()
                    out = torch.empty(
                        tokens, vh, vd, dtype=torch.bfloat16, device="cuda"
                    )
                    kh_args = list(args)
                    kh_args[13] = (st, pointer)
                    kh_args[17] = (wn, pointer)
                    kh_args[18] = (out, pointer)
                    _launch(
                        sc_mod,
                        "gdn_conv_recurrent_norm_khead_kernel",
                        (1, kh, bs),
                        256,
                        kh_args,
                        cluster=1,
                    )
                    assert torch.equal(out, o_r)
                    assert torch.equal(st, s_r)
                    assert torch.equal(wn, w_r)
                finally:
                    _checked(driver.cuModuleUnload(sc_mod))

    finally:
        _checked(driver.cuModuleUnload(module))


@pytest.mark.parametrize("cluster_v", [1, 2, 4], ids=["cv1", "cv2", "cv4"])
@pytest.mark.parametrize(
    "state_dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"]
)
@pytest.mark.parametrize(
    ("rows", "span"),
    [
        ([DECODE, FRESH, PADDING], 1),
        ([Row(count=4, end=12, state=0, checkpoint=10), FRESH, PADDING], 4),
    ],
    ids=["decode", "verify4"],
)
def test_fused_single_chunk_and_khead_match_two_programs(
    tmp_path, fusion, inputs, cluster_v, state_dtype, rows, span
):
    """Single-chunk register and khead fused kernels match the reference."""
    from cuda.bindings import driver

    inputs = dict(inputs)
    generator = torch.Generator(device="cuda").manual_seed(23)
    inputs["conv"] = (
        torch.randn(CHANNELS, 4, device="cuda", generator=generator) * 0.5
    ).to(torch.bfloat16)

    ref_out, ref_states, ref_windows = _fusion_step(
        fusion, inputs, rows, span, state_dtype, None
    )

    cubin = (
        tmp_path
        / f"gdn_sc1_cv{cluster_v}_{CUDA_TYPES[state_dtype]}_{span}.cubin"
    )
    _nvcc(
        CUDA_SOURCE,
        cubin,
        {
            "HLSE_DTYPE": 1,
            "HLSE_STATE_DTYPE": CUDA_TYPES[state_dtype],
            "HLSE_KEY_HEADS": KEY_HEADS,
            "HLSE_VALUE_HEADS": VALUE_HEADS,
            "HLSE_KEY_DIM": KEY_DIM,
            "HLSE_VALUE_DIM": VALUE_DIM,
            "HLSE_TILE_V": TILE_V,
            "HLSE_VALUE_ROWS": 0,
            "HLSE_CLUSTER_V": cluster_v,
            "HLSE_SINGLE_CHUNK": 1,
        },
    )
    torch.zeros(1, device="cuda")
    mod = _checked(driver.cuModuleLoadData(cubin.read_bytes()))
    try:

        def loader(_name, _cv, _dt):
            return mod

        f_out, f_states, f_windows = _fusion_step(
            loader, inputs, rows, span, state_dtype, cluster_v
        )
        assert torch.equal(f_windows, ref_windows)
        if cluster_v == 1:
            assert torch.equal(f_out, ref_out)
            assert torch.equal(f_states, ref_states)
        else:
            bf16_ulp = 2**-7
            torch.testing.assert_close(
                f_out.float(),
                ref_out.float(),
                rtol=bf16_ulp,
                atol=bf16_ulp * ref_out.float().abs().max().item(),
            )
            reference = ref_states.view(state_dtype).float()
            fused = f_states.view(state_dtype).float()
            torch.testing.assert_close(
                fused,
                reference,
                rtol=bf16_ulp,
                atol=bf16_ulp
                * reference[reference.isfinite()].abs().max().item(),
                equal_nan=True,
            )

        if cluster_v == 1 and state_dtype == torch.float32:
            # Also verify `gdn_conv_recurrent_norm_khead_kernel` (`cluster=1`).
            pointer, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
            columns = _columns(rows, span)
            tokens = int(columns["offsets"][-1])
            per_token = span > 1
            states, live, kept, after = _layout(
                inputs, rows, tokens, True, state_dtype
            )
            windows, w_live, w_kept, w_after = _windows(rows, tokens)
            act = _activations(inputs, rows, span)
            out = torch.empty(
                tokens,
                VALUE_HEADS,
                VALUE_DIM,
                dtype=torch.bfloat16,
                device="cuda",
            )
            token_pages = _pages(after if per_token else [NO_PAGE] * tokens)
            w_token_pages = _pages(w_after if per_token else [NO_PAGE] * tokens)
            span_columns = [
                (columns[n], pointer) for n in ("offsets", "queries", "lengths")
            ]
            fused_args = [
                (act["qkv"], pointer),
                (inputs["conv"], pointer),
                (act["a"], pointer),
                (act["b"], pointer),
                (inputs["a_log"], pointer),
                (inputs["dt_bias"], pointer),
                *span_columns,
                (_pages(live), pointer),
                (columns["checkpoints"], pointer),
                (_pages(kept), pointer),
                (token_pages, pointer),
                (states, pointer),
                (_pages(w_live), pointer),
                (_pages(w_kept), pointer),
                (w_token_pages, pointer),
                (windows, pointer),
                (out, pointer),
                (act["qkv"].stride(0), i32),
                (act["a"].stride(0), i32),
                (KEY_DIM**-0.5, f32),
                (int(per_token), i32),
                (int(per_token), i32),
                (tokens, i32),
                (act["z"], pointer),
                (inputs["norm"], pointer),
                (act["z"].stride(0), i32),
                (1e-6, f32),
                (0, i32),
            ]
            _launch(
                mod,
                "gdn_conv_recurrent_norm_khead_kernel",
                (1, KEY_HEADS, len(rows)),
                256,
                fused_args,
                cluster=1,
            )
            assert torch.equal(windows, ref_windows)
            assert torch.equal(out, ref_out)
            assert torch.equal(states, ref_states)
    finally:
        _checked(driver.cuModuleUnload(mod))
