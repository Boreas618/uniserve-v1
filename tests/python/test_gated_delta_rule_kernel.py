"""The gated delta rule's kernels on a GPU.

The kernels are ``packages/kernels/builtin-kernels``' ``recurrent`` sources.
The operator computes the rule by two algorithms, the recurrence and the
chunked rule, and a row takes the one its own advance calls for
(``gated_delta_rule.py``): a row's outputs and state are the same numbers
whatever else its step holds and whichever form of the chunked rule's scan
the step's memory selects. A request's state is a page of the device arena,
named by its byte offset (``evoserve::context::Field``): the kernels read and
write exactly the pages a step's columns name, wherever they lie, and leave
every other byte of the arena as it was.

These tests launch the Triton programs as the operator does, and the CUDA
recurrence compiled by nvcc as its build states it, and compare bit for bit.
The reference layout puts page ``i`` at ``i · page_bytes``, the layout of a
pool of fixed-size blocks; the scattered layout puts the same pages in a
permuted order at 256-byte-aligned offsets with gaps of noise between them.
"""

from __future__ import annotations

import ctypes
import importlib.util
import random
import subprocess
from dataclasses import dataclass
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

#: Qwen3.6's head widths, over a quarter of its heads (one tensor-parallel
#: rank's share).
KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM = 2, 4, 128, 128

#: The chunk the operator solves together, and the block-doubling levels of
#: its inverse.
CHUNK, LEVELS = 64, 6

#: The recurrence takes every row: a step whose rows advance by one token at
#: most.
UNBOUNDED = 2**31 - 1

#: The alignment of every page in the arena (`evoserve::context::PAGE_ALIGN`).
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
    spec = importlib.util.spec_from_file_location("gated_delta_rule", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    inputs: dict[str, torch.Tensor],
    rows: list[Row],
    two_stage: bool = False,
    span: int = 0,
    scattered: bool = True,
    dtype: torch.dtype = torch.float32,
) -> Step:
    """One step over ``rows``, launched as the operator launches it.

    Both algorithms run over a packed step (``span`` zero), the chunked
    rule's scan in its two-stage form when ``two_stage``; the recurrence alone
    runs over a step of one stride, which lays every row's span of ``span``
    tokens out whole and, above one token, keeps the state after each token
    (a verification).
    """
    columns = _columns(rows, span)
    tokens = int(columns["offsets"][-1])
    per_token = span > 1
    arena, live, kept, after = _layout(inputs, rows, tokens, scattered, dtype)
    before = arena.clone()

    live_t, kept_t = _pages(live), _pages(kept)
    token_t = _pages(after if per_token else [NO_PAGE] * tokens)
    act = _activations(inputs, rows, span)
    query, key, value = act["query"], act["key"], act["value"]
    a, b = act["a"], act["b"]
    a_log, dt_bias = inputs["a_log"], inputs["dt_bias"]
    offsets, queries = columns["offsets"], columns["queries"]
    lengths, checkpoints = columns["lengths"], columns["checkpoints"]
    # The programs address the whole arena in the state's element type.
    state = arena.view(dtype)

    bf16 = {"dtype": torch.bfloat16, "device": "cuda"}
    out = torch.empty(tokens, VALUE_HEADS, VALUE_DIM, **bf16)
    row_stride, gate_stride = act["qkv"].stride(0), a.stride(0)
    scale = KEY_DIM**-0.5
    chunked = span == 0
    recurrent_tokens = 1 if chunked else UNBOUNDED
    rows_n = len(rows)
    heads = {
        "KEY_HEADS": KEY_HEADS,
        "VALUE_HEADS": VALUE_HEADS,
        "KEY_DIM": KEY_DIM,
        "VALUE_DIM": VALUE_DIM,
    }

    if chunked:
        max_chunks = -(-tokens // CHUNK) + 1
        w = torch.empty(tokens, VALUE_HEADS, KEY_DIM, **bf16)
        u = torch.empty(tokens, VALUE_HEADS, VALUE_DIM, **bf16)
        gamma = torch.empty(
            tokens, VALUE_HEADS, dtype=torch.float32, device="cuda"
        )
        kernels._gdn_chunk_prepare_kernel[(max_chunks, VALUE_HEADS, rows_n)](
            key, value, a, b, a_log, dt_bias, offsets, queries, lengths,
            live_t, w, u, gamma, row_stride, gate_stride, recurrent_tokens,
            **heads, CHUNK=CHUNK, LEVELS=LEVELS, FAST_TF32=True, DOT_MODE=1,
            num_warps=8,
        )  # fmt: skip
        if two_stage:
            block = 64
            grid = (VALUE_DIM // block, VALUE_HEADS, rows_n)
            kernels._gdn_chunk_recurrence_kernel[grid](
                query, key, w, u, gamma, offsets, queries, lengths, live_t,
                checkpoints, kept_t, state, out, row_stride, scale,
                recurrent_tokens, **heads, BLOCK=block, CHUNK=CHUNK,
                VALUE_ROWS=False, DOT_MODE=1, num_warps=8,
            )  # fmt: skip
        else:
            slots = tokens // CHUNK + 2 * rows_n
            chunk_states = torch.empty(
                slots, VALUE_HEADS, KEY_DIM, VALUE_DIM, **bf16
            )
            block = 32
            grid = (VALUE_DIM // block, VALUE_HEADS, rows_n)
            kernels._gdn_chunk_state_kernel[grid](
                key, w, u, gamma, offsets, queries, lengths, live_t,
                checkpoints, kept_t, state, chunk_states, row_stride,
                recurrent_tokens, **heads, BLOCK=block, CHUNK=CHUNK,
                VALUE_ROWS=False, DOT_MODE=1, num_warps=4, num_stages=3,
            )  # fmt: skip
            block = 64
            grid = (max_chunks * (VALUE_DIM // block), VALUE_HEADS, rows_n)
            kernels._gdn_chunk_output_kernel[grid](
                query, key, u, gamma, chunk_states, offsets, queries, lengths,
                live_t, out, row_stride, scale, recurrent_tokens, **heads,
                BLOCK=block, CHUNK=CHUNK, DOT_MODE=1, num_warps=8,
            )  # fmt: skip

    block = 64
    kernels._gated_delta_rule_kernel[(VALUE_DIM // block, VALUE_HEADS, rows_n)](
        query, key, value, a, b, a_log, dt_bias, offsets, queries, lengths,
        live_t, checkpoints, kept_t, token_t, state, out, row_stride,
        gate_stride, scale, int(per_token), recurrent_tokens, tokens, **heads,
        BLOCK=block, VALUE_ROWS=False, num_warps=4,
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
    ("rows", "two_stage", "span"),
    [
        ([PROMPT, DECODE, PADDING], False, 0),
        ([PROMPT, DECODE, PADDING], True, 0),
        ([VERIFY, PADDING], False, 3),
    ],
    ids=["three-stage", "two-stage", "verification"],
)
def test_scattered_pages_compute_what_the_block_layout_does(
    kernels, inputs, rows, two_stage, span, dtype
):
    dense = _step(kernels, inputs, rows, two_stage, span, False, dtype)
    scattered = _step(kernels, inputs, rows, two_stage, span, True, dtype)

    assert torch.equal(dense.out, scattered.out)
    _same_pages(dense, scattered, dtype)
    assert scattered.untouched(dtype)
    # A padding request's outputs are finite zeros.
    first = sum(span or row.count for row in rows[:-1])
    padded = scattered.out[first:]
    assert torch.equal(padded, torch.zeros_like(padded))


def test_the_two_scan_forms_compute_the_same_values(kernels, inputs):
    three = _step(kernels, inputs, [PROMPT, DECODE], two_stage=False)
    two = _step(kernels, inputs, [PROMPT, DECODE], two_stage=True)

    assert torch.equal(three.out, two.out)
    _same_pages(three, two, torch.float32)


def test_a_prompt_computes_the_same_values_beside_a_decode(kernels, inputs):
    alone = _step(kernels, inputs, [PROMPT])
    mixed = _step(kernels, inputs, [PROMPT, DECODE])

    assert torch.equal(alone.out, mixed.out[: PROMPT.count])
    for role in ("live", "kept"):
        ours, theirs = getattr(alone, role)[0], getattr(mixed, role)[0]
        assert torch.equal(
            alone.page(ours, torch.float32), mixed.page(theirs, torch.float32)
        )


def test_a_decode_computes_the_same_values_beside_a_prompt(kernels, inputs):
    alone = _step(kernels, inputs, [DECODE], span=1)
    mixed = _step(kernels, inputs, [PROMPT, DECODE])

    assert torch.equal(alone.out, mixed.out[PROMPT.count :])
    assert torch.equal(
        alone.page(alone.live[0], torch.float32),
        mixed.page(mixed.live[1], torch.float32),
    )


def test_a_decode_computes_the_same_values_in_a_wider_stride(kernels, inputs):
    alone = _step(kernels, inputs, [DECODE], span=1)
    strided = _step(kernels, inputs, [DECODE], span=2)

    assert torch.equal(alone.out[0], strided.out[0])
    assert torch.equal(
        alone.page(alone.live[0], torch.float32),
        strided.page(strided.live[0], torch.float32),
    )
    # The span's token past the row's queries is no row's: a finite zero.
    assert torch.equal(strided.out[1], torch.zeros_like(strided.out[1]))


# ---- The CUDA recurrence (`gdn_cuda.cu`) ----

#: The element-type codes of the CUDA build (`gdn_cuda_build.py`).
CUDA_TYPES = {torch.float32: 0, torch.bfloat16: 1}

#: The value columns one CTA of `gdn_recurrent_kernel` owns.
TILE_V = 32


def _checked(result: tuple) -> object:
    """The value of a driver call, which must succeed."""
    error, *values = result
    assert int(error) == 0, error
    return values[0] if values else None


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
            "EVOSERVE_DTYPE": 1,
            "EVOSERVE_STATE_DTYPE": CUDA_TYPES[dtype],
            "EVOSERVE_KEY_HEADS": KEY_HEADS,
            "EVOSERVE_VALUE_HEADS": VALUE_HEADS,
            "EVOSERVE_KEY_DIM": KEY_DIM,
            "EVOSERVE_VALUE_DIM": VALUE_DIM,
            "EVOSERVE_TILE_V": TILE_V,
            "EVOSERVE_VALUE_ROWS": int(value_rows),
        }
        nvcc = Path(CUDA_HOME) / "bin" / "nvcc"
        subprocess.run(
            [
                str(nvcc),
                "-cubin",
                f"-arch=sm_{major}{minor}a",
                "-std=c++20",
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
        (UNBOUNDED, ctypes.c_int32),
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
