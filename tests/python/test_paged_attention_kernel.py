"""The paged attention programs of the built-in kernel package on a GPU.

``packages/kernels/builtin-kernels/kernels/attention`` holds the programs the
``paged_attention`` kernel launches over the pages an appended context lends
(``evoserve::context::Pages``). A step of one stride (a verification of drafts)
lays row ``r`` over the tokens ``r · span .. (r + 1) · span``: its
``queries[r]`` queries first, at the positions ``lengths[r] − queries[r] ..
lengths[r]``, and the span's other tokens no row's. These checks hold the two
programs that read such a step to that contract:

- the staging program, which places a row's queries at the end of its span for
  the trtllm-gen generation kernels and moves their outputs back, every token
  no row owns written as zero;
- the Triton prefill program over a step of one stride, each row's real length
  and its own query count, against the attention of each query over the keys
  up to its own position;
- both programs over planes that are views of one device arena, whose rows
  state more keys than their tables name pages: a table entry that names no
  page (``u32::MAX``, read as -1) is no key, never read, and a row that names
  none writes zero.
"""

from __future__ import annotations

import importlib.util
import math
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

#: The package's attention programs, as it compiles them.
SOURCES = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "attention"
)

#: A verification of three drafts: four tokens a row's span.
SPAN = 4

#: Rows of every count a verification holds: whole, fewer drafts, none at
#: all, and a row the step holds no token of.
QUERIES = [4, 2, 1, 0]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SOURCES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def stage() -> ModuleType:
    return _load("stage")


@pytest.fixture(scope="module")
def paged() -> ModuleType:
    return _load("paged_attention")


def _counts() -> torch.Tensor:
    return torch.tensor(QUERIES, dtype=torch.int32, device="cuda")


def test_a_rows_queries_are_staged_at_its_spans_end_and_come_back_in_place(
    stage: ModuleType,
) -> None:
    rows, width = len(QUERIES), 96
    tokens = rows * SPAN
    source = torch.randn(tokens, width, device="cuda").to(torch.bfloat16)
    staged = torch.full_like(source, float("nan"))
    back = torch.full_like(source, float("nan"))
    block = 1 << (width - 1).bit_length()

    def launch(src: torch.Tensor, dst: torch.Tensor, gather: bool) -> None:
        stage._stage_kernel[(tokens, triton_cdiv(width, block))](
            src,
            dst,
            _counts(),
            src.stride(0),
            dst.stride(0),
            SPAN,
            width,
            GATHER=gather,
            BLOCK=block,
            num_warps=4,
        )

    launch(source, staged, True)
    launch(staged, back, False)
    torch.cuda.synchronize()

    for row, count in enumerate(QUERIES):
        first, shift = row * SPAN, SPAN - count
        # The row's queries end its staged span, the slots before them zero.
        assert torch.equal(
            staged[first + shift : first + SPAN], source[first : first + count]
        )
        assert torch.count_nonzero(staged[first : first + shift]) == 0
        # Back in place, and the span's tokens no row owns are zero, not stale.
        assert torch.equal(
            back[first : first + count], source[first : first + count]
        )
        assert torch.count_nonzero(back[first + count : first + SPAN]) == 0


def triton_cdiv(value: int, divisor: int) -> int:
    return -(-value // divisor)


def test_a_verification_attends_each_rows_own_queries_at_their_real_positions(
    paged: ModuleType,
) -> None:
    q_heads, kv_heads, head_dim, page = 4, 2, 64, 16
    rows = len(QUERIES)
    tokens = rows * SPAN
    lengths = [37, 18, 5, 0]
    max_pages = 4
    scale = 1.0 / math.sqrt(head_dim)
    generator = torch.Generator(device="cuda").manual_seed(7)

    # Each row's blocks follow one another in the pool; block 0 is no row's.
    pool_blocks = 1 + rows * max_pages
    keys = torch.randn(
        pool_blocks,
        page,
        kv_heads,
        head_dim,
        device="cuda",
        generator=generator,
    ).to(torch.bfloat16)
    values = torch.randn(
        pool_blocks,
        page,
        kv_heads,
        head_dim,
        device="cuda",
        generator=generator,
    ).to(torch.bfloat16)
    tables = torch.tensor(
        [
            [1 + row * max_pages + block for block in range(max_pages)]
            for row in range(rows)
        ],
        dtype=torch.int32,
        device="cuda",
    )
    query = torch.randn(
        tokens, q_heads, head_dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    out = torch.full_like(query, float("nan"))
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    offsets = torch.tensor(
        [row * SPAN for row in range(rows + 1)],
        dtype=torch.int32,
        device="cuda",
    )

    group_pad = 1 << ((q_heads // kv_heads) - 1).bit_length()
    tile_rows = max(16, min(128, 16384 // head_dim))
    block_q = max(1, tile_rows // group_pad)
    tile = max(16, 8192 // head_dim)
    grid = (triton_cdiv(tokens, block_q) + rows, kv_heads)
    paged._paged_attention_prefill_kernel[grid](
        out,
        query,
        keys,
        values,
        None,
        None,
        tables,
        seq_lens,
        offsets,
        _counts(),
        *query.stride(),
        *keys.stride(),
        *values.stride(),
        *out.stride(),
        max_pages,
        page,
        scale,
        SPAN,
        0,
        tokens,
        rows,
        HEAD_DIM=head_dim,
        PAGE=page,
        GROUP=q_heads // kv_heads,
        QUANTIZED=False,
        OUT_BF16=True,
        BLOCK_Q=block_q,
        GROUP_PAD=group_pad,
        TILE=tile,
        TENSOR_CORES=True,
        F16_SCORES=False,
        WINDOW=0,
        num_warps=8,
        num_stages=2,
    )
    torch.cuda.synchronize()

    group = q_heads // kv_heads
    for row, (count, length) in enumerate(zip(QUERIES, lengths)):
        first = row * SPAN
        blocks = tables[row].long()
        row_keys = keys[blocks].reshape(-1, kv_heads, head_dim).float()
        row_values = values[blocks].reshape(-1, kv_heads, head_dim).float()
        for place in range(count):
            position = length - count + place
            token = first + place
            for head in range(q_heads):
                kv = head // group
                scores = (
                    row_keys[: position + 1, kv] @ query[token, head].float()
                ) * scale
                expected = (
                    torch.softmax(scores, 0) @ row_values[: position + 1, kv]
                )
                torch.testing.assert_close(
                    out[token, head].float(), expected, atol=3e-2, rtol=3e-2
                )
        # The span's tokens past the row's queries are no row's: zero.
        assert torch.count_nonzero(out[first + count : first + SPAN]) == 0


#: Qwen3-30B-A3B's attention: 32 query heads over 4 key-value heads of 128.
ARENA_HEADS = (32, 4, 128)

#: The tables' entry that names no page, `u32::MAX`, as the programs' i32 read
#: of it.
NO_PAGE = -1


def _arena_planes(
    pages: int, page: int, cache: torch.dtype, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Key and value planes of `pages` pages viewed in one arena.

    A page of the arena holds a layer's keys then its values, beside another
    layer's, so the planes' page stride is four planes' pages. One stride of
    NaN lies before the first page: an entry of no page read as page -1 would
    land there and turn its query's output into NaN.
    """
    _, kv_heads, head_dim = ARENA_HEADS
    plane = page * kv_heads * head_dim
    stride = 4 * plane
    arena = torch.randn(
        stride * (pages + 1), device="cuda", generator=generator
    ).to(cache)
    arena[:stride] = float("nan")
    shape = (pages, page, kv_heads, head_dim)
    strides = (stride, kv_heads * head_dim, head_dim, 1)
    keys = arena.as_strided(shape, strides, stride)
    values = arena.as_strided(shape, strides, stride + plane)
    return keys, values


def _expected(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    table: list[int],
    seen: int,
) -> torch.Tensor:
    """One query token's attention over the first `seen` keys of a row whose
    table is `table`, a key whose entry names no page being none; zero when
    it sees no key.
    """  # noqa: D205
    q_heads, kv_heads, head_dim = ARENA_HEADS
    page = keys.shape[1]
    named = [p for p in range(seen) if table[p // page] != NO_PAGE]
    out = torch.zeros(q_heads, head_dim, device="cuda")
    if not named:
        return out
    blocks = [table[p // page] for p in named]
    slots = [p % page for p in named]
    k = keys[blocks, slots].float()
    v = values[blocks, slots].float()
    for head in range(q_heads):
        kv = head // (q_heads // kv_heads)
        scores = (k[:, kv] @ query[head].float()) / math.sqrt(head_dim)
        out[head] = torch.softmax(scores, 0) @ v[:, kv]
    return out


#: Rows of a step over the arena: each row's stated keys and the pages its
#: table names, the rest of its entries naming none. The second row states
#: keys past its named pages; the third is a padding row, which names none.
ARENA_ROWS = [(40, 3), (40, 1), (24, 0)]


@pytest.mark.parametrize("cache", [torch.float16, torch.bfloat16])
def test_a_prefill_over_arena_pages_attends_named_keys_alone(
    paged: ModuleType, cache: torch.dtype
) -> None:
    q_heads, kv_heads, head_dim = ARENA_HEADS
    page, queries = 16, 8
    generator = torch.Generator(device="cuda").manual_seed(11)
    max_pages = max(math.ceil(keys / page) for keys, _ in ARENA_ROWS)
    keys, values = _arena_planes(
        len(ARENA_ROWS) * max_pages, page, cache, generator
    )
    tables = [
        [r * max_pages + p if p < named else NO_PAGE for p in range(max_pages)]
        for r, (_, named) in enumerate(ARENA_ROWS)
    ]
    rows, tokens = len(ARENA_ROWS), len(ARENA_ROWS) * queries
    query = torch.randn(
        tokens, q_heads, head_dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    out = torch.full_like(query, float("nan"))

    group_pad = 1 << ((q_heads // kv_heads) - 1).bit_length()
    block_q = max(1, max(16, min(128, 16384 // head_dim)) // group_pad)
    paged._paged_attention_prefill_kernel[
        (triton_cdiv(tokens, block_q) + rows, kv_heads)
    ](
        out,
        query,
        keys,
        values,
        None,
        None,
        torch.tensor(tables, dtype=torch.int32, device="cuda"),
        torch.tensor(
            [k for k, _ in ARENA_ROWS], dtype=torch.int32, device="cuda"
        ),
        torch.arange(0, tokens + 1, queries, dtype=torch.int32, device="cuda"),
        torch.zeros(rows, dtype=torch.int32, device="cuda"),
        *query.stride(),
        *keys.stride(),
        *values.stride(),
        *out.stride(),
        max_pages,
        page,
        1.0 / math.sqrt(head_dim),
        tokens,
        1,
        tokens,
        rows,
        HEAD_DIM=head_dim,
        PAGE=page,
        GROUP=q_heads // kv_heads,
        QUANTIZED=False,
        OUT_BF16=True,
        BLOCK_Q=block_q,
        GROUP_PAD=group_pad,
        TILE=max(16, 8192 // head_dim),
        # BF16 queries take the tensor cores over a BF16 cache and the CUDA
        # cores over an FP16 one (`TENSOR_CORE_PAIRS`).
        TENSOR_CORES=cache == torch.bfloat16,
        F16_SCORES=False,
        WINDOW=0,
        num_warps=8,
        num_stages=2,
    )
    torch.cuda.synchronize()

    for row, (stated, _) in enumerate(ARENA_ROWS):
        for place in range(queries):
            token = row * queries + place
            # The row's queries are its last keys: query `place` sees the
            # keys up to its own.
            seen = stated - queries + place + 1
            expected = _expected(query[token], keys, values, tables[row], seen)
            torch.testing.assert_close(
                out[token].float(), expected, atol=3e-2, rtol=3e-2
            )


@pytest.mark.parametrize("cache", [torch.float16, torch.bfloat16])
def test_a_decode_over_arena_pages_attends_named_keys_alone(
    paged: ModuleType, cache: torch.dtype
) -> None:
    q_heads, kv_heads, head_dim = ARENA_HEADS
    page = 16
    generator = torch.Generator(device="cuda").manual_seed(13)
    max_pages = max(math.ceil(keys / page) for keys, _ in ARENA_ROWS)
    keys, values = _arena_planes(
        len(ARENA_ROWS) * max_pages, page, cache, generator
    )
    tables = [
        [r * max_pages + p if p < named else NO_PAGE for p in range(max_pages)]
        for r, (_, named) in enumerate(ARENA_ROWS)
    ]
    rows = len(ARENA_ROWS)
    query = torch.randn(
        rows, q_heads, head_dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    out = torch.full_like(query, float("nan"))

    paged._paged_attention_decode_kernel[(rows, q_heads)](
        out,
        query,
        keys,
        values,
        None,
        None,
        torch.tensor(tables, dtype=torch.int32, device="cuda"),
        torch.tensor(
            [k for k, _ in ARENA_ROWS], dtype=torch.int32, device="cuda"
        ),
        *query.stride(),
        *keys.stride(),
        *values.stride(),
        *out.stride(),
        max_pages,
        page,
        1.0 / math.sqrt(head_dim),
        HEAD_DIM=head_dim,
        PAGE=page,
        GROUP=q_heads // kv_heads,
        QUANTIZED=False,
        OUT_BF16=True,
        WINDOW=0,
        num_warps=4,
        num_stages=3,
    )
    torch.cuda.synchronize()

    for row, (stated, _) in enumerate(ARENA_ROWS):
        expected = _expected(query[row], keys, values, tables[row], stated)
        torch.testing.assert_close(
            out[row].float(), expected, atol=3e-2, rtol=3e-2
        )
