"""Sliding-window paged attention of the built-in kernel package on a GPU.

A sliding-window layer (``paged_attention``'s ``window``) shows a query at
position ``p`` the keys ``p - window + 1 .. p`` of its row, its own included,
as Hugging Face's sliding mask and vLLM's ``per_layer_sliding_window`` do. The
context of such a layer releases the blocks that lie wholly before the window
of every later query, and their table entries name no page (``u32::MAX``, read
as -1). These checks launch the package's Triton programs
(``kernels/attention/paged_attention.py``) as its kernel does, with the window
a compile-time count, and hold every query's output to a dense softmax over the
keys the sliding mask leaves it:

- a packed prefill of rows that start at position zero, continue an earlier
  chunk, or run past the window;
- a verification of drafts, a step of one stride whose rows place their
  queries at the end of their keys and whose span's other tokens are zero;
- a decode, one query a row at its last position;

at windows smaller than a page, of exactly a page, across page boundaries and
of Ergo's 512 positions, over pages of 16 and 64 positions, for a BF16 cache
(tensor cores), an FP16 cache read by BF16 queries (CUDA cores, one key at a
time) and an E4M3 cache with one scale per page. The planes are views of one
arena whose stride before the first page holds NaN, so a program that
dereferenced a released block's entry would turn its query's output into NaN.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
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

#: Two tensor-parallel ranks' worth of Ergo's attention: sixteen query heads
#: over two key-value heads of 128, a group of eight.
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 128
GROUP = Q_HEADS // KV_HEADS
SCALE = 1.0 / math.sqrt(HEAD_DIM)

#: The tables' entry of a released block, `u32::MAX` as the programs' i32.
NO_PAGE = -1

#: The largest finite E4M3 value, which a page's scale maps its largest
#: magnitude to.
E4M3_MAX = 448.0

#: Windows below a page, of a page, across page boundaries, and Ergo's.
WINDOWS = [8, 16, 40, 512]

#: The caches the programs read: BF16 and E4M3 on the tensor cores, FP16 (not
#: the BF16 queries' type) on the CUDA cores.
CACHES = ["bf16", "f16", "e4m3"]

#: Each cache's element type as `ops::abi` names it, which selects the
#: prefill program's products (`prefill_products`).
PLANE_NAMES = {"bf16": "bf16", "f16": "f16", "e4m3": "f8e4m3"}

#: Packed prefill rows, `(keys, queries)`: a prompt from position zero, a
#: chunk continuing one, a long row whose earliest queries already lose their
#: first keys at the largest window, and a single query.
PREFILL_ROWS = [(70, 70), (90, 20), (600, 40), (33, 1)]

#: A verification of three drafts: four tokens a row's span, rows of every
#: count a verification holds, the last of which the step holds no token of.
SPAN = 4
VERIFY_ROWS = [(600, 4), (90, 2), (17, 1), (0, 0)]

#: Decode rows' keys: long, short, a lone key, and a padding row of none.
DECODE_LENGTHS = [600, 90, 17, 1, 0]


@pytest.fixture(scope="module")
def paged() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "paged_attention", SOURCES / "paged_attention.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class Cache:
    """One layer's planes over an arena and what they decode to."""

    keys: torch.Tensor
    values: torch.Tensor
    #: `[pages]` F32 scales of an E4M3 cache, None for a dense one.
    key_scales: torch.Tensor | None
    value_scales: torch.Tensor | None
    #: The planes' values as the programs decode them, `[pages, page, kv,
    #: dim]` FP32.
    decoded_keys: torch.Tensor
    decoded_values: torch.Tensor


def _arena(
    values: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """`values`' keys and values `[2, pages, page, kv, dim]` stored as views of
    one arena, each page a layer's keys then its values, after one page stride
    of NaN: an entry of no page read as page -1 lands there.
    """  # noqa: D205
    _, pages, page, kv_heads, head_dim = values.shape
    plane = page * kv_heads * head_dim
    stride = 2 * plane
    arena = torch.empty(stride * (pages + 1), device="cuda", dtype=dtype)
    arena[:stride] = float("nan")
    shape = (pages, page, kv_heads, head_dim)
    strides = (stride, kv_heads * head_dim, head_dim, 1)
    keys = arena.as_strided(shape, strides, stride)
    vals = arena.as_strided(shape, strides, stride + plane)
    keys.copy_(values[0])
    vals.copy_(values[1])
    return keys, vals


def _cache(kind: str, pages: int, page: int, seed: int) -> Cache:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    raw = torch.randn(
        2, pages, page, KV_HEADS, HEAD_DIM, device="cuda", generator=generator
    )
    if kind == "e4m3":
        # One scale a page and plane: its largest magnitude maps to E4M3's.
        scales = raw.abs().amax(dim=(2, 3, 4)) / E4M3_MAX
        stored = (raw / scales[:, :, None, None, None]).to(torch.float8_e4m3fn)
        decoded = stored.float() * scales[:, :, None, None, None]
        keys, values = _arena(stored, torch.float8_e4m3fn)
        return Cache(
            keys,
            values,
            scales[0].contiguous(),
            scales[1].contiguous(),
            decoded[0],
            decoded[1],
        )
    dtype = torch.bfloat16 if kind == "bf16" else torch.float16
    stored = raw.to(dtype)
    keys, values = _arena(stored, dtype)
    return Cache(keys, values, None, None, stored[0].float(), stored[1].float())


def _tables(
    rows: list[tuple[int, int]], page: int, window: int
) -> tuple[list[list[int]], int]:
    """Each row's table over its own pages, `row · width + block`, with the
    blocks wholly before its earliest query's window released, and the
    tables' width.
    """  # noqa: D205
    width = max(1, max(math.ceil(keys / page) for keys, _ in rows))
    tables = []
    for row, (keys, queries) in enumerate(rows):
        earliest = max(0, keys - queries - window + 1)
        tables.append(
            [
                NO_PAGE
                if (block + 1) * page <= earliest
                else row * width + block
                for block in range(width)
            ]
        )
    return tables, width


def _expected(
    cache: Cache,
    table: list[int],
    query: torch.Tensor,
    positions: list[int],
    window: int,
) -> torch.Tensor:
    """The attention of `query` `[n, q_heads, dim]`, whose tokens sit at
    `positions`, over the keys `p - window + 1 .. p` of a row whose table is
    `table`; zero for a query that sees none.
    """  # noqa: D205
    page = cache.keys.shape[1]
    count = max(positions) + 1
    keys = torch.arange(count)
    blocks = torch.tensor(table)[keys // page]
    named = (blocks >= 0).cuda()
    pages = blocks.clamp(min=0).cuda()
    slots = (keys % page).cuda()
    k = cache.decoded_keys[pages, slots].repeat_interleave(GROUP, dim=1)
    v = cache.decoded_values[pages, slots].repeat_interleave(GROUP, dim=1)

    own = torch.tensor(positions, device="cuda")[:, None]
    seen = keys.cuda()[None, :]
    visible = (seen <= own) & (seen > own - window) & named[None, :]
    scores = torch.einsum("nhd,khd->nhk", query.float(), k) * SCALE
    scores = scores.masked_fill(~visible[:, None, :], float("-inf"))
    weights = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    return torch.einsum("nhk,khd->nhd", weights, v)


def _constants(kind: str, page: int, window: int) -> dict:
    return {
        "HEAD_DIM": HEAD_DIM,
        "PAGE": page,
        "GROUP": GROUP,
        "QUANTIZED": kind == "e4m3",
        "OUT_BF16": True,
        "WINDOW": window,
    }


def _prefill(
    paged: ModuleType,
    kind: str,
    cache: Cache,
    tables: list[list[int]],
    lengths: list[int],
    query: torch.Tensor,
    offsets: list[int],
    queries: list[int],
    span: int,
    window: int,
) -> torch.Tensor:
    """The prefill program over `query`, packed by `offsets` (`span` zero) or
    laid one row a `span` with `queries` each, as the package launches it.
    """  # noqa: D205
    page = cache.keys.shape[1]
    rows, width = len(tables), len(tables[0])
    tokens = query.shape[0]
    out = torch.full_like(query, float("nan"))
    tiles = paged.prefill_tiles(Q_HEADS, KV_HEADS, HEAD_DIM)
    grid = (-(-tokens // tiles["BLOCK_Q"]) + rows, KV_HEADS)

    def cuda(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    paged._paged_attention_prefill_kernel[grid](
        out,
        query,
        cache.keys,
        cache.values,
        cache.key_scales,
        cache.value_scales,
        cuda(sum(tables, [])),
        cuda(lengths),
        cuda(offsets),
        cuda(queries),
        *query.stride(),
        *cache.keys.stride(),
        *cache.values.stride(),
        *out.stride(),
        width,
        page,
        SCALE,
        tokens if span == 0 else span,
        1 if span == 0 else 0,
        tokens,
        rows,
        **_constants(kind, page, window),
        **tiles,
        **paged.prefill_products("bf16", PLANE_NAMES[kind]),
        num_warps=8,
        num_stages=2,
    )
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("kind", CACHES)
def test_a_packed_prefill_attends_each_querys_window(
    paged: ModuleType, kind: str, page: int, window: int
) -> None:
    tables, width = _tables(PREFILL_ROWS, page, window)
    cache = _cache(kind, len(PREFILL_ROWS) * width, page, seed=window + page)
    offsets = [0]
    for _, queries in PREFILL_ROWS:
        offsets.append(offsets[-1] + queries)
    generator = torch.Generator(device="cuda").manual_seed(3)
    query = torch.randn(
        offsets[-1], Q_HEADS, HEAD_DIM, device="cuda", generator=generator
    ).to(torch.bfloat16)

    out = _prefill(
        paged,
        kind,
        cache,
        tables,
        [keys for keys, _ in PREFILL_ROWS],
        query,
        offsets,
        [0] * len(PREFILL_ROWS),
        0,
        window,
    )

    for row, (keys, queries) in enumerate(PREFILL_ROWS):
        first = offsets[row]
        positions = list(range(keys - queries, keys))
        expected = _expected(
            cache,
            tables[row],
            query[first : first + queries],
            positions,
            window,
        )
        torch.testing.assert_close(
            out[first : first + queries].float(), expected, atol=3e-2, rtol=3e-2
        )


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("kind", CACHES)
def test_a_verification_attends_each_drafts_window_at_its_real_position(
    paged: ModuleType, kind: str, page: int, window: int
) -> None:
    tables, width = _tables(VERIFY_ROWS, page, window)
    cache = _cache(kind, len(VERIFY_ROWS) * width, page, seed=window + 2 * page)
    rows = len(VERIFY_ROWS)
    generator = torch.Generator(device="cuda").manual_seed(4)
    query = torch.randn(
        rows * SPAN, Q_HEADS, HEAD_DIM, device="cuda", generator=generator
    ).to(torch.bfloat16)

    out = _prefill(
        paged,
        kind,
        cache,
        tables,
        [keys for keys, _ in VERIFY_ROWS],
        query,
        [row * SPAN for row in range(rows + 1)],
        [queries for _, queries in VERIFY_ROWS],
        SPAN,
        window,
    )

    for row, (keys, queries) in enumerate(VERIFY_ROWS):
        first = row * SPAN
        if queries:
            positions = list(range(keys - queries, keys))
            expected = _expected(
                cache,
                tables[row],
                query[first : first + queries],
                positions,
                window,
            )
            torch.testing.assert_close(
                out[first : first + queries].float(),
                expected,
                atol=3e-2,
                rtol=3e-2,
            )
        # The span's tokens past the row's queries are no row's: zero.
        assert torch.count_nonzero(out[first + queries : first + SPAN]) == 0


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("kind", CACHES)
def test_a_decode_attends_its_querys_window(
    paged: ModuleType, kind: str, page: int, window: int
) -> None:
    rows = [(keys, 1) for keys in DECODE_LENGTHS]
    tables, width = _tables(rows, page, window)
    cache = _cache(kind, len(rows) * width, page, seed=window + 3 * page)
    generator = torch.Generator(device="cuda").manual_seed(6)
    query = torch.randn(
        len(rows), Q_HEADS, HEAD_DIM, device="cuda", generator=generator
    ).to(torch.bfloat16)
    out = torch.full_like(query, float("nan"))

    warps = 8 if page * HEAD_DIM >= 8192 else 4
    paged._paged_attention_decode_kernel[(len(rows), Q_HEADS)](
        out,
        query,
        cache.keys,
        cache.values,
        cache.key_scales,
        cache.value_scales,
        torch.tensor(sum(tables, []), dtype=torch.int32, device="cuda"),
        torch.tensor(DECODE_LENGTHS, dtype=torch.int32, device="cuda"),
        *query.stride(),
        *cache.keys.stride(),
        *cache.values.stride(),
        *out.stride(),
        width,
        page,
        SCALE,
        **_constants(kind, page, window),
        num_warps=warps,
        num_stages=3,
    )
    torch.cuda.synchronize()

    for row, keys in enumerate(DECODE_LENGTHS):
        if keys == 0:
            # A padding row of no keys writes the inert zero.
            assert torch.count_nonzero(out[row]) == 0
            continue
        expected = _expected(
            cache, tables[row], query[row : row + 1], [keys - 1], window
        )
        torch.testing.assert_close(
            out[row : row + 1].float(), expected, atol=3e-2, rtol=3e-2
        )
