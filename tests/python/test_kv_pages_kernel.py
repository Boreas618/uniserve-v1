"""The cache writes and paged attention over pages of the device arena.

An appended context keeps one page per layer and block of ``page`` positions
in the device arena: the layer's keys of the block, then its values, each part
at a multiple of 256 bytes. A page lies at a multiple of its alignment, the
largest power of two dividing its bytes, and a table entry is its index at
that alignment. The kernels read and write the keys and values through views
of the arena, ``[pages, page, kv_heads, head_dim]`` at a page stride of the
alignment, the values' view starting at the keys' part of a page, and each
layer through its own table (``hlse::context::Pages``). These checks place
every layer's pages at scattered indices of one arena and hold

- ``kv_write`` and ``kv_write_scaled_cuda.cu`` to writing each token's row into
  its layer's page and no byte outside the rows they name;
- the paged attention programs, decode and prefill, to the attention of each
  query over its layer's keys and values read through the layer's table;
- ``_own_slots_kernel``, the base's check of slots a caller states itself, to
  keeping a token's slot only where its row's table gives its position that
  slot in a writable block.
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import os
import subprocess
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

#: A table entry that names no page.
NONE = 0xFFFFFFFF

#: Three key-value heads of 64 in pages of 16 positions: a BF16 page is 6 KiB
#: of keys and 6 KiB of values, 12 KiB aligned at 4 KiB, so its index steps by
#: three between two neighbouring pages and the views overlap.
KV_HEADS, HEAD_DIM, PAGE, LAYERS = 3, 64, 16, 2


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SOURCES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def paged() -> ModuleType:
    return _load("paged_attention")


@pytest.fixture(scope="module")
def write() -> ModuleType:
    return _load("kv_write")


@pytest.fixture(scope="module")
def write_scaled(tmp_path_factory):
    """The quantizing CUDA write compiled for the device and loaded."""
    driver = pytest.importorskip("cuda.bindings.driver")
    torch.zeros(1, device="cuda")
    major, minor = torch.cuda.get_device_capability()
    cubin = tmp_path_factory.mktemp("kv_pages") / "kv_write_scaled.cubin"
    nvcc = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc"
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            f"-arch={arch}",
            "-cubin",
            "-o",
            cubin,
            SOURCES / "kv_write_scaled_cuda.cu",
        ],
        check=True,
    )
    err, module = driver.cuModuleLoad(str(cubin).encode())
    assert err == driver.CUresult.CUDA_SUCCESS, err
    err, func = driver.cuModuleGetFunction(module, b"hlse_kv_write_scaled_f32")
    assert err == driver.CUresult.CUDA_SUCCESS, err
    try:
        yield driver, func
    finally:
        driver.cuModuleUnload(module)


def align_of(size: int) -> int:
    """The largest power of two dividing ``size``, at most 2 MiB."""
    return min(size & -size, 2 << 20)


class Arena:
    """An arena of ``count`` pages of one appended context's layout, its
    bytes a pattern no write produces, and the views the kernels read.
    """  # noqa: D205

    def __init__(self, count: int, dtype: torch.dtype) -> None:
        element = torch.tensor([], dtype=dtype).element_size()
        self.dtype = dtype
        self.part = PAGE * KV_HEADS * HEAD_DIM * element
        self.size = 2 * self.part
        self.align = align_of(self.size)
        self.bytes = torch.full(
            (count * self.size,), 0x7B, dtype=torch.uint8, device="cuda"
        )
        # The views hold every index a page may take whose page fits.
        indices = (self.bytes.numel() - self.size) // self.align + 1
        typed = self.bytes.view(dtype)
        shape = (indices, PAGE, KV_HEADS, HEAD_DIM)
        stride = (
            self.align // element,
            KV_HEADS * HEAD_DIM,
            HEAD_DIM,
            1,
        )
        self.keys = typed.as_strided(shape, stride, 0)
        self.values = typed.as_strided(shape, stride, self.part // element)

    def index(self, page: int) -> int:
        """The table entry of the arena's ``page``-th page of ``size``."""
        return page * self.size // self.align


def layer_tables(
    arena: Arena, rows: int, max_pages: int, seed: int
) -> list[list[list[int]]]:
    """Each layer's table of each row: distinct pages of the arena in a
    shuffled order, no layer's page another's, entries past the row's pages
    none (the last column of every row).
    """  # noqa: D205
    generator = torch.Generator().manual_seed(seed)
    count = LAYERS * rows * (max_pages - 1)
    order = torch.randperm(count, generator=generator).tolist()
    tables = []
    for layer in range(LAYERS):
        held = order[layer * rows * (max_pages - 1) :]
        tables.append(
            [
                [
                    arena.index(held[row * (max_pages - 1) + block])
                    for block in range(max_pages - 1)
                ]
                + [NONE]
                for row in range(rows)
            ]
        )
    return tables


def slots_of(
    tables: list[list[int]], lengths: list[int], counts: list[int]
) -> list[int]:
    """The cache slot of each token of rows that each write their last
    ``counts[r]`` positions up to ``lengths[r]``.
    """  # noqa: D205
    slots = []
    for row, (length, count) in enumerate(zip(lengths, counts)):
        for position in range(length - count, length):
            index = tables[row][position // PAGE]
            slots.append(index * PAGE + position % PAGE)
    return slots


def as_i32(values: list[int]) -> torch.Tensor:
    """An I32 device tensor of u32 ``values`` (a table entry)."""
    return (
        torch.tensor(values, dtype=torch.int64)
        .to(torch.uint32)
        .view(torch.int32)
        .cuda()
    )


def as_i64(values: list[int]) -> torch.Tensor:
    """An I64 device tensor of cache slot ``values``."""
    return torch.tensor(values, dtype=torch.int64, device="cuda")


def reference_rows(
    arena: Arena, slots: list[int], key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    """The arena's bytes after token ``t``'s key and value land at slot
    ``slots[t]``: the rows of the page at the slot's index.
    """  # noqa: D205
    expected = arena.bytes.clone()
    row = KV_HEADS * HEAD_DIM * key.element_size()
    for token, slot in enumerate(slots):
        start = slot // PAGE * arena.align + slot % PAGE * row
        expected[start : start + row] = key[token].reshape(-1).view(torch.uint8)
        start += arena.part
        expected[start : start + row] = (
            value[token].reshape(-1).view(torch.uint8)
        )
    return expected


def launch_write(
    write: ModuleType,
    arena: Arena,
    key: torch.Tensor,
    value: torch.Tensor,
    slots: torch.Tensor,
    flags: torch.Tensor,
    scales: torch.Tensor | None = None,
    unit_fp8: bool = False,
) -> None:
    tokens = key.shape[0]
    tile = 64
    scale_buf = (
        scales
        if scales is not None
        else torch.empty(1, dtype=torch.float32, device=key.device)
    )
    write._kv_write_kernel[(tokens, -(-KV_HEADS * HEAD_DIM // tile), 1)](
        key,
        value,
        arena.keys,
        arena.values,
        slots,
        flags,
        flags,
        scale_buf,
        scale_buf,
        tokens,
        key.stride(0),
        value.stride(0),
        PAGE,
        arena.keys.shape[0],
        arena.keys.stride(0),
        KV_HEADS,
        HEAD_DIM,
        TILE=tile,
        PDL=False,
        UNIT_FP8=unit_fp8,
    )


def test_each_layers_rows_land_in_its_own_pages_and_nowhere_else(
    write: ModuleType,
) -> None:
    arena = Arena(count=24, dtype=torch.bfloat16)
    rows, max_pages = 3, 4
    tables = layer_tables(arena, rows, max_pages, seed=1)
    # Row 0 writes a prompt chunk of 21 positions across two pages, row 1 one
    # decode token at position 47 (its third page), row 2 nothing.
    lengths, counts = [21, 48, 9], [21, 1, 0]
    tokens = sum(counts)
    generator = torch.Generator(device="cuda").manual_seed(3)
    flags = torch.zeros(arena.keys.shape[0], dtype=torch.uint8, device="cuda")

    for layer in range(LAYERS):
        key = torch.randn(
            tokens, KV_HEADS, HEAD_DIM, device="cuda", generator=generator
        ).to(torch.bfloat16)
        value = torch.randn(
            tokens, KV_HEADS, HEAD_DIM, device="cuda", generator=generator
        ).to(torch.bfloat16)
        slots = slots_of(tables[layer], lengths, counts)
        expected = reference_rows(arena, slots, key, value)

        launch_write(write, arena, key, value, as_i64(slots), flags)
        torch.cuda.synchronize()

        # Every byte is the reference's: the rows each token names in its
        # layer's page, and every other byte of the arena as it was.
        assert torch.equal(arena.bytes, expected)

    # A written page's flag is raised; no other.
    written = {
        slot // PAGE
        for layer in range(LAYERS)
        for slot in slots_of(tables[layer], lengths, counts)
    }
    assert set(flags.nonzero().flatten().tolist()) == written


def owned_slots(
    write: ModuleType,
    slots: list[int],
    tables: list[list[int]],
    writable: list[list[int]],
    coordinates: tuple[list[int], list[int], list[int]],
    page: int,
) -> list[int]:
    """The slots ``_own_slots_kernel`` keeps of the stated ``slots``, the
    rows placed by ``coordinates``: their offsets, lengths and queries.
    """  # noqa: D205
    offsets, lengths, queries = coordinates
    rows, width = len(tables), len(tables[0])

    def u32(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int64).to(torch.uint32).cuda()

    owned = as_i64([0] * len(slots))
    block = 4
    write._own_slots_kernel[(math.ceil(len(slots) / block),)](
        as_i64(slots),
        u32([entry for row in tables for entry in row]),
        u32([bit for row in writable for bit in row]),
        u32(offsets),
        u32(lengths),
        u32(queries),
        owned,
        len(slots),
        rows,
        width,
        page,
        rows.bit_length(),
        BLOCK=block,
    )
    return owned.cpu().tolist()


def test_a_stated_slot_is_kept_only_where_its_rows_table_gives_it(
    write: ModuleType,
) -> None:
    # Pages of four positions; row 0 may write its second block alone (its
    # first is shared), row 1 all three, row 2 its first; NONE is no page.
    tables = [[10, 11, NONE], [20, 21, 22], [30, NONE, NONE]]
    writable = [[0, 1, 0], [1, 1, 1], [1, 0, 0]]

    # A packed step: row 0 holds positions 4 and 5, row 1 positions 6 to 8,
    # row 2 position 0 and a padding token past its one query.
    packed = ([0, 2, 5, 7], [6, 9, 1], [2, 3, 1])
    stated = [44, 86, 86, 84, 88, 120, 121]
    assert owned_slots(write, stated, tables, writable, packed, 4) == [
        44,  # row 0's own slot of position 4
        -1,  # row 1's slot, stated for row 0's position 5
        86,  # row 1's own slot of position 6
        -1,  # the right block at another position's offset
        88,  # row 1's own slot of position 8, in its third block
        120,  # row 2's own slot of position 0
        -1,  # a padding token past row 2's queries
    ]

    # A drafter's chain step, one token a row at the position after its
    # lengths: row 0's position 0 lies in its shared block, row 1's position
    # 9 in its third block, row 2's position 12 past its table.
    chain = ([0, 1, 2, 3], [1, 10, 13], [1, 1, 1])
    assert owned_slots(write, [40, 89, 120], tables, writable, chain, 4) == [
        -1,
        89,
        -1,
    ]
    # A token that states no slot writes none.
    unstated = [-1] * 3
    assert owned_slots(write, unstated, tables, writable, chain, 4) == unstated


def test_a_quantized_write_scales_each_page_and_touches_no_other_byte(
    write_scaled,
) -> None:
    driver, func = write_scaled
    arena = Arena(count=12, dtype=torch.float8_e4m3fn)
    rows, max_pages = 2, 3
    tables = layer_tables(arena, rows, max_pages, seed=5)
    lengths, counts = [20, 5], [20, 5]
    tokens = sum(counts)
    generator = torch.Generator(device="cuda").manual_seed(9)
    indices = arena.keys.shape[0]
    flags = torch.zeros(indices, dtype=torch.uint8, device="cuda")
    scales = torch.zeros(indices, dtype=torch.float32, device="cuda")
    untouched = arena.bytes.clone()

    slots = slots_of(tables[0], lengths, counts)
    slots_t = as_i64(slots)
    source = torch.randn(
        tokens, KV_HEADS * HEAD_DIM, device="cuda", generator=generator
    )
    params = (
        (source.data_ptr(), ctypes.c_void_p),
        (0, ctypes.c_void_p),
        (0, ctypes.c_void_p),
        (0, ctypes.c_void_p),
        (slots_t.data_ptr(), ctypes.c_void_p),
        (scales.data_ptr(), ctypes.c_void_p),
        (0, ctypes.c_void_p),
        (arena.keys.data_ptr(), ctypes.c_void_p),
        (0, ctypes.c_void_p),
        (flags.data_ptr(), ctypes.c_void_p),
        (0, ctypes.c_void_p),
        (tokens, ctypes.c_int64),
        (source.stride(0), ctypes.c_int64),
        (0, ctypes.c_int64),
        (PAGE, ctypes.c_int32),
        (indices, ctypes.c_int64),
        (0, ctypes.c_int64),
        (arena.keys.stride(0), ctypes.c_int64),
        (0, ctypes.c_int64),
        (KV_HEADS * HEAD_DIM, ctypes.c_int32),
        (1, ctypes.c_int32),
        (0, ctypes.c_int32),
    )
    stream = torch.cuda.current_stream().cuda_stream
    (err,) = driver.cuLaunchKernel(
        func,
        tokens,
        1,
        1,
        256,
        1,
        1,
        0,
        stream,
        (
            tuple(value for value, _ in params),
            tuple(kind for _, kind in params),
        ),
        0,
    )
    assert err == driver.CUresult.CUDA_SUCCESS, err
    torch.cuda.synchronize()

    row = KV_HEADS * HEAD_DIM
    named = torch.zeros_like(arena.bytes, dtype=torch.bool)
    for token, slot in enumerate(slots):
        index, offset = slot // PAGE, slot % PAGE
        start = index * arena.align + offset * row
        named[start : start + row] = True
        # The row decodes to its source within E4M3's rounding at the page's
        # scale: half a unit of the last place, one part in sixteen.
        decoded = (
            arena.bytes[start : start + row].view(torch.float8_e4m3fn).float()
            * scales[index]
        )
        torch.testing.assert_close(
            decoded, source[token], atol=scales[index].item(), rtol=1 / 16
        )
    # No byte outside the named rows changed: not the values' part of a page,
    # nor another page, nor the rows of a page this launch did not write.
    assert torch.equal(arena.bytes[~named], untouched[~named])
    assert set(flags.nonzero().flatten().tolist()) == {
        slot // PAGE for slot in slots
    }


def fill(arena: Arena, seed: int) -> None:
    """Writes random keys and values into every page of the arena: an
    attention reads only the pages its table names.
    """  # noqa: D205
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for page in range(arena.bytes.numel() // arena.size):
        index = arena.index(page)
        for view in (arena.keys, arena.values):
            view[index] = torch.randn(
                PAGE, KV_HEADS, HEAD_DIM, device="cuda", generator=generator
            ).to(arena.dtype)


def reference_attention(
    arena: Arena,
    table: list[int],
    query: torch.Tensor,
    position: int,
    scale: float,
    group: int,
) -> torch.Tensor:
    """The attention of ``query`` (``[q_heads, head_dim]``) at ``position``
    over the keys and values the row's ``table`` names.
    """  # noqa: D205
    pages = [index for index in table if index != NONE]
    keys = torch.cat([arena.keys[index] for index in pages]).float()
    values = torch.cat([arena.values[index] for index in pages]).float()
    out = []
    for head in range(query.shape[0]):
        kv = head // group
        scores = (keys[: position + 1, kv] @ query[head].float()) * scale
        out.append(torch.softmax(scores, 0) @ values[: position + 1, kv])
    return torch.stack(out)


def test_each_layer_attends_through_its_own_table_in_decode_and_prefill(
    paged: ModuleType,
) -> None:
    q_heads = 2 * KV_HEADS
    group = q_heads // KV_HEADS
    rows, max_pages = 3, 4
    arena = Arena(count=2 * LAYERS * rows * max_pages, dtype=torch.bfloat16)
    fill(arena, seed=11)
    tables = layer_tables(arena, rows, max_pages, seed=13)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    generator = torch.Generator(device="cuda").manual_seed(17)
    lengths = [37, 16, 48]
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")

    for layer in range(LAYERS):
        table = as_i32(sum(tables[layer], [])).reshape(rows, max_pages)

        # Decode: one query a row at its last position.
        query = torch.randn(
            rows, q_heads, HEAD_DIM, device="cuda", generator=generator
        ).to(torch.bfloat16)
        out = torch.full_like(query, float("nan"))
        paged._paged_attention_decode_kernel[(rows, q_heads)](
            out,
            query,
            arena.keys,
            arena.values,
            None,
            None,
            table,
            seq_lens,
            *query.stride(),
            *arena.keys.stride(),
            *arena.values.stride(),
            *out.stride(),
            max_pages,
            PAGE,
            scale,
            HEAD_DIM=HEAD_DIM,
            PAGE=PAGE,
            GROUP=group,
            QUANTIZED=False,
            OUT_BF16=True,
            WINDOW=0,
        )
        torch.cuda.synchronize()
        for row, length in enumerate(lengths):
            expected = reference_attention(
                arena, tables[layer][row], query[row], length - 1, scale, group
            )
            torch.testing.assert_close(
                out[row].float(), expected, atol=3e-2, rtol=3e-2
            )

        # Prefill: each row's last five positions, packed.
        count = 5
        tokens = rows * count
        query = torch.randn(
            tokens, q_heads, HEAD_DIM, device="cuda", generator=generator
        ).to(torch.bfloat16)
        out = torch.full_like(query, float("nan"))
        offsets = torch.tensor(
            [row * count for row in range(rows + 1)],
            dtype=torch.int32,
            device="cuda",
        )
        queries = torch.full((rows,), count, dtype=torch.int32, device="cuda")
        group_pad = 1 << (group - 1).bit_length()
        tile_rows = max(16, min(128, 16384 // HEAD_DIM))
        block_q = max(1, tile_rows // group_pad)
        tile = max(16, 8192 // HEAD_DIM)
        grid = (-(-tokens // block_q) + rows, KV_HEADS)
        paged._paged_attention_prefill_kernel[grid](
            out,
            query,
            arena.keys,
            arena.values,
            None,
            None,
            table,
            seq_lens,
            offsets,
            queries,
            *query.stride(),
            *arena.keys.stride(),
            *arena.values.stride(),
            *out.stride(),
            max_pages,
            PAGE,
            scale,
            tokens,
            1,
            tokens,
            rows,
            HEAD_DIM=HEAD_DIM,
            PAGE=PAGE,
            GROUP=group,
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
        for row, length in enumerate(lengths):
            for place in range(count):
                position = length - count + place
                expected = reference_attention(
                    arena,
                    tables[layer][row],
                    query[row * count + place],
                    position,
                    scale,
                    group,
                )
                torch.testing.assert_close(
                    out[row * count + place].float(),
                    expected,
                    atol=3e-2,
                    rtol=3e-2,
                )


@pytest.fixture(scope="module")
def indexed() -> ModuleType:
    return _load("indexed_attention")


@pytest.fixture(scope="module")
def indexed_scaled() -> ModuleType:
    return _load("indexed_attention_scaled")


@pytest.fixture(scope="module")
def index_scores() -> ModuleType:
    return _load("index_scores")


def test_indexed_attention_reads_selected_positions_through_the_layers_table(
    indexed: ModuleType,
) -> None:
    """Each named position's row of a BF16 cache, through the row's table,
    attended, each normalized probability rounded into BF16 before it
    multiplies its value.
    """  # noqa: D205
    heads = 2 * KV_HEADS
    rows, max_pages = 2, 4
    arena = Arena(count=2 * LAYERS * rows * max_pages, dtype=torch.bfloat16)
    fill(arena, seed=19)
    tables = layer_tables(arena, rows, max_pages, seed=23)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    generator = torch.Generator(device="cuda").manual_seed(29)
    # Token 0 of row 0 selects positions 3, 40 and 17; token 1 of row 1
    # positions 0 and 33, and a column naming none.
    selection = [[3, 40, 17], [0, 33, -1]]
    token_rows = [0, 1]

    for layer in range(LAYERS):
        table = as_i32(sum(tables[layer], [])).reshape(rows, max_pages)
        query = torch.randn(
            2, heads, HEAD_DIM, device="cuda", generator=generator
        ).to(torch.bfloat16)
        out = torch.full_like(query, float("nan"))
        indexed._indexed_attention_kernel[(heads, 2, 1)](
            query,
            arena.keys,
            arena.values,
            table,
            torch.tensor(token_rows, dtype=torch.int32, device="cuda"),
            torch.tensor(selection, dtype=torch.int32, device="cuda"),
            out,
            max_pages,
            3,
            arena.keys.stride(0),
            scale,
            HEADS=heads,
            KV_HEADS=KV_HEADS,
            HEAD_DIM=HEAD_DIM,
            DIM_PAD=HEAD_DIM,
            PAGE=PAGE,
            BLOCK_N=16,
        )
        torch.cuda.synchronize()

        for token, (row, chosen) in enumerate(zip(token_rows, selection)):
            positions = [p for p in chosen if p >= 0]
            pages = [tables[layer][row][p // PAGE] for p in positions]
            keys = torch.stack(
                [arena.keys[i, p % PAGE] for i, p in zip(pages, positions)]
            ).float()
            values = torch.stack(
                [arena.values[i, p % PAGE] for i, p in zip(pages, positions)]
            ).float()
            for head in range(heads):
                kv = head // (heads // KV_HEADS)
                scores = (keys[:, kv] @ query[token, head].float()) * scale
                weights = torch.softmax(scores, 0).to(torch.bfloat16).float()
                expected = weights @ values[:, kv]
                torch.testing.assert_close(
                    out[token, head].float(), expected, atol=3e-2, rtol=3e-2
                )


def test_indexed_attention_reads_an_e4m3_cache_through_its_page_scales(
    indexed_scaled: ModuleType,
) -> None:
    """Each named position's row of an E4M3 cache, its codes times its page's
    key scale and value scale, through the row's table, attended by every
    query head of its key/value head. The tiles of sixteen entries put token
    0's positions in two tiles, so the online softmax rescales across them.
    """  # noqa: D205
    heads = 2 * KV_HEADS
    rows, max_pages = 2, 5
    arena = Arena(
        count=2 * LAYERS * rows * max_pages, dtype=torch.float8_e4m3fn
    )
    fill(arena, seed=19)
    pages_of_view = arena.keys.shape[0]
    key_scales = 0.5 + torch.rand(pages_of_view, device="cuda")
    value_scales = 0.5 + torch.rand(pages_of_view, device="cuda")
    tables = layer_tables(arena, rows, max_pages, seed=23)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    generator = torch.Generator(device="cuda").manual_seed(29)
    # Token 0 of row 0 selects positions 3, 40, 17 and 5, then 50 and 8 in its
    # second tile; token 1 of row 1 positions 0 and 33, and columns naming
    # none.
    selection = [
        [3, 40, 17, 5] + [-1] * 12 + [50, 8],
        [0, 33] + [-1] * 16,
    ]
    token_rows = [0, 1]

    for layer in range(LAYERS):
        table = as_i32(sum(tables[layer], [])).reshape(rows, max_pages)
        query = torch.randn(
            2, heads, HEAD_DIM, device="cuda", generator=generator
        ).to(torch.bfloat16)
        out = torch.full_like(query, float("nan"))
        indexed_scaled._indexed_attention_scaled_kernel[(KV_HEADS, 2, 1)](
            query,
            arena.keys,
            arena.values,
            key_scales,
            value_scales,
            table,
            torch.tensor(token_rows, dtype=torch.int32, device="cuda"),
            torch.tensor(selection, dtype=torch.int32, device="cuda"),
            out,
            max_pages,
            18,
            arena.keys.stride(0),
            scale,
            HEADS=heads,
            KV_HEADS=KV_HEADS,
            HEAD_DIM=HEAD_DIM,
            DIM_PAD=HEAD_DIM,
            BLOCK_M=16,
            PAGE=PAGE,
            BLOCK_N=16,
            STAGES=2,
        )
        torch.cuda.synchronize()

        for token, (row, chosen) in enumerate(zip(token_rows, selection)):
            positions = [p for p in chosen if p >= 0]
            pages = [tables[layer][row][p // PAGE] for p in positions]
            index = torch.tensor(pages, device="cuda")
            keys = (
                torch.stack(
                    [arena.keys[i, p % PAGE] for i, p in zip(pages, positions)]
                ).float()
                * key_scales[index][:, None, None]
            )
            values = (
                torch.stack(
                    [
                        arena.values[i, p % PAGE]
                        for i, p in zip(pages, positions)
                    ]
                ).float()
                * value_scales[index][:, None, None]
            )
            for head in range(heads):
                kv = head // (heads // KV_HEADS)
                scores = (keys[:, kv] @ query[token, head].float()) * scale
                expected = torch.softmax(scores, 0) @ values[:, kv]
                torch.testing.assert_close(
                    out[token, head].float(), expected, atol=3e-2, rtol=3e-2
                )


@pytest.mark.parametrize(
    "token_rows, visible",
    [([0, 1], [7, 3]), ([0, 0, 0], [7, 5, 2])],
    ids=["two-requests", "one-request"],
)
def test_index_scores_read_each_group_through_the_layers_table(
    index_scores: ModuleType, token_rows: list[int], visible: list[int]
) -> None:
    """Each token's visible groups scored through its row's table, ``-inf``
    past them: tokens of two requests in one tile, each against its own keys,
    and tokens of one request, which share each load of the keys.
    """  # noqa: D205
    # Index keys of 64 elements, four groups a page (a ratio of four
    # positions), kept in pages of 1 KiB of their own field beside 1 KiB of
    # another field: the keys' view steps 2 KiB between two pages.
    width, groups, heads, max_pages = 64, 4, 2, 3
    element = 2
    page_bytes = groups * width * element
    count = 8
    arena = torch.randn(count * 2 * page_bytes // element, device="cuda").to(
        torch.bfloat16
    )
    keys = arena.as_strided(
        (count * 2 - 1, groups, width), (page_bytes // element, width, 1), 0
    )
    # Pages at indices 2·k (a page of both fields is 2 KiB, aligned at 2 KiB,
    # the keys' index counting 1 KiB): row 0 holds pages 6, 2; row 1 page 10.
    table = as_i32([6, 2, NONE, 10, NONE, NONE]).reshape(2, max_pages)
    tokens = len(token_rows)
    query = torch.randn(tokens, heads, width, device="cuda").to(torch.bfloat16)
    columns = max_pages * groups
    out = torch.full((tokens, columns), float("nan"), device="cuda")
    # Tiles of eight tokens of two heads: one tile holds every token.
    index_scores._index_scores_kernel[(1, 1, 1)](
        query,
        keys,
        table,
        torch.tensor(token_rows, dtype=torch.int32, device="cuda"),
        torch.tensor(visible, dtype=torch.int32, device="cuda"),
        out,
        tokens,
        max_pages,
        keys.stride(0),
        HEADS=heads,
        HEADS_PAD=heads,
        WIDTH=width,
        WIDTH_PAD=width,
        GROUPS=groups,
        TOKENS=8,
        BLOCK=16,
        IEEE=False,
    )
    torch.cuda.synchronize()

    rows = [[6, 2], [10]]
    for token, (row, seen) in enumerate(zip(token_rows, visible)):
        for g in range(columns):
            if g >= seen:
                assert out[token, g].item() == float("-inf")
                continue
            key = keys[rows[row][g // groups], g % groups].float()
            expected = torch.relu(query[token].float() @ key).sum()
            torch.testing.assert_close(
                out[token, g], expected, atol=1e-3, rtol=1e-3
            )


@pytest.fixture(scope="module")
def rows_module() -> ModuleType:
    path = SOURCES.parent / "sequence" / "rows" / "rows.py"
    spec = importlib.util.spec_from_file_location("rows", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_index_put_places_rows_by_block_and_group_in_a_strided_view(
    rows_module: ModuleType,
) -> None:
    # Index keys of 64 elements, four groups a block, kept in pages of 2 KiB
    # beside another field: the keys' view steps 1 KiB (its alignment) per
    # index, and row `r` is group `r % 4` of block `r // 4`. Tokens write
    # rows 4·6 + 1, 4·2 + 3 and 4·10 + 0; a token of index −1 writes nothing.
    width, groups = 64, 4
    arena = torch.zeros(16 * 1024, dtype=torch.bfloat16, device="cuda")
    keys = arena.as_strided((31, groups, width), (512, width, 1), 0)
    at = [6 * groups + 1, 2 * groups + 3, -1, 10 * groups]
    source = torch.randn(len(at), width, device="cuda").to(torch.bfloat16)
    expected = arena.clone()
    view = expected.as_strided((31, groups, width), (512, width, 1), 0)
    for row, index in enumerate(at):
        if index >= 0:
            view[index // groups, index % groups] = source[row]

    rows_module._rows_kernel[(len(at), 1, 1)](
        source,
        keys,
        torch.tensor(at, dtype=torch.int64, device="cuda"),
        len(at),
        width,
        width,
        groups,
        keys.stride(0),
        keys.stride(1),
        COLUMNS=width,
        REPLACE=True,
        BLOCK=width,
        PDL=False,
        SKIP=True,
    )
    torch.cuda.synchronize()

    assert torch.equal(arena, expected)


def test_unit_fp8_write_clamps_sets_unit_scales_and_matches_triton_read(
    write: ModuleType,
    paged: ModuleType,
) -> None:
    arena = Arena(count=12, dtype=torch.float8_e4m3fn)
    rows, max_pages = 2, 3
    tables = layer_tables(arena, rows, max_pages, seed=11)
    lengths, counts = [20, 5], [20, 5]
    tokens = sum(counts)
    generator = torch.Generator(device="cuda").manual_seed(13)
    key = (
        torch.randn(
            tokens, KV_HEADS, HEAD_DIM, device="cuda", generator=generator
        )
        * 2.0
    ).to(torch.bfloat16)
    value = (
        torch.randn(
            tokens, KV_HEADS, HEAD_DIM, device="cuda", generator=generator
        )
        * 2.0
    ).to(torch.bfloat16)
    # Out-of-range magnitudes must clamp to [-448, 448] without NaNs.
    key[0, 0, 0] = 600.0
    value[0, 0, 1] = -700.0

    slots = slots_of(tables[0], lengths, counts)
    flags = torch.zeros(arena.keys.shape[0], dtype=torch.uint8, device="cuda")
    key_scales = torch.zeros(
        arena.keys.shape[0], dtype=torch.float32, device="cuda"
    )
    val_scales = torch.zeros(
        arena.keys.shape[0], dtype=torch.float32, device="cuda"
    )
    tile = 64
    write._kv_write_kernel[(tokens, -(-KV_HEADS * HEAD_DIM // tile), 1)](
        key,
        value,
        arena.keys,
        arena.values,
        as_i64(slots),
        flags,
        flags,
        key_scales,
        val_scales,
        tokens,
        key.stride(0),
        value.stride(0),
        PAGE,
        arena.keys.shape[0],
        arena.keys.stride(0),
        KV_HEADS,
        HEAD_DIM,
        TILE=tile,
        PDL=False,
        UNIT_FP8=True,
    )
    torch.cuda.synchronize()

    written_pages = {slot // PAGE for slot in slots}
    assert set(flags.nonzero().flatten().tolist()) == written_pages
    for page_idx in written_pages:
        assert key_scales[page_idx].item() == 1.0
        assert val_scales[page_idx].item() == 1.0

    expected_k = key.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    expected_v = value.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    for t, slot in enumerate(slots):
        p, off = slot // PAGE, slot % PAGE
        assert torch.equal(
            arena.keys[p, off].view(torch.uint8),
            expected_k[t].view(torch.uint8),
        )
        assert torch.equal(
            arena.values[p, off].view(torch.uint8),
            expected_v[t].view(torch.uint8),
        )

    q_heads = KV_HEADS * 2
    query = torch.randn(
        rows, q_heads, HEAD_DIM, device="cuda", generator=generator
    ).to(torch.bfloat16)
    out = torch.empty_like(query)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    paged._paged_attention_decode_kernel[(rows, q_heads)](
        out,
        query,
        arena.keys,
        arena.values,
        key_scales,
        val_scales,
        as_i32([e for row in tables[0] for e in row]).reshape(rows, max_pages),
        as_i32(lengths),
        query.stride(0),
        query.stride(1),
        query.stride(2),
        arena.keys.stride(0),
        arena.keys.stride(1),
        arena.keys.stride(2),
        arena.keys.stride(3),
        arena.values.stride(0),
        arena.values.stride(1),
        arena.values.stride(2),
        arena.values.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        max_pages,
        PAGE,
        scale,
        HEAD_DIM=HEAD_DIM,
        PAGE=PAGE,
        GROUP=q_heads // KV_HEADS,
        QUANTIZED=True,
        OUT_BF16=True,
        WINDOW=0,
        num_warps=4,
        num_stages=3,
    )
    torch.cuda.synchronize()
    offset = 0
    for r, length in enumerate(lengths):
        k_ref = expected_k[offset : offset + length].float()
        v_ref = expected_v[offset : offset + length].float()
        offset += length
        for h in range(q_heads):
            kv_h = h // (q_heads // KV_HEADS)
            scores = (query[r, h].float() @ k_ref[:, kv_h].T) * scale
            probs = torch.softmax(scores, dim=-1)
            ref = (probs @ v_ref[:, kv_h]).to(torch.bfloat16)
            torch.testing.assert_close(out[r, h], ref, atol=2e-2, rtol=2e-2)
