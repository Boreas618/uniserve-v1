"""DeepSeek-V4.1's programs over planes that are fields of arena pages.

The model's context keeps its planes as the fields of one layer, so a page of
the device arena holds every plane of a block, and a plane is a view
``[pages, PAGE, width]`` whose pages lie at the stride of the page's
alignment rather than ``PAGE · width`` apart. These checks run each program
twice over the same logical rows: once over planes laid out as contiguous
``[pages, PAGE, width]`` tensors (``page_stride = PAGE · width``), once over
views of an arena whose pages hold every plane of a block at scattered indices
and whose other bytes hold noise. A program that addresses its rows through
the page stride computes the same result in both, bit for bit, and writes no
byte of the arena outside the rows it names.
"""

from __future__ import annotations

import importlib.util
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

#: The model's kernel source.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "models"
    / "deepseek-v41"
    / "kernels"
    / "deepseek_v41.py"
)

#: Positions of a page, BF16 elements of a plane's row, and of a mark.
PAGE, WIDTH, MARK = 64, 1216, 16


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    spec = importlib.util.spec_from_file_location("deepseek_v41", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite_bytes(count: int, seed: int) -> torch.Tensor:
    """Random bytes below ``0x38``.

    They are finite and small read as any of the planes' types (E4M3 codes,
    E8M0 scales, BF16, FP32).
    """
    generator = torch.Generator().manual_seed(seed)
    values = torch.randint(0, 0x38, (count,), generator=generator)
    return values.to(torch.uint8).cuda()


@dataclass
class Planes:
    """Logical pages of ``count`` planes, in two layouts.

    ``logical`` names the pages a request's table holds, in table order.
    ``contiguous[p]`` is plane ``p`` as a ``[pages, PAGE, WIDTH]`` tensor
    whose logical page ``j`` lies at index ``j`` (its table entry);
    ``views[p]`` is plane ``p`` as a view of ``arena``, logical page ``j`` at
    ``indices[j]``.
    """

    contiguous: list[torch.Tensor]
    arena: torch.Tensor
    views: list[torch.Tensor]
    indices: list[int]

    @classmethod
    def build(cls, count: int, pages: int, seed: int) -> Planes:
        rows = PAGE * WIDTH
        contiguous = [
            finite_bytes(2 * pages * rows, seed + p)
            .view(torch.bfloat16)
            .reshape(pages, PAGE, WIDTH)
            for p in range(count)
        ]

        # A page holds the marks' keys and values, then each plane: its
        # bytes are not a power of two, so its alignment is below them and
        # neighbouring indices overlap.
        parts = [PAGE * MARK, PAGE * MARK] + [rows] * count
        page = sum(parts)
        align = min((2 * page) & -(2 * page), 2 << 20) // 2
        step = page // align + 1
        slots = 2 * pages + 1
        arena = finite_bytes(2 * slots * step * align, seed + 100).view(
            torch.bfloat16
        )
        count_indices = (arena.numel() - page) // align + 1
        views = []
        offset = 2 * PAGE * MARK
        for _ in range(count):
            views.append(
                arena.as_strided(
                    (count_indices, PAGE, WIDTH), (align, WIDTH, 1), offset
                )
            )
            offset += rows
        # Logical page `j` at the `order[j]`-th page slot of the arena.
        generator = torch.Generator().manual_seed(seed + 200)
        order = torch.randperm(slots, generator=generator)[:pages].tolist()
        indices = [slot * step for slot in order]
        for p in range(count):
            for j, index in enumerate(indices):
                views[p][index] = contiguous[p][j]
        return cls(contiguous, arena, views, indices)

    def tables(self, requests: list[list[int]], pitch: int) -> tuple:
        """Each request's table of logical pages in both layouts, padded."""
        contiguous = [row + [0] * (pitch - len(row)) for row in requests]
        strided = [
            [self.indices[j] for j in row] + [0] * (pitch - len(row))
            for row in requests
        ]
        as_i32 = lambda rows: torch.tensor(  # noqa: E731
            rows, dtype=torch.int32, device="cuda"
        )
        return as_i32(contiguous), as_i32(strided)

    def logical(self) -> list[torch.Tensor]:
        """Every plane's logical pages, read from the arena."""
        return [
            torch.stack([view[index] for index in self.indices])
            for view in self.views
        ]


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def step(
    requests: list[tuple[int, int]], pitch: int
) -> tuple[torch.Tensor, ...]:
    """A step's place: positions, slots, offsets and request lanes.

    Each request is ``(first position, tokens)``; every token writes.
    """
    positions, offsets = [], [0]
    for first, count in requests:
        positions.extend(range(first, first + count))
        offsets.append(offsets[-1] + count)
    assert all(p // PAGE < pitch for p in positions)

    def ints(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    lanes = max(2, 1 << (len(offsets) - 1).bit_length())
    slots = ints([0] * len(positions))
    return ints(positions), slots, ints(offsets), lanes


def slots_for(
    positions: torch.Tensor, offsets: torch.Tensor, tables: torch.Tensor
) -> torch.Tensor:
    """Each token's cache slot as the base computes it: its request's page of
    its position, through the request's table row, times ``PAGE`` plus the
    position's offset in the page.
    """  # noqa: D205
    at, spans, rows = positions.tolist(), offsets.tolist(), tables.tolist()
    slots = [
        rows[request][at[token] // PAGE] * PAGE + at[token] % PAGE
        for request in range(len(spans) - 1)
        for token in range(spans[request], spans[request + 1])
    ]
    return torch.tensor(slots, dtype=torch.int32, device="cuda")


def past_its_row() -> tuple[torch.Tensor, ...]:
    """A step whose first token's position lies past its request's table row.

    Two requests of one-page rows (``pitch`` 1): request 0's token at
    position ``PAGE + 5``, whose page the row does not hold, with the slot
    the base gave it in its own page 0; request 1's token at position 3 of
    its page 1. Returns the positions, the offsets, the contiguous tables and
    the slots of the contiguous layout.
    """

    def ints(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    return (
        ints([PAGE + 5, 3]),
        ints([0, 1, 2]),
        ints([[0], [1]]),
        ints([0 * PAGE + 5, 1 * PAGE + 3]),
    )


def test_commit_writes_each_row_into_its_page_of_every_plane(
    kernel: ModuleType,
) -> None:
    planes = Planes.build(count=3, pages=4, seed=1)
    pitch = 3
    contiguous_tables, strided_tables = planes.tables([[2, 0, 3], [1]], pitch)
    positions, slots, offsets, lanes = step([(60, 8), (5, 3)], pitch)
    tokens, dim = len(positions), 512
    codes = finite_bytes(tokens * dim, 7).view(torch.float8_e4m3fn)
    scales = finite_bytes(tokens * dim // 32, 8)
    projections = finite_bytes(4 * tokens * 2 * dim, 9).view(torch.float32)
    before = planes.arena.clone()

    def launch(views: list[torch.Tensor], tables: torch.Tensor) -> None:
        kernel.commit[(tokens,)](
            codes,
            scales,
            projections,
            views[0],
            views[1],
            views[2],
            tables,
            slots_for(positions, offsets, tables),
            positions,
            offsets,
            len(offsets) - 1,
            tokens,
            WIDTH,
            pitch,
            views[0].stride(0),
            272,
            RATIO=2,
            DIM=dim,
            PAGE=PAGE,
            REQUESTS=lanes,
        )

    launch(planes.contiguous, contiguous_tables)
    launch(planes.views, strided_tables)
    torch.cuda.synchronize()

    # The arena holds the contiguous run's logical rows and nothing else
    # changed: rebuild it from the original with them.
    expected = before.clone()
    for p, view in enumerate(planes.views):
        mirror = expected.as_strided(
            view.shape, view.stride(), view.storage_offset()
        )
        for j, index in enumerate(planes.indices):
            mirror[index] = planes.contiguous[p][j]
    assert same_bits(planes.arena, expected)
    assert not same_bits(planes.arena, before), "the step wrote its rows"


def test_commit_writes_a_row_at_its_slot_and_none_past_its_table_row(
    kernel: ModuleType,
) -> None:
    # Request 0's token lies at a position past its one-page row: the row the
    # kernel would read for it from the tables is request 1's. It writes at
    # the slot the base gave it, and request 1's page keeps every byte but
    # the row of request 1's own token.
    planes = Planes.build(count=3, pages=2, seed=51)
    positions, offsets, tables, slots = past_its_row()
    tokens, dim = 2, 512
    codes = finite_bytes(tokens * dim, 52).view(torch.float8_e4m3fn)
    scales = finite_bytes(tokens * dim // 32, 53)
    projections = finite_bytes(4 * tokens * 2 * dim, 54).view(torch.float32)
    before = [plane.clone() for plane in planes.contiguous]

    kernel.commit[(tokens,)](
        codes,
        scales,
        projections,
        planes.contiguous[0],
        planes.contiguous[1],
        planes.contiguous[2],
        tables,
        slots,
        positions,
        offsets,
        2,
        tokens,
        WIDTH,
        1,
        planes.contiguous[0].stride(0),
        272,
        RATIO=2,
        DIM=dim,
        PAGE=PAGE,
        REQUESTS=2,
    )
    torch.cuda.synchronize()

    for plane, kept in zip(planes.contiguous, before, strict=True):
        expected = kept.clone()
        expected[0, 5] = plane[0, 5]
        expected[1, 3] = plane[1, 3]
        assert same_bits(plane, expected)
        assert not same_bits(plane[0, 5], kept[0, 5]), "its slot's row"


def test_attend_reads_window_keys_and_entries_through_the_page_stride(
    kernel: ModuleType,
) -> None:
    planes = Planes.build(count=2, pages=4, seed=11)
    pitch = 3
    contiguous_tables, strided_tables = planes.tables([[3, 1, 0], [2]], pitch)
    positions, slots, offsets, lanes = step([(150, 2), (40, 1)], pitch)
    tokens, heads, dim, topk, ratio = len(positions), 16, 512, 32, 4
    generator = torch.Generator(device="cuda").manual_seed(13)
    query = torch.randn(
        tokens, heads, dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    # Each token selects compressed groups below its position, and none
    # past it.
    listed = torch.tensor(
        [[g % 37 for g in range(topk)] for _ in range(tokens)],
        dtype=torch.int32,
        device="cuda",
    )
    sink = torch.zeros(heads, dtype=torch.float32, device="cuda")
    partial = torch.zeros(1, dtype=torch.float32, device="cuda")

    def launch(views: list[torch.Tensor], tables: torch.Tensor) -> torch.Tensor:
        out = torch.full((tokens, heads, dim), float("nan"), device="cuda").to(
            torch.bfloat16
        )
        kernel.attend[(tokens, heads // 16, 1)](
            query,
            listed,
            views[0],
            views[1],
            tables,
            slots,
            sink,
            positions,
            offsets,
            out,
            partial,
            len(offsets) - 1,
            tokens,
            WIDTH,
            pitch,
            views[0].stride(0),
            0,
            1024,
            0.04,
            HEADS=heads,
            GROUP=16,
            DIM=dim,
            WINDOW=128,
            TOPK=topk,
            RATIO=ratio,
            BLOCK=32,
            PARTS=1,
            PAGE=PAGE,
            REQUESTS=lanes,
            num_warps=4,
        )
        return out

    contiguous = launch(planes.contiguous, contiguous_tables)
    strided = launch(planes.views, strided_tables)
    torch.cuda.synchronize()

    assert not torch.isnan(contiguous.float()).any()
    assert same_bits(contiguous, strided)


def test_attend_reads_no_key_through_an_entry_that_names_no_page(
    kernel: ModuleType,
) -> None:
    # Request 0's window (positions 23..150) runs onto its third page, whose
    # entry names none (`u32::MAX`, -1 as the i32 table holds it): a padding
    # row's, or a row stating keys past its pages. The window's keys there
    # are none, so the program reads nothing through the entry, and both
    # layouts attend the same named keys.
    planes = Planes.build(count=2, pages=4, seed=17)
    pitch = 3
    contiguous_tables, strided_tables = planes.tables([[3, 1, 0], [2]], pitch)
    contiguous_tables[0, 2] = -1
    strided_tables[0, 2] = -1
    positions, slots, offsets, lanes = step([(150, 2), (40, 1)], pitch)
    tokens, heads, dim = len(positions), 16, 512
    generator = torch.Generator(device="cuda").manual_seed(19)
    query = torch.randn(
        tokens, heads, dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    listed = torch.full((tokens, 1), -1, dtype=torch.int32, device="cuda")
    sink = torch.zeros(heads, dtype=torch.float32, device="cuda")
    partial = torch.zeros(1, dtype=torch.float32, device="cuda")

    def launch(views: list[torch.Tensor], tables: torch.Tensor) -> torch.Tensor:
        out = torch.full((tokens, heads, dim), float("nan"), device="cuda").to(
            torch.bfloat16
        )
        kernel.attend[(tokens, heads // 16, 1)](
            query,
            listed,
            views[0],
            views[1],
            tables,
            slots,
            sink,
            positions,
            offsets,
            out,
            partial,
            len(offsets) - 1,
            tokens,
            WIDTH,
            pitch,
            views[0].stride(0),
            0,
            1024,
            0.04,
            HEADS=heads,
            GROUP=16,
            DIM=dim,
            WINDOW=128,
            TOPK=0,
            RATIO=4,
            BLOCK=32,
            PARTS=1,
            PAGE=PAGE,
            REQUESTS=lanes,
            num_warps=4,
        )
        return out

    contiguous = launch(planes.contiguous, contiguous_tables)
    strided = launch(planes.views, strided_tables)
    torch.cuda.synchronize()

    assert not torch.isnan(contiguous.float()).any()
    assert same_bits(contiguous, strided)


def test_compress_pools_member_rows_and_writes_its_entry_through_the_stride(
    kernel: ModuleType,
) -> None:
    planes = Planes.build(count=3, pages=4, seed=21)
    pitch = 3
    contiguous_tables, strided_tables = planes.tables([[1, 3, 0], [2]], pitch)
    # Tokens ending ratio-2 groups in both requests, across a page boundary.
    positions, slots, offsets, lanes = step([(62, 4), (9, 2)], pitch)
    tokens, dim, index, proj = len(positions), 512, 128, 2 * 512
    generator = torch.Generator(device="cuda").manual_seed(23)

    def bf16(*shape: int) -> torch.Tensor:
        return (
            torch.randn(*shape, device="cuda", generator=generator) * 0.1
        ).to(torch.bfloat16)

    projections = torch.randn(
        tokens, proj, device="cuda", generator=generator
    ).float()
    norm, wk, k_norm = bf16(dim), bf16(index, dim), bf16(index)
    freq = torch.rand(32, device="cuda", generator=generator)
    before = planes.arena.clone()

    def launch(views: list[torch.Tensor], tables: torch.Tensor) -> None:
        kernel.compress[(tokens,)](
            projections,
            norm,
            wk,
            k_norm,
            freq,
            views[0],
            views[1],
            views[2],
            tables,
            slots_for(positions, offsets, tables),
            positions,
            offsets,
            len(offsets) - 1,
            tokens,
            WIDTH,
            pitch,
            views[0].stride(0),
            1024,
            1168,
            1e-6,
            1.0,
            0.0,
            1.0,
            RATIO=2,
            PROJ=proj,
            DIM=dim,
            INDEX=index,
            ROPE=64,
            BLOCK_C=64,
            PAGE=PAGE,
            REQUESTS=lanes,
            YARN=False,
        )

    launch(planes.contiguous, contiguous_tables)
    launch(planes.views, strided_tables)
    torch.cuda.synchronize()

    expected = before.clone()
    for p, view in enumerate(planes.views):
        mirror = expected.as_strided(
            view.shape, view.stride(), view.storage_offset()
        )
        for j, index_of in enumerate(planes.indices):
            mirror[index_of] = planes.contiguous[p][j]
    assert same_bits(planes.arena, expected)
    assert not same_bits(planes.arena, before), "the groups wrote entries"


def test_a_draft_context_row_lands_at_its_slots_page_offset(
    kernel: ModuleType,
) -> None:
    planes = Planes.build(count=1, pages=3, seed=31)
    tokens, dim = 5, 512
    # Tokens write rows of logical pages 2, 0 and 1; one writes nothing.
    rows = [(2, 7), (0, 63), (1, 0), (2, 8), None]

    def slots_of(index_of: list[int]) -> torch.Tensor:
        return torch.tensor(
            [-1 if r is None else index_of[r[0]] * PAGE + r[1] for r in rows],
            dtype=torch.int32,
            device="cuda",
        )

    generator = torch.Generator(device="cuda").manual_seed(33)
    kv = torch.randn(tokens, dim, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    kv_norm = torch.ones(dim, device="cuda").to(torch.bfloat16)
    positions = torch.arange(tokens, dtype=torch.int32, device="cuda")
    freq = torch.rand(32, device="cuda", generator=generator)
    before = planes.arena.clone()

    def launch(plane: torch.Tensor, slots: torch.Tensor) -> None:
        kernel.dspark_write_context[(tokens,)](
            kv,
            kv_norm,
            positions,
            freq,
            slots,
            plane,
            WIDTH,
            plane.stride(0),
            272,
            1e-6,
            DIM=dim,
            ROPE=64,
            PAGE=PAGE,
        )

    launch(planes.contiguous[0], slots_of(list(range(3))))
    launch(planes.views[0], slots_of(planes.indices))
    torch.cuda.synchronize()

    expected = before.clone()
    view = planes.views[0]
    mirror = expected.as_strided(
        view.shape, view.stride(), view.storage_offset()
    )
    for j, index_of in enumerate(planes.indices):
        mirror[index_of] = planes.contiguous[0][j]
    assert same_bits(planes.arena, expected)
    assert not same_bits(planes.arena, before), "the tokens wrote their rows"
