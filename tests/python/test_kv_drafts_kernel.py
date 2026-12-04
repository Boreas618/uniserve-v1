"""A verification's committed E4M3 cache depends on no rejected draft.

A verification writes each row's committed anchor and its drafts into the
layer's E4M3 pages in one launch of the built-in quantizing write
(``kernels/attention/kv_write_scaled_cuda.cu``), attends over them, and the
commit then writes the drafts that stand (``hlse_kv_commit_scaled``). A
page keeps one scale, so a draft that raised it would re-encode every entry the
page holds, and what the request commits would depend on drafts the
verification rejects. These checks write the same standing rows twice, once
alone and once followed by rejected drafts of eight times their magnitude, and
hold the two to the same committed pages (entries and scales, byte for byte)
and to the same attention, both the verification's own rows over the positions
up to each and a later query over the committed prefix.

The rows cover a draft inside a page that already holds entries, drafts that
cross into a page holding none, a row whose first draft opens a new page, a row
that stands only its anchor, a row that stands every draft, and a tree path the
commit compacts.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
driver = pytest.importorskip("cuda.bindings.driver")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "attention"
    / "kv_write_scaled_cuda.cu"
)

#: A slot that names no position.
NONE = 0xFFFFFFFF

#: One key-value head of 256 in pages of 16 positions, a verification of an
#: anchor and three drafts a row.
ROW, PAGE, SPAN = 256, 16, 4

#: The views one commit launch takes (`kCommitViews`).
VIEWS = 32

#: Pages of the arena, and the pages each row holds.
UNITS, ROW_PAGES = 64, 4


def _checked(result):
    error, *values = result
    assert error == driver.CUresult.CUDA_SUCCESS, error
    return values[0] if len(values) == 1 else values


@pytest.fixture(scope="module")
def module(tmp_path_factory):
    """The source compiled for the device, loaded into torch's context."""
    torch.zeros(1, device="cuda")
    major, minor = torch.cuda.get_device_capability()
    cubin = tmp_path_factory.mktemp("kv_drafts") / "kv_write_scaled.cubin"
    nvcc = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc"
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    subprocess.run(
        [nvcc, "-std=c++17", f"-arch={arch}", "-cubin", "-o", cubin, SOURCE],
        check=True,
    )
    return _checked(driver.cuModuleLoad(str(cubin).encode()))


def _launch(module, name: str, grid, params) -> None:
    """Launches kernel `name` of 256 threads over `grid` on torch's stream."""
    function = _checked(driver.cuModuleGetFunction(module, name.encode()))
    values = tuple(value for value, _ in params)
    types = tuple(kind for _, kind in params)
    stream = torch.cuda.current_stream().cuda_stream
    _checked(
        driver.cuLaunchKernel(
            function, *grid, 256, 1, 1, 0, stream, (values, types), 0
        )
    )


def ptr(tensor):
    return (tensor.data_ptr() if tensor is not None else 0, ctypes.c_void_p)


def i64(value: int):
    return (value, ctypes.c_int64)


def i32(value: int):
    return (value, ctypes.c_int32)


@dataclass
class Planes:
    """One layer's E4M3 key and value pages, their scales and shared flags."""

    keys: torch.Tensor
    values: torch.Tensor
    key_scales: torch.Tensor
    value_scales: torch.Tensor
    written: torch.Tensor

    @staticmethod
    def placed() -> Planes:
        # Pages as the base places them: no entries, unit scales.
        return Planes(
            keys=torch.zeros(
                UNITS, PAGE, ROW, dtype=torch.uint8, device="cuda"
            ),
            values=torch.zeros(
                UNITS, PAGE, ROW, dtype=torch.uint8, device="cuda"
            ),
            key_scales=torch.ones(UNITS, device="cuda"),
            value_scales=torch.ones(UNITS, device="cuda"),
            written=torch.zeros(UNITS, dtype=torch.uint8, device="cuda"),
        )

    def decoded(self, plane: str) -> torch.Tensor:
        """The plane's pages as attention reads them, entries times scales."""
        codes = getattr(self, plane).view(torch.float8_e4m3fn).float()
        scales = self.key_scales if plane == "keys" else self.value_scales
        return codes * scales[:, None, None]


def write(module, planes: Planes, rows, slots, span: int, entries=None) -> None:
    """The built-in quantizing write of a step's rows.

    `rows` is `[2, tokens, ROW]` BF16 (keys, then values), written at `slots`,
    in a step whose rows span `span` tokens (zero for a packed step); a
    verification keeps its drafts in `entries` (`[2, tokens, ROW]` F32).
    """
    tokens = rows.shape[1]
    _launch(
        module,
        "hlse_kv_write_scaled_bf16",
        (tokens, 2, 1),
        [
            ptr(rows[0]),
            ptr(rows[1]),
            ptr(None if entries is None else entries[0]),
            ptr(None if entries is None else entries[1]),
            ptr(slots),
            ptr(planes.key_scales),
            ptr(planes.value_scales),
            ptr(planes.keys),
            ptr(planes.values),
            ptr(planes.written),
            ptr(planes.written),
            i64(tokens),
            i64(ROW),
            i64(ROW),
            i32(PAGE),
            i64(UNITS),
            i64(UNITS),
            i64(PAGE * ROW),
            i64(PAGE * ROW),
            i32(ROW),
            i32(span),
            i32(0),
        ],
    )


def commit(
    module, planes: Planes, entries, step, committed, cache_from
) -> None:
    """The commit of a verification's standing drafts into both planes."""
    rows = step.rows_table()
    views = [
        (planes.keys, planes.key_scales, entries[0]),
        (planes.values, planes.value_scales, entries[1]),
    ]
    params = []
    for index in range(VIEWS):
        codes, scales, kept = (
            views[index] if index < len(views) else (None, None, None)
        )
        params += [ptr(codes), ptr(scales), ptr(kept), i64(0)]
    params += [
        ptr(planes.written),
        ptr(rows),
        ptr(step.slots),
        ptr(committed),
        ptr(cache_from),
        i64(step.tokens),
        i32(PAGE),
        i64(UNITS),
        i64(PAGE * ROW),
        i32(ROW),
    ]
    _launch(module, "hlse_kv_commit_scaled", (step.rows, len(views), 1), params)


@dataclass
class Row:
    """A request's row in the verification.

    `held` positions before the step, the path of its tokens that stand (their
    row indices, in order) and the pages it holds.
    """

    held: int
    path: list[int]
    pages: list[int]

    def slot(self, position: int) -> int:
        return self.pages[position // PAGE] * PAGE + position % PAGE


#: Each row's pages lie at scattered page indices of the arena.
ROWS = [
    # A draft inside the page the anchor is in.
    Row(held=5, path=[0, 1], pages=[3, 17, 29, 41]),
    # Drafts that cross into a page that holds nothing.
    Row(held=14, path=[0, 1, 2], pages=[5, 19, 31, 43]),
    # The first draft opens a new page.
    Row(held=15, path=[0, 1], pages=[7, 21, 33, 45]),
    # Only the anchor stands.
    Row(held=16, path=[0], pages=[9, 23, 35, 47]),
    # Every draft stands.
    Row(held=3, path=[0, 1, 2, 3], pages=[11, 25, 37, 49]),
    # A tree path the commit compacts: the second draft stands in the first's
    # place, which opens a new page.
    Row(held=15, path=[0, 2], pages=[13, 27, 39, 51]),
]


@dataclass
class Verification:
    """A verification of `SPAN` tokens a row and the slot each token writes."""

    slots: torch.Tensor

    @property
    def rows(self) -> int:
        return len(ROWS)

    @property
    def tokens(self) -> int:
        return self.rows * SPAN

    def rows_table(self) -> torch.Tensor:
        # `[rows, 6]` U32: slot, first token, count (the base's step rows).
        table = [[r + 1, r * SPAN, SPAN, 0, 0, NONE] for r in range(self.rows)]
        return torch.tensor(table, dtype=torch.int64).to(torch.uint32).cuda()


def standing_values(generator) -> dict[tuple[int, int], torch.Tensor]:
    """The key and value rows of each standing token, by (row, path index)."""
    return {
        (r, k): torch.randn(2, ROW, generator=generator) * (1.0 + 0.5 * k)
        for r, row in enumerate(ROWS)
        for k in range(len(row.path))
    }


def run(module, rejected: bool) -> dict:
    """Prefills, verifies and commits every row.

    The verification holds the standing tokens alone, or among rejected drafts
    eight times their magnitude.
    """
    generator = torch.Generator().manual_seed(7)
    planes = Planes.placed()

    # The held positions, as a packed prefill writes them: identical in both.
    prefix = [
        torch.randn(2, row.held, ROW, generator=generator) for row in ROWS
    ]
    rows = torch.cat(prefix, dim=1).to(torch.bfloat16).cuda()
    slots = [row.slot(p) for row in ROWS for p in range(row.held)]
    write(
        module, planes, rows, torch.tensor(slots, dtype=torch.int32).cuda(), 0
    )

    standing = standing_values(generator)
    queries = torch.randn(len(ROWS), SPAN, ROW, generator=generator).cuda()
    later = torch.randn(len(ROWS), ROW, generator=generator).cuda()
    # The rejected drafts draw from their own generator, so both runs draw the
    # same standing rows and queries.
    drafts = torch.Generator().manual_seed(11)
    tokens = torch.zeros(2, len(ROWS) * SPAN, ROW)
    step_slots = [NONE] * (len(ROWS) * SPAN)
    cache_from = [-1] * (len(ROWS) * SPAN)
    committed = []
    for r, row in enumerate(ROWS):
        first = r * SPAN
        committed.append(len(row.path))
        # The tokens the verification holds: alone, each standing token at its
        # path index's own place; among rejected drafts, at its row index.
        placed = list(range(len(row.path))) if not rejected else row.path
        count = len(row.path) if not rejected else SPAN
        for index in range(count):
            step_slots[first + index] = row.slot(row.held + index)
            tokens[:, first + index] = (
                torch.randn(2, ROW, generator=drafts) * 8.0
            )
        for k, index in enumerate(placed):
            tokens[:, first + index] = standing[(r, k)]
            if index != k:
                cache_from[first + k] = first + index
    step = Verification(
        slots=torch.tensor(step_slots, dtype=torch.int64)
        .to(torch.uint32)
        .cuda(),
    )
    entries = torch.zeros(2, step.tokens, ROW, device="cuda")
    write(
        module,
        planes,
        tokens.to(torch.bfloat16).cuda(),
        step.slots.view(torch.int32),
        SPAN,
        entries,
    )
    torch.cuda.synchronize()

    # The verification's attention: each standing token's query over the
    # positions up to its own, as the pages hold them after the forward's write.
    verified = {}
    keys, values = planes.decoded("keys"), planes.decoded("values")
    for r, row in enumerate(ROWS):
        for k in range(len(row.path)):
            # A compacted token attends at its own row index's position.
            index = row.path[k] if rejected else k
            if index != k:
                continue
            seen = row.held + k + 1
            verified[(r, k)] = attend(queries[r, k], row, keys, values, seen)

    commit(
        module,
        planes,
        entries,
        step,
        torch.tensor(committed, dtype=torch.int64).to(torch.uint32).cuda(),
        torch.tensor(cache_from, dtype=torch.int32).cuda(),
    )
    torch.cuda.synchronize()

    # The committed pages and a later query's attention over them.
    keys, values = planes.decoded("keys"), planes.decoded("values")
    pages, attended = {}, {}
    for r, row in enumerate(ROWS):
        length = row.held + len(row.path)
        for page in range(-(-length // PAGE)):
            unit = row.pages[page]
            positions = min(PAGE, length - page * PAGE)
            pages[(r, page)] = (
                planes.keys[unit, :positions].clone(),
                planes.values[unit, :positions].clone(),
                planes.key_scales[unit].item(),
                planes.value_scales[unit].item(),
            )
        attended[r] = attend(later[r], row, keys, values, length)
    return {"verified": verified, "pages": pages, "attended": attended}


def attend(query, row: Row, keys, values, length: int) -> torch.Tensor:
    """One query's attention over the first `length` positions of `row`."""
    slots = torch.tensor([row.slot(p) for p in range(length)], device="cuda")
    k = keys.view(-1, ROW)[slots]
    v = values.view(-1, ROW)[slots]
    weights = torch.softmax((k @ query) / ROW**0.5, dim=0)
    return weights @ v


def test_rejected_drafts_change_no_committed_entry_scale_or_attention(module):
    alone = run(module, rejected=False)
    among = run(module, rejected=True)

    assert alone["pages"].keys() == among["pages"].keys()
    for place, (keys, values, key_scale, value_scale) in alone["pages"].items():
        other_keys, other_values, other_key_scale, other_value_scale = among[
            "pages"
        ][place]
        assert torch.equal(keys, other_keys), (
            f"row {place[0]} page {place[1]}: keys"
        )
        assert torch.equal(values, other_values), (
            f"row {place[0]} page {place[1]}: values"
        )
        assert key_scale == other_key_scale, (
            f"row {place[0]} page {place[1]}: key scale"
        )
        assert value_scale == other_value_scale, (
            f"row {place[0]} page {place[1]}: value scale"
        )
    for r, output in alone["attended"].items():
        assert torch.equal(output, among["attended"][r]), (
            f"row {r}: committed attention"
        )
    for place, output in among["verified"].items():
        assert torch.equal(output, alone["verified"][place]), (
            f"row {place[0]} token {place[1]}: verification attention"
        )
