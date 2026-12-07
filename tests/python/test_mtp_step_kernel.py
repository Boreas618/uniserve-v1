"""The MTP drafting chain's entry preparation on a GPU (``mtp_step.cu``).

The drafter's entry at a position embeds the token after that position. The
step states that token where the base knows it (``Batch::following``: the
next staged token of a prompt chunk, or the prompt token after a chunk that
does not end the prompt); elsewhere it is the token the step chose after the
position: the committed token of a verification, every token of which is a
logits row, or the sampled token of a forward's logits row. An entry is
written only at a position the row writes (its queries; a strided row's
padding writes nothing) and, in a verification, only where the position
stands. The chain of drafts continues from the row's last standing position
and writes the positions after it, which the context declares ahead of the
step's commit. ``hlse_mtp_prepare`` is compiled by nvcc from the
package's source as its build states it (C++20, four warps) and held to
these rules.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import pytest
from hlse_testing.devices import check_cuda as checked

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

#: The drafting chain's kernels (``layers::nn::MtpChain``), as the package
#: compiles them.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "layers"
    / "kernels"
    / "mtp"
    / "mtp_step.cu"
)

#: A token, page-table entry or following token that is none.
NONE = 0xFFFFFFFF
#: A cache slot that is none.
NO_SLOT = -1

#: Positions a page of the drafter's context holds, and the pages a row's
#: table holds.
PAGE = 4
PAGES = 8

#: The vocabulary: tokens at or past it are clamped to its last.
VOCABULARY = 1000

#: The drafts each step proposes: the first from the entry pass, the rest
#: from the chain.
DRAFTS = 3


@pytest.fixture(scope="module")
def prepare(tmp_path_factory):
    """``hlse_mtp_prepare``, loaded from a cubin of the package's source."""
    from cuda.bindings import driver
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, "the CUDA toolkit compiles the program"
    major, minor = torch.cuda.get_device_capability()
    cubin = tmp_path_factory.mktemp("mtp_step") / "mtp_step.cubin"
    subprocess.run(
        [
            str(Path(CUDA_HOME) / "bin" / "nvcc"),
            "-cubin",
            f"-arch=sm_{major}{minor}",
            "-std=c++20",
            str(SOURCE),
            "-o",
            str(cubin),
        ],
        check=True,
    )

    # The module loads into torch's primary context, made current by its
    # first allocation on the device.
    torch.zeros(1, device="cuda")
    module = checked(driver.cuModuleLoadData(cubin.read_bytes()))
    function = checked(driver.cuModuleGetFunction(module, b"hlse_mtp_prepare"))
    yield function
    checked(driver.cuModuleUnload(module))


def u32(values) -> torch.Tensor:
    """A U32 operand on the device (held as int64 bits, viewed as uint32)."""
    return torch.tensor(values, dtype=torch.int64).to(torch.int32).cuda()


def i32(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32).cuda()


def i64(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64).cuda()


def unsigned(tensor: torch.Tensor) -> list:
    """A U32 result as Python integers."""
    return [value & 0xFFFFFFFF for value in tensor.cpu().tolist()]


def slot(table: list[int], position: int) -> int:
    """The cache slot of ``position`` through a row's page table."""
    return table[position // PAGE] * PAGE + position % PAGE


def run(prepare, step: dict, verify: bool) -> dict:
    """Launches the preparation over ``step``'s rows, returning its outputs."""
    from cuda.bindings import driver

    rows = len(step["queries"])
    tokens = len(step["following"])
    chain = max(DRAFTS - 1, 1)
    out = {
        "next_ids": u32([NONE] * tokens),
        "entry_slots": i64([0] * tokens),
        "last_idx": u32([NONE] * rows),
        "chain_offsets": u32([NONE] * (rows + 1)),
        "chain_queries": u32([NONE] * rows),
        "chain_pos": i32([-7] * (chain * rows)),
        "chain_lens": u32([NONE] * (chain * rows)),
        "chain_slots": i64([0] * (chain * rows)),
    }
    tables = [row + [0] * (PAGES - len(row)) for row in step["tables"]]
    writable = [row + [0] * (PAGES - len(row)) for row in step["writable"]]
    inputs = {
        "positions": i32(step["positions"]),
        "offsets": u32(step["offsets"]),
        "lengths": u32(step["lengths"]),
        "queries": u32(step["queries"]),
        "tables": u32(sum(tables, [])),
        "writable": u32(sum(writable, [])),
        "chosen": u32(step["chosen"]),
        "logits": u32(step["logits"] or [0]),
        "commit": u32(step.get("commit", [0] * tokens)),
        "following": u32(step["following"]),
    }
    pointers = [tensor.data_ptr() for tensor in inputs.values()] + [
        tensor.data_ptr() for tensor in out.values()
    ]
    scalars = [
        rows,
        tokens,
        PAGES,
        VOCABULARY - 1,
        PAGE,
        1,
        DRAFTS,
        int(verify),
        len(step["logits"]),
    ]
    arguments = (
        (*pointers, *scalars),
        (*[ctypes.c_void_p] * len(pointers), *[ctypes.c_int32] * len(scalars)),
    )
    stream = torch.cuda.current_stream().cuda_stream
    checked(
        driver.cuLaunchKernel(
            prepare, rows, 1, 1, 128, 1, 1, 0, stream, arguments, 0
        )
    )
    torch.cuda.synchronize()
    return {
        name: tensor.cpu().tolist()
        if name in ("chain_pos", "entry_slots", "chain_slots")
        else unsigned(tensor)
        for name, tensor in out.items()
    }


def chain(table: list[int], last: int, position: int) -> dict:
    """The chain of a row whose last standing position is cache position
    ``last`` and rotary position ``position``: step ``s`` (from one) writes
    cache position ``last + s``, sees ``last + s + 1`` keys and turns at
    ``position + s``.
    """  # noqa: D205
    steps = range(1, DRAFTS)
    return {
        "lens": [last + s + 1 for s in steps],
        "slots": [slot(table, last + s) for s in steps],
        "pos": [position + s for s in steps],
    }


def by_step(values: list, rows: int, row: int) -> list:
    """Row ``row``'s entry of each chain step of a ``[steps, rows]`` output."""
    return values[row::rows]


def test_a_prompt_chunk_embeds_its_staged_following_tokens(prepare):
    # Row 0: a chunk of a prompt that continues past it, which samples
    # nothing: its last entry embeds the prompt's next token (13), never a
    # choice. Row 1: the prompt's last chunk: its last token's following
    # token is the one sampled at its logits row, the step's first (777),
    # not the step's second though it is the step's second row. The shape's
    # padding logits rows (index 0) follow the real one.
    tables = [[5, 6], [8, 9]]
    step = {
        "offsets": [0, 3, 5],
        "positions": [0, 1, 2, 4, 5],
        "lengths": [3, 6],
        "queries": [3, 2],
        "tables": tables,
        "writable": [[1, 1], [1, 1]],
        "following": [11, 12, 13, 21, NONE],
        "logits": [4, 0, 0],
        "chosen": [777, 5, 5],
    }

    out = run(prepare, step, verify=False)

    assert out["next_ids"] == [11, 12, 13, 21, 777]
    assert out["entry_slots"] == [
        slot(tables[0], 0),
        slot(tables[0], 1),
        slot(tables[0], 2),
        slot(tables[1], 4),
        slot(tables[1], 5),
    ]
    assert out["last_idx"] == [2, 4]
    for row, (last, position) in enumerate([(2, 2), (5, 5)]):
        expected = chain(tables[row], last, position)
        assert by_step(out["chain_lens"], 2, row) == expected["lens"]
        assert by_step(out["chain_slots"], 2, row) == expected["slots"]
        assert by_step(out["chain_pos"], 2, row) == expected["pos"]


def test_a_decode_embeds_each_rows_sampled_token(prepare):
    # Two rows continued from the device, a token each: every following
    # token is the step's choice at the row's logits row, before the shape's
    # padding rows. A choice past the vocabulary embeds its last token.
    tables = [[3, 4, 7], [2]]
    step = {
        "offsets": [0, 1, 2],
        "positions": [9, 3],
        "lengths": [10, 4],
        "queries": [1, 1],
        "tables": tables,
        "writable": [[1, 1, 1], [1]],
        "following": [NONE, NONE],
        "logits": [0, 1, 0, 0],
        "chosen": [55, 5000, 9, 9],
    }

    out = run(prepare, step, verify=False)

    assert out["next_ids"] == [55, VOCABULARY - 1]
    assert out["entry_slots"] == [slot(tables[0], 9), slot(tables[1], 3)]
    assert out["last_idx"] == [0, 1]
    expected = chain(tables[0], 9, 9)
    assert by_step(out["chain_lens"], 2, 0) == expected["lens"]
    assert by_step(out["chain_slots"], 2, 0) == expected["slots"]
    # Row 1's chain runs past its table's one page: it writes no entry there.
    assert by_step(out["chain_slots"], 2, 1) == [NO_SLOT, NO_SLOT]


def test_a_verification_writes_its_standing_positions_and_chains_from_the_last(
    prepare,
):
    # Rows of stride four (three drafts after the token each continues
    # from). Row 0 computes all four and the first two stand; each entry
    # embeds the committed token after its position. Row 1 was granted two
    # of the four: its last two are padding, which writes no entry and
    # continues no chain even where a flag stands there.
    stride = DRAFTS + 1
    tables = [[1, 2, 3], [4, 5, 6, 7, 8, 9]]
    step = {
        "offsets": [0, stride, 2 * stride],
        "positions": [6, 7, 8, 9, 18, 19, 0, 0],
        "lengths": [10, 20],
        "queries": [4, 2],
        "tables": tables,
        "writable": [[1, 1, 1], [1, 1, 1, 1, 1, 1]],
        "following": [NONE] * (2 * stride),
        "logits": list(range(2 * stride)),
        "chosen": [101, 102, 103, 104, 201, 202, 203, 204],
        "commit": [1, 1, 0, 0, 1, 1, 1, 0],
    }

    out = run(prepare, step, verify=True)

    assert out["next_ids"] == [101, 102, 103, 104, 201, 202, 203, 204]
    assert out["entry_slots"] == [
        slot(tables[0], 6),
        slot(tables[0], 7),
        NO_SLOT,
        NO_SLOT,
        slot(tables[1], 18),
        slot(tables[1], 19),
        NO_SLOT,
        NO_SLOT,
    ]
    assert out["last_idx"] == [1, stride + 1]
    for row, (last, position) in enumerate([(7, 7), (19, 19)]):
        expected = chain(tables[row], last, position)
        assert by_step(out["chain_lens"], 2, row) == expected["lens"]
        assert by_step(out["chain_slots"], 2, row) == expected["slots"]
        assert by_step(out["chain_pos"], 2, row) == expected["pos"]


def test_a_chain_writes_no_page_the_step_may_not_write(prepare):
    # The chain's positions past a committed position fall on a page whose
    # writable bit is clear: a draft writes nothing there.
    tables = [[1, 2]]
    step = {
        "offsets": [0, 1],
        "positions": [3],
        "lengths": [4],
        "queries": [1],
        "tables": tables,
        "writable": [[1, 0]],
        "following": [NONE],
        "logits": [0],
        "chosen": [9],
    }

    out = run(prepare, step, verify=False)

    assert out["entry_slots"] == [slot(tables[0], 3)]
    assert by_step(out["chain_slots"], 1, 0) == [NO_SLOT, NO_SLOT]
