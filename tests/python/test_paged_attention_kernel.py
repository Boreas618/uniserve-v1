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
  up to its own position.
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
