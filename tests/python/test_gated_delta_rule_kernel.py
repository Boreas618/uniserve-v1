"""The gated delta rule's kernels on a GPU (``packages/kernels/builtin-kernels``).

The operator computes the rule by two algorithms, the recurrence and the chunked rule, and a
row takes the one its own advance calls for (``gated_delta_rule.py``): a row's outputs and state
are the same numbers whatever else its step holds and whichever form of the chunked rule's scan
the step's memory selects. These tests launch the Triton programs as the operator does and
compare bit for bit.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device"),
]

#: The kernels' source, as the package compiles it.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "recurrent"
    / "gated_delta_rule.py"
)

#: Qwen3.6's head widths, over a quarter of its heads (one tensor-parallel rank's share).
KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM = 2, 4, 128, 128

#: The chunk the operator solves together, and the block-doubling levels of its inverse.
CHUNK, LEVELS = 64, 6

#: The recurrence takes every row: a step whose rows advance by one token at most.
UNBOUNDED = 2**31 - 1


@dataclass(frozen=True)
class Row:
    """One request of a step: its new tokens end at position ``end`` and its state is block
    ``block`` of the pool."""

    count: int
    end: int
    block: int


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
    """Per-token inputs for every token a test's rows draw from, and every block's state.

    A row's tokens are taken by position from these tables, so a row holds the same inputs in
    every step it appears in.
    """
    generator = torch.Generator(device="cuda").manual_seed(0)
    positions = 512

    def normal(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(
            torch.bfloat16
        )

    return {
        "qkv": normal(positions, 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM),
        "a": normal(positions, VALUE_HEADS),
        "b": normal(positions, VALUE_HEADS),
        "a_log": normal(VALUE_HEADS, scale=0.5),
        "dt_bias": normal(VALUE_HEADS, scale=0.5),
        "states": torch.randn(
            4, VALUE_HEADS, KEY_DIM, VALUE_DIM, device="cuda", generator=generator
        )
        * 0.05,
    }


def _step(
    kernels: ModuleType,
    inputs: dict[str, torch.Tensor],
    rows: list[Row],
    two_stage: bool,
    span: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every row's outputs and the state pool after one step over ``rows``, launched as the
    operator launches it: both algorithms over a packed step (``span`` zero), the recurrence
    alone over a step of one stride, which lays every row's span of ``span`` tokens out whole;
    the chunked rule's scan in its two-stage form when ``two_stage``."""
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + (span or row.count))
    tokens = offsets[-1]
    # A row's tokens are the first of its span; the rest of a span holds no row's tokens,
    # whose inputs are any position's.
    picked = torch.cat(
        [
            torch.cat(
                [
                    torch.arange(row.end - row.count, row.end, device="cuda"),
                    torch.zeros((span or row.count) - row.count, dtype=torch.long, device="cuda"),
                ]
            )
            for row in rows
        ]
    )

    # Queries, keys and values share one row stride with their heads packed in a row, as the
    # operator requires; the gates share another.
    qkv = inputs["qkv"][picked].contiguous()
    query = qkv[:, : KEY_HEADS * KEY_DIM]
    key = qkv[:, KEY_HEADS * KEY_DIM : 2 * KEY_HEADS * KEY_DIM]
    value = qkv[:, 2 * KEY_HEADS * KEY_DIM :]
    a = inputs["a"][picked].contiguous()
    b = inputs["b"][picked].contiguous()

    def column(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    offsets_t = column(offsets)
    queries = column([row.count for row in rows])
    lengths = column([row.end for row in rows])
    blocks = column([row.block for row in rows])
    no_checkpoint = column([0] * len(rows))
    token_blocks = column([-1] * tokens)

    states = inputs["states"].clone()
    out = torch.empty(tokens, VALUE_HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda")
    row_stride, gate_stride = qkv.stride(0), a.stride(0)
    block_stride = VALUE_HEADS * KEY_DIM * VALUE_DIM
    scale = KEY_DIM**-0.5
    chunked = span == 0
    recurrent_tokens = 1 if chunked else UNBOUNDED
    grid_rows = len(rows)

    if chunked:
        max_chunks = -(-tokens // CHUNK) + 1
        w = torch.empty(tokens, VALUE_HEADS, KEY_DIM, dtype=torch.bfloat16, device="cuda")
        u = torch.empty(tokens, VALUE_HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda")
        gamma = torch.empty(tokens, VALUE_HEADS, dtype=torch.float32, device="cuda")
        kernels._gdn_chunk_prepare_kernel[(max_chunks, VALUE_HEADS, grid_rows)](
            key, value, a, b, inputs["a_log"], inputs["dt_bias"], offsets_t, queries, lengths, blocks,
            w, u, gamma, row_stride, gate_stride, recurrent_tokens,
            KEY_HEADS=KEY_HEADS, VALUE_HEADS=VALUE_HEADS, KEY_DIM=KEY_DIM, VALUE_DIM=VALUE_DIM,
            CHUNK=CHUNK, LEVELS=LEVELS, FAST_TF32=True, DOT_MODE=1, num_warps=8,
        )  # fmt: skip
        if two_stage:
            block = 64
            kernels._gdn_chunk_recurrence_kernel[(VALUE_DIM // block, VALUE_HEADS, grid_rows)](
                query, key, w, u, gamma, offsets_t, queries, lengths, blocks, no_checkpoint,
                no_checkpoint, states, out, row_stride, block_stride, scale, recurrent_tokens,
                KEY_HEADS=KEY_HEADS, VALUE_HEADS=VALUE_HEADS, KEY_DIM=KEY_DIM,
                VALUE_DIM=VALUE_DIM, BLOCK=block, CHUNK=CHUNK, VALUE_ROWS=False, DOT_MODE=1,
                num_warps=8,
            )  # fmt: skip
        else:
            slots = tokens // CHUNK + 2 * grid_rows
            chunk_states = torch.empty(
                slots, VALUE_HEADS, KEY_DIM, VALUE_DIM, dtype=torch.bfloat16, device="cuda"
            )
            block = 32
            kernels._gdn_chunk_state_kernel[(VALUE_DIM // block, VALUE_HEADS, grid_rows)](
                key, w, u, gamma, offsets_t, queries, lengths, blocks, no_checkpoint, no_checkpoint,
                states, chunk_states, row_stride, block_stride, recurrent_tokens,
                KEY_HEADS=KEY_HEADS, VALUE_HEADS=VALUE_HEADS, KEY_DIM=KEY_DIM,
                VALUE_DIM=VALUE_DIM, BLOCK=block, CHUNK=CHUNK, VALUE_ROWS=False, DOT_MODE=1,
                num_warps=4, num_stages=3,
            )  # fmt: skip
            block = 64
            kernels._gdn_chunk_output_kernel[
                (max_chunks * (VALUE_DIM // block), VALUE_HEADS, grid_rows)
            ](
                query, key, u, gamma, chunk_states, offsets_t, queries, lengths, blocks, out,
                row_stride, scale, recurrent_tokens,
                KEY_HEADS=KEY_HEADS, VALUE_HEADS=VALUE_HEADS, KEY_DIM=KEY_DIM,
                VALUE_DIM=VALUE_DIM, BLOCK=block, CHUNK=CHUNK, DOT_MODE=1, num_warps=8,
            )  # fmt: skip

    block = 64
    kernels._gated_delta_rule_kernel[(VALUE_DIM // block, VALUE_HEADS, grid_rows)](
        query, key, value, a, b, inputs["a_log"], inputs["dt_bias"], offsets_t, queries, lengths,
        blocks, no_checkpoint, no_checkpoint, token_blocks, states, out, row_stride,
        gate_stride, block_stride, scale, 0, recurrent_tokens, tokens,
        KEY_HEADS=KEY_HEADS, VALUE_HEADS=VALUE_HEADS, KEY_DIM=KEY_DIM, VALUE_DIM=VALUE_DIM,
        BLOCK=block, VALUE_ROWS=False, num_warps=4,
    )  # fmt: skip
    torch.cuda.synchronize()
    return out, states


#: A prompt row resuming mid-chunk (positions 70 .. 220 over block 0), and a decode over block 1.
PROMPT = Row(count=150, end=220, block=0)
DECODE = Row(count=1, end=301, block=1)


def test_the_two_scan_forms_compute_the_same_values(kernels, inputs):
    three_out, three_states = _step(kernels, inputs, [PROMPT, DECODE], two_stage=False)
    two_out, two_states = _step(kernels, inputs, [PROMPT, DECODE], two_stage=True)

    assert torch.equal(three_out, two_out)
    assert torch.equal(three_states, two_states)


def test_a_prompt_computes_the_same_values_beside_a_decode(kernels, inputs):
    alone_out, alone_states = _step(kernels, inputs, [PROMPT], two_stage=False)
    mixed_out, mixed_states = _step(kernels, inputs, [PROMPT, DECODE], two_stage=False)

    assert torch.equal(alone_out, mixed_out[: PROMPT.count])
    assert torch.equal(alone_states[PROMPT.block], mixed_states[PROMPT.block])


def test_a_decode_computes_the_same_values_beside_a_prompt(kernels, inputs):
    alone_out, alone_states = _step(kernels, inputs, [DECODE], two_stage=False, span=1)
    mixed_out, mixed_states = _step(kernels, inputs, [PROMPT, DECODE], two_stage=False)

    assert torch.equal(alone_out, mixed_out[PROMPT.count :])
    assert torch.equal(alone_states[DECODE.block], mixed_states[DECODE.block])


def test_a_decode_computes_the_same_values_in_a_wider_stride(kernels, inputs):
    alone_out, alone_states = _step(kernels, inputs, [DECODE], two_stage=False, span=1)
    strided_out, strided_states = _step(kernels, inputs, [DECODE], two_stage=False, span=2)

    assert torch.equal(alone_out[0], strided_out[0])
    assert torch.equal(alone_states[DECODE.block], strided_states[DECODE.block])
    # The span's token past the row's queries is no row's: a finite zero.
    assert torch.equal(strided_out[1], torch.zeros_like(strided_out[1]))
