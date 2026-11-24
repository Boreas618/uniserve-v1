"""The build module of `dense_attention`'s FlashAttention-4 kernel.

One set of constants, one module. The constants are the kernel's
(`DenseAttention` and `DenseAttentionVarlen` in `src/functional.rs`): the
element type (``dtype``), the
head width, the query and key-value head counts and the mask (``causal`` or
``dense``). The extents of a call (batch, tokens,
offsets, the longest query sequence) and the softmax scale are runtime words of
the module, and the source's tuning data states the forward pass's
configuration (:mod:`fa4`).
"""

import json

import cutlass
import fa4
from evoserve_compile import cute_dsl as driver

#: The tuning data that configures the forward pass, relative to the workspace.
TUNING = "forward.toml"

#: The entry unit, which defines the module's C entry.
ENTRY = "entry.cpp"

#: The alignment, in bytes, of the packed operands' bases (FA4's 16-byte
#: copies) and of the offset tables'.
OPERAND_ALIGN = 16
OFFSETS_ALIGN = 4

#: Positional launch ABI matching ``evoserve_dense_attention_call``
#: (``evoserve_dense_attention.h``).
METADATA = {
    "name": "evoserve_launch",
    "signature": {
        "out": "*u8",
        "query": "*u8",
        "key": "*u8",
        "value": "*u8",
        "cu_seq_lens_q": "*i32",
        "cu_seq_lens_k": "*i32",
        "batch": "i64",
        "q_tokens": "i64",
        "kv_tokens": "i64",
        "max_q_len": "i64",
        "q_heads": "i64",
        "kv_heads": "i64",
        "head_dim": "i64",
        "q_stride_tokens": "i64",
        "q_stride_heads": "i64",
        "kv_stride_tokens": "i64",
        "kv_stride_heads": "i64",
        "o_stride_tokens": "i64",
        "o_stride_heads": "i64",
        "scale": "fp64",
        "window_left": "i64=-1",
        "causal": "i64",
        "dtype_query": "i64",
        "dtype_key_value": "i64",
        "dtype_output": "i64",
    },
    "error_bytes": 512,
}


def spec(request):
    """The compilation of one set of the kernel's constants."""
    request.output.mkdir(parents=True, exist_ok=True)
    (request.output / "metadata.json").write_text(
        json.dumps(METADATA, indent=2)
    )
    element = fa4.DTYPES[request.field("dtype")]
    # The query, key, value and output are packed `[tokens, heads, head_dim]`
    # with the head width contiguous; the offset tables are `[batch + 1]`.
    operands = [driver.tensor(element, 3, 2, OPERAND_ALIGN) for _ in range(4)]
    offsets = [
        driver.tensor(cutlass.Int32, 1, 0, OFFSETS_ALIGN) for _ in range(2)
    ]
    launcher = fa4.DenseForward(
        fa4.forward_kernel(request.fields, request.tuned(TUNING))
    )
    return {
        "name": fa4.NAME,
        "unit": ENTRY,
        "compile": driver.kernel(
            launcher,
            [
                *operands,
                driver.scalar(cutlass.Float32),
                *offsets,
                driver.scalar(cutlass.Int32),
            ],
            {},
        ),
    }
