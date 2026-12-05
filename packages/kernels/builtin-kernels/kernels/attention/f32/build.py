"""The build module of `dense_attention`'s FP32 kernel.

One set of constants -> one module: `dense.cu` compiled with the call's mask
and sequence layout and linked with cuBLASLt into ``module.so``, whose entry
``hlse_launch`` runs one call. The compile cache compiles it by calling
:func:`compile` with the compile request.

The constants are the kernel's (`DenseAttention` and `DenseAttentionVarlen`
in `src/functional.rs`):

- ``mask``: ``causal`` or ``dense``, compiled in as the ``hlse_mask``
  enumerator of that name (``HLSE_MASK``);
- ``sequences``: whether a call carries ``[batch + 1]`` sequence offsets
  (``HLSE_SEQUENCES``); a call without them attends one sequence.

The signature is ``hlse_dense_attention_f32_call`` (``dense.h``): the
attention's fields, then the device memory the products work in (one query
tile's scores and cuBLASLt's workspace), which the caller allocates at the size
the module's plan entry states.
"""

import json

from hlse_compile import cuda
from hlse_compile.request import Request

#: The module's one translation unit.
SOURCE = "dense.cu"


def compile(request: Request) -> None:
    """Compile ``dense.cu`` for the request's constants into ``module.so``."""
    mask = request.field("mask")
    unit = cuda.Unit(
        source=request.package / SOURCE,
        standard="c++17",
        definitions={
            "HLSE_MASK": f"HLSE_MASK_{mask.upper()}",
            "HLSE_SEQUENCES": request.field("sequences"),
        },
    )
    # The two products are cuBLASLt's.
    cuda.native(request, [unit], libraries=["cublasLt"])
    metadata = {
        "name": "hlse_launch",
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
            "workspace": "*u8",
            "workspace_bytes": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
