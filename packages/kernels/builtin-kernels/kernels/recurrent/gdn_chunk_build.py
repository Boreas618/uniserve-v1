"""Build module for the sm_100a chunked Gated Delta Rule of packed steps."""

from hlse_compile import cuda

DTYPE_INFO = {
    "bf16": (1, "*bf16"),
    "fp16": (2, "*fp16"),
}
STATE_DTYPE_INFO = {
    "fp32": (0, "*fp32"),
    "bf16": (1, "*bf16"),
}

# Each value block of a CTA holds 32 columns; the norm's cluster joins every
# block of one head and row.
BLOCK_V = 32

# `sizeof(Shared)` in `gdn_chunk.cu` for 16-bit operands: the double-buffered
# query, key and value tiles, the staged state, the inverse, scores and merge
# tiles, the three `[token][value column]` tiles, then the FP32 per-lane
# decays, β, column sums and squares.
KEY_STRIDE = 128 + 8
TOKEN_STRIDE = 64 + 8
VALUE_STRIDE = BLOCK_V + 8
SHARED = 2 * (
    2 * 64 * KEY_STRIDE * 2
    + 2 * 64 * VALUE_STRIDE
    + BLOCK_V * KEY_STRIDE
    + 2 * 64 * TOKEN_STRIDE
    + 32 * 40
    + 3 * 64 * VALUE_STRIDE
) + 4 * (64 + 64 + 2 * 4 * BLOCK_V + 2 * 64)


def _type_name(raw):
    return (raw["type"] if isinstance(raw, dict) else str(raw)).lstrip("*")


def compile(request):
    dtype_name = _type_name(request.field("dtype"))
    if dtype_name not in DTYPE_INFO:
        raise SystemExit(f"unsupported gdn_chunk dtype {dtype_name!r}")
    dtype_code, ptr_ty = DTYPE_INFO[dtype_name]

    state_dtype_name = _type_name(request.field("state_dtype"))
    if state_dtype_name not in STATE_DTYPE_INFO:
        raise SystemExit(
            f"unsupported gdn_chunk state_dtype {state_dtype_name!r}"
        )
    state_dtype_code, state_ptr_ty = STATE_DTYPE_INFO[state_dtype_name]

    key_heads = int(request.field("KEY_HEADS"))
    value_heads = int(request.field("VALUE_HEADS"))
    value_dim = int(request.field("VALUE_DIM"))
    value_rows = 1 if bool(request.field("VALUE_ROWS")) else 0
    norm = 1 if bool(request.field("NORM")) else 0

    unit = cuda.Unit(
        source=request.package / "gdn_chunk.cu",
        standard="c++20",
        definitions={
            "HLSE_DTYPE": dtype_code,
            "HLSE_STATE_DTYPE": state_dtype_code,
            "HLSE_KEY_HEADS": key_heads,
            "HLSE_VALUE_HEADS": value_heads,
            "HLSE_VALUE_DIM": value_dim,
            "HLSE_VALUE_ROWS": value_rows,
            "HLSE_NORM": norm,
        },
    )
    signature = {
        "query_ptr": ptr_ty,
        "key_ptr": ptr_ty,
        "value_ptr": ptr_ty,
        "a_ptr": ptr_ty,
        "b_ptr": ptr_ty,
        "a_log_ptr": ptr_ty,
        "dt_bias_ptr": ptr_ty,
        "offsets_ptr": "*i32",
        "queries_ptr": "*i32",
        "seq_lens_ptr": "*i32",
        "pages_ptr": "*i64",
        "checkpoints_ptr": "*i32",
        "checkpoint_pages_ptr": "*i64",
        "state_ptr": state_ptr_ty,
        "out_ptr": ptr_ty,
        "row_stride": "i32",
        "gate_stride": "i32",
        "scale": "fp32",
        "tokens": "i32",
    }
    # The model parameters the kernel reads before `griddepcontrol.wait`,
    # which no kernel of a step writes.
    constant = ["a_log_ptr", "dt_bias_ptr"]
    if norm:
        signature.update(
            {
                "z_ptr": ptr_ty,
                "norm_weight_ptr": ptr_ty,
                "z_stride": "i32",
                "norm_eps": "fp32",
                "sigmoid_gate": "i32",
            }
        )
        constant.append("norm_weight_ptr")
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="gdn_chunk_kernel",
            warps=4,
            signature=signature,
            shared=SHARED,
            pdl=True,
            constant=constant,
            num_ctas=value_dim // BLOCK_V if norm else 1,
        ),
    )
