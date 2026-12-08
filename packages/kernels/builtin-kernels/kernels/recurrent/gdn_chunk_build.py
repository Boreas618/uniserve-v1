"""Build module for the chunked Gated Delta Rule of packed steps.

Requires a target with Hopper+ thread-block clusters and dependent launch
(``request.target.capability >= 90`` and ``request.target.dependent_launch``).

``KERNEL`` names the module's kernel: ``gdn_chunk_kernel`` (the outputs, of
every row or, with ``SPLIT``, of every segment of a split step),
``gdn_chunk_transfer_kernel`` (a split step's transfers and local states) or
``gdn_chunk_fixup_kernel`` (a split step's scan of segment states).
"""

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
KEY_DIM = 128

# The shared memory of `gdn_chunk.cu` for 16-bit operands. `StateTiles`: the
# double-buffered key and value tiles, the staged state, the inverse and merge
# tiles, two `[token][value column]` tiles, then the FP32 per-lane decays and
# β. `OutputTiles` adds the double-buffered query tiles, the scores, a third
# `[token][value column]` tile, the column sums and the squares.
KEY_STRIDE = KEY_DIM + 8
TOKEN_STRIDE = 64 + 8
VALUE_STRIDE = BLOCK_V + 8
STATE_SHARED = 2 * (
    2 * 64 * KEY_STRIDE
    + 2 * 64 * VALUE_STRIDE
    + BLOCK_V * KEY_STRIDE
    + 64 * TOKEN_STRIDE
    + 32 * 40
    + 2 * 64 * VALUE_STRIDE
) + 4 * (64 + 64)
OUTPUT_SHARED = (
    STATE_SHARED
    + 2 * (2 * 64 * KEY_STRIDE + 64 * TOKEN_STRIDE + 64 * VALUE_STRIDE)
    + 4 * (2 * 4 * BLOCK_V + 2 * 64)
)
# `FixupTiles`: two FP32 transfers of rows padded to 132 floats, and the FP32
# state of the CTA's 16 columns.
FIXUP_COLUMNS = 16
FIXUP_SHARED = 4 * (2 * KEY_DIM * (KEY_DIM + 4) + KEY_DIM * FIXUP_COLUMNS)


def _type_name(raw):
    return (raw["type"] if isinstance(raw, dict) else str(raw)).lstrip("*")


def _dtype(request, field, table):
    name = _type_name(request.field(field))
    if name not in table:
        raise SystemExit(f"unsupported gdn_chunk {field} {name!r}")
    return table[name]


def _outputs(request):
    dtype_code, ptr_ty = _dtype(request, "dtype", DTYPE_INFO)
    state_dtype_code, state_ptr_ty = _dtype(
        request, "state_dtype", STATE_DTYPE_INFO
    )
    value_dim = int(request.field("VALUE_DIM"))
    norm = 1 if bool(request.field("NORM")) else 0
    split = 1 if bool(request.field("SPLIT")) else 0
    definitions = {
        "HLSE_DTYPE": dtype_code,
        "HLSE_STATE_DTYPE": state_dtype_code,
        "HLSE_KEY_HEADS": int(request.field("KEY_HEADS")),
        "HLSE_VALUE_HEADS": int(request.field("VALUE_HEADS")),
        "HLSE_VALUE_DIM": value_dim,
        "HLSE_VALUE_ROWS": 1 if bool(request.field("VALUE_ROWS")) else 0,
        "HLSE_NORM": norm,
        "HLSE_SPLIT": split,
    }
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
    if split:
        signature.update(
            {
                "initial_ptr": "*fp32",
                "rows": "i32",
                "segment_tokens": "i32",
            }
        )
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
    kernel = cuda.Kernel(
        name="gdn_chunk_kernel",
        warps=4,
        signature=signature,
        shared=OUTPUT_SHARED,
        pdl=True,
        num_ctas=value_dim // BLOCK_V if norm else 1,
    )
    return definitions, kernel


def _transfer(request):
    dtype_code, ptr_ty = _dtype(request, "dtype", DTYPE_INFO)
    definitions = {
        "HLSE_DTYPE": dtype_code,
        "HLSE_KEY_HEADS": int(request.field("KEY_HEADS")),
        "HLSE_VALUE_HEADS": int(request.field("VALUE_HEADS")),
        "HLSE_VALUE_DIM": int(request.field("VALUE_DIM")),
    }
    signature = {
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
        "transfer_ptr": "*fp32",
        "local_ptr": "*fp32",
        "row_stride": "i32",
        "gate_stride": "i32",
        "rows": "i32",
        "segment_tokens": "i32",
    }
    kernel = cuda.Kernel(
        name="gdn_chunk_transfer_kernel",
        warps=4,
        signature=signature,
        shared=STATE_SHARED,
        pdl=True,
    )
    return definitions, kernel


def _fixup(request):
    state_dtype_code, state_ptr_ty = _dtype(
        request, "state_dtype", STATE_DTYPE_INFO
    )
    definitions = {
        "HLSE_STATE_DTYPE": state_dtype_code,
        "HLSE_VALUE_HEADS": int(request.field("VALUE_HEADS")),
        "HLSE_VALUE_DIM": int(request.field("VALUE_DIM")),
        "HLSE_VALUE_ROWS": 1 if bool(request.field("VALUE_ROWS")) else 0,
    }
    signature = {
        "queries_ptr": "*i32",
        "seq_lens_ptr": "*i32",
        "pages_ptr": "*i64",
        "state_ptr": state_ptr_ty,
        "transfer_ptr": "*fp32",
        "local_ptr": "*fp32",
        "segment_tokens": "i32",
    }
    kernel = cuda.Kernel(
        name="gdn_chunk_fixup_kernel",
        warps=8,
        signature=signature,
        shared=FIXUP_SHARED,
        pdl=True,
    )
    return definitions, kernel


# Each kernel's `HLSE_PASS` and the definitions and launch metadata it
# takes from the request.
KERNELS = {
    "gdn_chunk_kernel": (0, _outputs),
    "gdn_chunk_transfer_kernel": (1, _transfer),
    "gdn_chunk_fixup_kernel": (2, _fixup),
}


def compile(request):
    if request.target.capability < 90 or not request.target.dependent_launch:
        raise SystemExit(
            "gdn_chunk requires compute capability >= 90 with dependent "
            f"launch, not {request.target.name}"
        )
    name = str(request.field("KERNEL"))
    if name not in KERNELS:
        raise SystemExit(f"unknown gdn_chunk kernel {name!r}")
    kernel_pass, build = KERNELS[name]
    definitions, kernel = build(request)
    if kernel.shared > request.target.shared_memory:
        raise SystemExit(
            f"{name} requires {kernel.shared} bytes of shared memory, "
            f"exceeding {request.target.name}'s {request.target.shared_memory}"
        )
    definitions["HLSE_PASS"] = kernel_pass
    unit = cuda.Unit(
        source=request.package / "gdn_chunk.cu",
        standard="c++20",
        definitions=definitions,
    )
    cuda.cubin(request, unit, kernel)
