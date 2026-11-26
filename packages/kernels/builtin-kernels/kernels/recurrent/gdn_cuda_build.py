"""Build module for native sm_100a CUDA recurrent Gated Delta Rule kernels."""

from evoserve_compile import cuda

DTYPE_INFO = {
    "fp32": (0, "*fp32"),
    "bf16": (1, "*bf16"),
    "fp16": (2, "*fp16"),
}


def compile(request):
    raw_dtype = request.field("dtype")
    dtype_name = (
        raw_dtype["type"] if isinstance(raw_dtype, dict) else str(raw_dtype)
    ).lstrip("*")
    if dtype_name not in DTYPE_INFO:
        raise SystemExit(f"unsupported gdn_recurrent dtype {dtype_name!r}")
    dtype_code, ptr_ty = DTYPE_INFO[dtype_name]

    raw_state_dtype = request.field("state_dtype")
    state_dtype_name = (
        raw_state_dtype["type"]
        if isinstance(raw_state_dtype, dict)
        else str(raw_state_dtype)
    ).lstrip("*")
    if state_dtype_name not in ("fp32", "bf16"):
        raise SystemExit(
            f"unsupported gdn_recurrent state_dtype {state_dtype_name!r}"
        )
    state_dtype_code, state_ptr_ty = DTYPE_INFO[state_dtype_name]

    key_heads = int(request.field("KEY_HEADS"))
    value_heads = int(request.field("VALUE_HEADS"))
    key_dim = int(request.field("KEY_DIM"))
    value_dim = int(request.field("VALUE_DIM"))
    tile_v = int(request.field("TILE_V"))
    value_rows = 1 if bool(request.field("VALUE_ROWS")) else 0
    cluster_v = int(request.fields.get("CLUSTER_V", 1))
    kernel_name = str(request.fields.get("KERNEL", "gdn_recurrent_kernel"))
    fused_conv = kernel_name in (
        "gdn_conv_recurrent_norm_kernel",
        "gdn_conv_recurrent_norm_cluster_kernel",
    )
    fused_norm = fused_conv or kernel_name == "gdn_recurrent_norm_kernel"

    unit = cuda.Unit(
        source=request.package / "gdn_cuda.cu",
        standard="c++20",
        definitions={
            "EVOSERVE_DTYPE": dtype_code,
            "EVOSERVE_STATE_DTYPE": state_dtype_code,
            "EVOSERVE_KEY_HEADS": key_heads,
            "EVOSERVE_VALUE_HEADS": value_heads,
            "EVOSERVE_KEY_DIM": key_dim,
            "EVOSERVE_VALUE_DIM": value_dim,
            "EVOSERVE_TILE_V": tile_v,
            "EVOSERVE_VALUE_ROWS": value_rows,
            "EVOSERVE_CLUSTER_V": cluster_v,
        },
    )
    if fused_conv:
        signature = {
            "qkv_ptr": ptr_ty,
            "conv_weight_ptr": ptr_ty,
            "a_ptr": ptr_ty,
            "b_ptr": ptr_ty,
            "a_log_ptr": ptr_ty,
            "dt_bias_ptr": ptr_ty,
            "offsets_ptr": "*i32",
            "queries_ptr": "*i32",
            "seq_lens_ptr": "*i32",
            "blocks_ptr": "*i32",
            "checkpoints_ptr": "*i32",
            "checkpoint_blocks_ptr": "*i32",
            "token_blocks_ptr": "*i32",
            "state_ptr": state_ptr_ty,
            "conv_blocks_ptr": "*i32",
            "conv_checkpoint_blocks_ptr": "*i32",
            "conv_token_blocks_ptr": "*i32",
            "conv_state_ptr": ptr_ty,
            "out_ptr": ptr_ty,
            "qkv_stride": "i32",
            "gate_stride": "i32",
            "block_stride": "i64",
            "conv_block_stride": "i64",
            "scale": "fp32",
            "per_token": "i32",
            "conv_per_token": "i32",
            "recurrent_tokens": "i32",
            "tokens": "i32",
            "z_ptr": ptr_ty,
            "norm_weight_ptr": ptr_ty,
            "z_stride": "i32",
            "norm_eps": "fp32",
            "sigmoid_gate": "i32",
        }
    else:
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
            "blocks_ptr": "*i32",
            "checkpoints_ptr": "*i32",
            "checkpoint_blocks_ptr": "*i32",
            "token_blocks_ptr": "*i32",
            "state_ptr": state_ptr_ty,
            "out_ptr": ptr_ty,
            "row_stride": "i32",
            "gate_stride": "i32",
            "block_stride": "i64",
            "scale": "fp32",
            "per_token": "i32",
            "recurrent_tokens": "i32",
            "tokens": "i32",
        }
        if fused_norm:
            signature.update(
                {
                    "z_ptr": ptr_ty,
                    "norm_weight_ptr": ptr_ty,
                    "z_stride": "i32",
                    "norm_eps": "fp32",
                    "sigmoid_gate": "i32",
                }
            )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=kernel_name,
            warps=8 if fused_norm else 4,
            signature=signature,
            shared=0,
            pdl=True,
            num_ctas=cluster_v,
        ),
    )
