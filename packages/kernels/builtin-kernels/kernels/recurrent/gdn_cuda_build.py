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
    single_chunk = 1 if bool(request.fields.get("SINGLE_CHUNK", False)) else 0
    kernel_name = str(request.fields.get("KERNEL", "gdn_recurrent_kernel"))
    fused_conv = kernel_name in (
        "gdn_conv_recurrent_norm_kernel",
        "gdn_conv_recurrent_norm_khead_kernel",
        "gdn_conv_recurrent_norm_smem_kernel",
    )
    fused_norm = fused_conv or kernel_name == "gdn_recurrent_norm_kernel"
    # A fused convolution's cluster holds every CTA of one key head: its
    # value heads, each split over `cluster_v` CTAs. The `khead` kernel runs
    # every value head of a key head inside one CTA with zero cluster sync.
    cluster = 1
    if kernel_name == "gdn_conv_recurrent_norm_kernel":
        cluster = cluster_v * (value_heads // key_heads)
    elif kernel_name == "gdn_conv_recurrent_norm_smem_kernel":
        cluster = value_heads // key_heads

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
            "EVOSERVE_SINGLE_CHUNK": single_chunk,
        },
    )
    if fused_conv:
        # The fused convolution reads and writes two fields of the overwritten
        # context, each through its own view of the device arena: `MATRICES`
        # (`state_ptr`, the state's element type) and `WINDOW`
        # (`conv_state_ptr`, the activations' element type).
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
            "pages_ptr": "*i64",
            "checkpoints_ptr": "*i32",
            "checkpoint_pages_ptr": "*i64",
            "token_pages_ptr": "*i64",
            "state_ptr": state_ptr_ty,
            "conv_pages_ptr": "*i64",
            "conv_checkpoint_pages_ptr": "*i64",
            "conv_token_pages_ptr": "*i64",
            "conv_state_ptr": ptr_ty,
            "out_ptr": ptr_ty,
            "qkv_stride": "i32",
            "gate_stride": "i32",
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
            "pages_ptr": "*i64",
            "checkpoints_ptr": "*i32",
            "checkpoint_pages_ptr": "*i64",
            "token_pages_ptr": "*i64",
            "state_ptr": state_ptr_ty,
            "out_ptr": ptr_ty,
            "row_stride": "i32",
            "gate_stride": "i32",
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
    # The model parameters the kernel reads, which no kernel of a step writes:
    # the decay's logarithm and the time step's bias, and the fused kernels'
    # RMSNorm gain and convolution weight.
    constant = ["a_log_ptr", "dt_bias_ptr"]
    if fused_norm:
        constant.append("norm_weight_ptr")
    if fused_conv:
        constant.append("conv_weight_ptr")
    # FP32 `gdn_conv_recurrent_norm_smem_kernel` places its 64 KiB state matrix
    # in dynamic shared memory (`shared = key_dim * value_dim * 4`) so the
    # launcher raises `MaxDynamicSharedMemory` once at cubin load.
    shared = (
        key_dim * value_dim * 4
        if kernel_name == "gdn_conv_recurrent_norm_smem_kernel"
        and state_dtype_name == "fp32"
        else 0
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=kernel_name,
            warps=8 if fused_norm else 4,
            signature=signature,
            shared=shared,
            pdl=True,
            constant=constant,
            num_ctas=cluster,
        ),
    )
