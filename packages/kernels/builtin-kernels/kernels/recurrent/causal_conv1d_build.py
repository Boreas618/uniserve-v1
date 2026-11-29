"""Build module for native sm_100a CUDA causal_conv1d kernels."""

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
        raise SystemExit(f"unsupported causal_conv1d dtype {dtype_name!r}")
    dtype_code, ptr_ty = DTYPE_INFO[dtype_name]

    width = int(request.field("WIDTH"))
    dilation = int(request.field("DILATION"))
    activation = 1 if bool(request.field("ACTIVATION")) else 0
    kernel_name = str(request.field("KERNEL"))

    unit = cuda.Unit(
        source=request.package / "causal_conv1d_cuda.cu",
        standard="c++20",
        definitions={
            "EVOSERVE_DTYPE": dtype_code,
            "EVOSERVE_WIDTH": width,
            "EVOSERVE_DILATION": dilation,
            "EVOSERVE_ACTIVATION": activation,
        },
    )

    if kernel_name == "causal_conv1d_short":
        warps = 4
        signature = {
            "x_ptr": ptr_ty,
            "weight_ptr": ptr_ty,
            "out_ptr": ptr_ty,
            "offsets_ptr": "*i32",
            "queries_ptr": "*i32",
            "seq_lens_ptr": "*i32",
            "pages_ptr": "*i64",
            "checkpoints_ptr": "*i32",
            "checkpoint_pages_ptr": "*i64",
            "token_pages_ptr": "*i64",
            "state_ptr": ptr_ty,
            "channels": "i32",
            "x_row_stride": "i32",
            "per_token": "i32",
        }
    elif kernel_name == "causal_conv1d_prefill_out":
        warps = 4
        signature = {
            "x_ptr": ptr_ty,
            "weight_ptr": ptr_ty,
            "out_ptr": ptr_ty,
            "offsets_ptr": "*i32",
            "queries_ptr": "*i32",
            "seq_lens_ptr": "*i32",
            "pages_ptr": "*i64",
            "state_ptr": ptr_ty,
            "channels": "i32",
            "x_row_stride": "i32",
            "rows": "i32",
            "tokens": "i32",
        }
    elif kernel_name == "causal_conv1d_prefill_state":
        warps = 8
        signature = {
            "x_ptr": ptr_ty,
            "offsets_ptr": "*i32",
            "queries_ptr": "*i32",
            "seq_lens_ptr": "*i32",
            "pages_ptr": "*i64",
            "checkpoints_ptr": "*i32",
            "checkpoint_pages_ptr": "*i64",
            "state_ptr": ptr_ty,
            "channels": "i32",
            "x_row_stride": "i32",
        }
    else:
        raise SystemExit(f"unknown causal_conv1d kernel {kernel_name!r}")

    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=kernel_name,
            warps=warps,
            signature=signature,
            shared=0,
            pdl=(kernel_name == "causal_conv1d_short"),
            # The convolution weight, a model parameter no kernel of a step
            # writes.
            constant=("weight_ptr",) if "weight_ptr" in signature else (),
        ),
    )
