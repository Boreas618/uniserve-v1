"""Build module for distributed local-top-1 argmax CUDA kernels."""

from hlse_compile import cuda

KERNELS = {
    "hlse_local_argmax_bf16": (
        32,
        {
            "local_logits": "*bf16",
            "out_best": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
        },
    ),
    "hlse_local_argmax_fp16": (
        32,
        {
            "local_logits": "*fp16",
            "out_best": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
        },
    ),
    "hlse_local_argmax_fp32": (
        32,
        {
            "local_logits": "*fp32",
            "out_best": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
        },
    ),
    "hlse_reduce_argmax": (
        1,
        {
            "all_best": "*i32",
            "out_tok": "*u32",
            "rows": "i64",
            "ranks": "i64",
            "vocab": "i64",
        },
    ),
}


def compile(request):
    name = str(request.field("KERNEL"))
    warps, signature = KERNELS[name]
    unit = cuda.Unit(
        source=request.package / "local_argmax_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=warps,
            signature=signature,
            shared=0,
            pdl=request.target.dependent_launch,
        ),
    )
