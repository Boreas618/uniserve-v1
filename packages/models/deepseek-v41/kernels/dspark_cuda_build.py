"""Build module for DeepSeek-V4.1 sm_100a CUDA DSpark argmax kernels."""

from uniserve_compile import cuda

KERNELS = {
    "dsv41_dspark_local_argmax": (
        8,
        {
            "local_base": "*fp32",
            "local_mk": "*fp32",
            "out_best": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "step": "i64",
            "drafts": "i64",
        },
    ),
    "dsv41_local_argmax_f32": (
        8,
        {
            "local_logits": "*fp32",
            "out_best": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
        },
    ),
    "dsv41_dspark_reduce_argmax": (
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
        source=request.package / "dspark_cuda.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(name=name, warps=warps, signature=signature, shared=0),
    )
