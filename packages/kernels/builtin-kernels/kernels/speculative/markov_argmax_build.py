"""Build module of a DSpark Markov chain's greedy step (`markov_argmax.cu`).

The step over a materialized correction: one cubin a kernel, named by the
request's `KERNEL` field.
"""

from evoserve_compile import cuda

#: Each kernel's warps and launch signature.
KERNELS = {
    "evoserve_markov_local_argmax": (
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
    "evoserve_markov_local_argmax_part": (
        8,
        {
            "local_base": "*fp32",
            "local_mk": "*fp32",
            "out_partial": "*i32",
            "shard_stride": "i64",
            "valid_cols": "i64",
            "rank_base": "i64",
            "step": "i64",
            "drafts": "i64",
            "parts": "i64",
        },
    ),
    "evoserve_markov_reduce_parts": (
        1,
        {
            "partial_best": "*i32",
            "out_best": "*i32",
            "parts": "i64",
        },
    ),
}


def compile(request):
    """Compile the kernel the request names into a cubin."""
    name = str(request.field("KERNEL"))
    warps, signature = KERNELS[name]
    rounded = bool(request.fields.get("rounded", False))
    unit = cuda.Unit(
        source=request.package / "markov_argmax.cu",
        standard="c++20",
        definitions={"EVOSERVE_MARKOV_ROUNDED": rounded},
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name, warps=warps, signature=signature, shared=0, pdl=True
        ),
    )
