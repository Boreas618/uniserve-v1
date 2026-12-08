"""Build module for native PDL CUDA `commit` and `commit_distributions`."""

from hlse_compile import cuda

COMMIT_SIGNATURE = {
    "rows": "*u32",
    "sampled": "*u32",
    "tokens": "*u32",
    "commit_flags": "*u32",
    "proposal": "*u32",
    "proposal_parents": "*i32",
    "positions": "*i32",
    "drawn": "*i32",
    "parents": "*i32",
    "ids": "*u32",
    "lengths": "*i32",
    "future": "*u32",
    "future_parents": "*i32",
    "logical": "*i32",
    "sampling": "*i32",
    "penalties": "*i32",
    "history": "*u32",
    "committed": "*u32",
    "rotation": "*u32",
    "cache_from": "*i32",
    "cache_into": "*i32",
    "slots": "i64",
    "token_count": "i64",
    "logit_count": "i64",
    "vocabulary": "i64",
    "width": "i32",
    "stands_all": "i32",
    "proposal_cols": "i32",
    "history_len": "i32",
    "ring": "i32",
}

DISTRIBUTIONS_SIGNATURE = {
    "rows": "*u32",
    "sampled": "*u32",
    "committed": "*u32",
    "proposal_distributions": "*fp32",
    "distributions": "*fp32",
    "slots": "i64",
    "vocabulary": "i64",
    "width": "i64",
    "proposal_cols": "i64",
    "block_elems": "i64",
}

KERNELS = {
    "hlse_commit": (1, COMMIT_SIGNATURE),
    "hlse_commit_distributions": (8, DISTRIBUTIONS_SIGNATURE),
}


def compile(request):
    name = str(request.field("KERNEL"))
    spec = KERNELS.get(name)
    if spec is None:
        raise ValueError(f"unknown commit CUDA kernel: {name}")
    warps, signature = spec
    unit = cuda.Unit(
        source=request.package / "commit.cu",
        standard="c++17",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=warps,
            signature=signature,
            shared=0,
            pdl=True,
        ),
    )
