"""Build module for the fused `greedy_sample` CUDA cubin."""

from evoserve_compile import cuda

DTYPE_CODES = {
    "fp32": (0, "*fp32"),
    "bf16": (1, "*bf16"),
    "fp16": (2, "*fp16"),
}


def compile(request):
    raw_dtype = request.field("dtype")
    dtype_name = (
        raw_dtype["type"] if isinstance(raw_dtype, dict) else str(raw_dtype)
    ).lstrip("*")
    extras = int(request.field("extras"))
    history = int(request.field("history"))
    warps = int(request.field("warps"))
    if dtype_name not in DTYPE_CODES:
        raise SystemExit(f"unsupported greedy_sample dtype {dtype_name!r}")
    dtype_code, logits_ty = DTYPE_CODES[dtype_name]

    unit = cuda.Unit(
        source=request.package / "greedy_sample.cu",
        standard="c++20",
        definitions={
            "EVOSERVE_LOGITS_DTYPE": dtype_code,
            "EVOSERVE_EXTRAS": extras,
            "EVOSERVE_HISTORY": history,
            "EVOSERVE_WARPS": warps,
        },
    )
    signature = {
        "logits": logits_ty,
        "counts": "*i32",
        "slots": "*i32",
        "parameters": "*fp32",
        "extras": "*i32",
        "history_ids": "*i32",
        "history_parents": "*i32",
        "bias": "*fp32",
        "adjustments": "*i32",
        "bans": "*i32",
        "out": "*i32",
        "rows": "i64",
        "vocabulary": "i32",
    }
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="evoserve_greedy_sample",
            warps=warps,
            signature=signature,
        ),
    )
