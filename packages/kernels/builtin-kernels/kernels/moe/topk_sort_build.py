"""Build module for fused 8-CTA cluster BF16 MoE topk_softmax + sort."""

from evoserve_compile import cuda

#: Kernel name -> warps per CTA (all run as an 8-CTA hardware cluster).
KERNELS = {
    "evoserve_topk_sort_32_bf16": 8,
    "evoserve_topk_sort_64_bf16": 8,
    "evoserve_topk_sort_128_bf16": 16,
    "evoserve_topk_sort_256_bf16": 32,
}

SIGNATURE = {
    "scores": "*bf16",
    "map": "*i32",
    "live": "*i32",
    "load": "*u64",
    "weights": "*fp32",
    "tile_to_expert": "*i32",
    "tile_to_limit": "*i32",
    "expanded_to_permuted": "*i32",
    "permuted_to_expanded": "*i32",
    "permuted_to_token": "*i32",
    "total_padded_tokens": "*i32",
    "num_non_exiting_tiles": "*i32",
    "row_stride": "i64",
    "tokens": "i32",
    "local_experts": "i32",
    "local_offset": "i32",
    "tile_tokens": "i32",
}


def compile(request):
    name = str(request.fields.get("KERNEL", "evoserve_topk_sort_64_bf16"))
    if name not in KERNELS:
        raise ValueError(f"unknown topk_sort kernel: {name}")
    unit = cuda.Unit(
        source=request.package / "topk_sort.cu",
        standard="c++20",
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name,
            warps=KERNELS[name],
            signature=SIGNATURE,
            shared=0,
            pdl=True,
            num_ctas=8,
        ),
    )
