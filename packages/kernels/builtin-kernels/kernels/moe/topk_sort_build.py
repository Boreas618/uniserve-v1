"""Build module for fused BF16 MoE `topk_softmax` + `sort_routing` kernel."""

from uniserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "topk_sort.cu",
        standard="c++20",
    )
    signature = {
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
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name="uniserve_topk_sort_bf16",
            warps=32,
            signature=signature,
            pdl=True,
        ),
    )
