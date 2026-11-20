"""Build module for DeepSeek-V4.1 sm_100a CUDA 128K radix top-k kernels."""

from uniserve_compile import cuda

SIGNATURES = {
    "dsv41_select_topk_full": {
        "scores": "*u32",
        "slots": "*i32",
        "positions": "*i32",
        "offsets": "*i32",
        "out": "*i32",
        "q_offset": "i64",
        "requests": "i64",
        "tokens": "i64",
        "capacity": "i64",
    },
    "dsv41_select_candidate_blocks": {
        "scores": "*u32",
        "block_scores": "*u32",
        "slots": "*i32",
        "positions": "*i32",
        "offsets": "*i32",
        "out": "*i32",
        "q_offset": "i64",
        "requests": "i64",
        "tokens": "i64",
        "capacity": "i64",
        "max_blocks": "i64",
    },
    "dsv41_select_topk_and_blocks": {
        "scores": "*u32",
        "block_scores": "*u32",
        "slots": "*i32",
        "positions": "*i32",
        "offsets": "*i32",
        "out_topk": "*i32",
        "out_cands": "*i32",
        "q_offset": "i64",
        "requests": "i64",
        "tokens": "i64",
        "capacity": "i64",
        "max_blocks": "i64",
    },
    "dsv41_select_topk_candidates": {
        "scores": "*u32",
        "candidates": "*i32",
        "slots": "*i32",
        "positions": "*i32",
        "offsets": "*i32",
        "out": "*i32",
        "requests": "i64",
        "tokens": "i64",
        "capacity": "i64",
    },
    "dsv41_select_topk_full_blkmax_v2": {
        "scores": "*u32",
        "blk_max": "*u32",
        "slots": "*i32",
        "positions": "*i32",
        "out": "*i32",
        "q_offset": "i64",
        "capacity": "i64",
        "max_blocks": "i64",
    },
    "dsv41_select_candidate_blocks_blkmax_v2": {
        "blk_max": "*u32",
        "slots": "*i32",
        "positions": "*i32",
        "out": "*i32",
        "q_offset": "i64",
        "capacity": "i64",
        "max_blocks": "i64",
    },
}

WARPS = {
    "dsv41_select_topk_full": 32,
    "dsv41_select_candidate_blocks": 32,
    "dsv41_select_topk_and_blocks": 32,
    "dsv41_select_topk_candidates": 32,
    "dsv41_select_topk_full_blkmax_v2": 16,
    "dsv41_select_candidate_blocks_blkmax_v2": 16,
}


def compile(request):
    name = str(request.field("KERNEL"))
    signature = SIGNATURES[name]
    definitions = {
        "DSV41_RATIO": int(request.fields.get("RATIO", 1)),
        "DSV41_TOPK": int(request.fields.get("TOPK", 2048)),
        "DSV41_CBLOCK": int(request.fields.get("CBLOCK", 8)),
        "DSV41_TOPK_BLOCKS": int(request.fields.get("TOPK_BLOCKS", 2048)),
    }
    if name == "dsv41_select_topk_full_blkmax_v2":
        definitions["UNISERVE_KERNEL_BLKMAX_V2"] = 1
        definitions["UNISERVE_KERNEL_SELECT_TOPK_FULL_BLKMAX"] = 1
    elif name == "dsv41_select_candidate_blocks_blkmax_v2":
        definitions["UNISERVE_KERNEL_BLKMAX_V2"] = 1
        definitions["UNISERVE_KERNEL_SELECT_CANDIDATE_BLOCKS_BLKMAX"] = 1
    shared = 77824 if name == "dsv41_select_topk_and_blocks" else 0
    unit = cuda.Unit(
        source=request.package / "radix_topk.cu",
        standard="c++20",
        definitions=definitions,
    )
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(
            name=name, warps=WARPS[name], signature=signature, shared=shared
        ),
    )
