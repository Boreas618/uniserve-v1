"""Build module for DeepSeek-V4.1 sm_100a DeepGEMM MQA + DeepSelect BF16."""

import json
import pathlib

from hlse_compile import cuda

DEEP_GEMM_INCLUDE = pathlib.Path(
    "/workspace/dev/baselines/evolving-infra/.venv/lib/python3.12/"
    "site-packages/deep_gemm/include"
)
DEEP_SELECT_VENDOR = pathlib.Path(
    "/workspace/dev/baselines/evolving-infra/evolving_infra/engine/"
    "decoupled_engine/kernels/jit/csrc/deep_select/vendor"
)
KERUTILS_INCLUDE = DEEP_SELECT_VENDOR / "3rdparty/kerutils/include"


def compile(request):
    """Compile DeepGEMM SM100 MQA logits + DeepSelect BF16 top-k."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "deepgemm_indexer_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )
    if not DEEP_GEMM_INCLUDE.is_dir():
        raise SystemExit(f"missing DeepGEMM include tree: {DEEP_GEMM_INCLUDE}")
    if not DEEP_SELECT_VENDOR.is_dir():
        raise SystemExit(
            f"missing DeepSelect vendor tree: {DEEP_SELECT_VENDOR}"
        )

    mqa_unit = cuda.Unit(
        source=request.package / "deepgemm_mqa_logits_sm100.cu",
        standard="c++20",
        definitions={"DG_INDEXER_SMS": int(request.field("sms"))},
        includes=[DEEP_GEMM_INCLUDE],
        relaxed_constexpr=True,
        extended_lambda=True,
        suppressed=[39, 161, 174, 177, 186, 940, 3012],
    )
    topk_unit = cuda.Unit(
        source=request.package / "deepselect_topk_sm100.cu",
        standard="c++20",
        includes=[DEEP_GEMM_INCLUDE, DEEP_SELECT_VENDOR, KERUTILS_INCLUDE],
        relaxed_constexpr=True,
        extended_lambda=True,
        suppressed=[39, 161, 174, 177, 186, 940, 3012],
    )
    cuda.native(request, [mqa_unit, topk_unit], libraries=["cuda"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "q_codes_ptr": "*u8",
            "q_scales_ptr": "*u8",
            "weights_ptr": "*bf16",
            "src_plane_ptr": "*bf16",
            "tables_ptr": "*i32",
            "slots_ptr": "*i64",
            "positions_ptr": "*i32",
            "offsets_ptr": "*i32",
            "candidates_ptr": "*i32",
            "meta_ptr": "*u8",
            "vis_lens_ptr": "*i32",
            "scores_ptr": "*bf16",
            "blk_max_ptr": "*u32",
            "out_ptr": "*i32",
            "total_pages": "i64",
            "q_offset": "i64",
            "q_count": "i64",
            "requests": "i64",
            "tokens": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "key_off": "i64",
            "capacity": "i64",
            "score_stride": "i64",
            "max_blocks": "i64",
            "ratio": "i64",
            "topk": "i64",
            "op": "i64",
            "flags": "i64",
            "scale": "fp32",
            "_pad": "fp32",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
