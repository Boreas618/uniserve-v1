"""Build module for FlashMLA SM100 v41_h64_decode_nonorm (1:1 HLSE port)."""

import json
import pathlib

from hlse_compile import cuda

CUTLASS_ROOT = pathlib.Path(
    "/workspace/dev/baselines/evolving-infra/.venv/lib/python3.12/"
    "site-packages/flashinfer/data/cutlass"
)


def compile(request):
    """Compile flashmla_v41_h64_sm100.cu into `module.so`."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "flashmla_v41_h64_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )
    cutlass_inc = CUTLASS_ROOT / "include"
    cutlass_util = CUTLASS_ROOT / "tools/util/include"
    if not cutlass_inc.is_dir():
        raise SystemExit(f"missing CUTLASS include tree: {cutlass_inc}")

    definitions = {
        "FLASH_MLA_IS_BUILD_ON_CUDA": 1,
        "HLSE_FM_WINDOW": int(request.field("WINDOW")),
        "HLSE_FM_TOPK": int(request.field("TOPK")),
        "HLSE_FM_RATIO": int(request.field("RATIO")),
        "HLSE_FM_PAGE": int(request.field("PAGE")),
        "HLSE_FM_YARN": 1 if bool(request.field("YARN")) else 0,
        "HLSE_FM_FP16": 1 if bool(request.field("FP16")) else 0,
        "HLSE_FM_TMA_GATHER4": 1 if bool(request.field("TMA_GATHER4")) else 0,
    }
    unit = cuda.Unit(
        source=request.package / "flashmla_v41_h64_sm100.cu",
        standard="c++20",
        definitions=definitions,
        includes=[
            request.package / "flashmla",
            cutlass_inc,
            cutlass_util,
        ],
        relaxed_constexpr=True,
        extended_lambda=True,
        suppressed=[39, 161, 174, 177, 186, 445, 549, 940, 3012],
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "q_ptr": "*u8",
            "list_ptr": "*u8",
            "win_plane_ptr": "*u8",
            "src_plane_ptr": "*u8",
            "tables_ptr": "*u8",
            "slots_ptr": "*u8",
            "sink_ptr": "*u8",
            "positions_ptr": "*u8",
            "offsets_ptr": "*u8",
            "freq_ptr": "*u8",
            "out_codes_ptr": "*u8",
            "out_scales_ptr": "*u8",
            "requests": "i64",
            "tokens": "i64",
            "q_row_stride": "i64",
            "width": "i64",
            "pitch": "i64",
            "page_stride": "i64",
            "pages": "i64",
            "window_off": "i64",
            "entry_off": "i64",
            "scale": "fp32",
            "factor": "fp32",
            "low": "fp32",
            "high": "fp32",
            "o_scale_mn_u32": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
