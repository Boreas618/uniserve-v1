"""Build module for DeepSeek-V4.1 Blackwell sm_100a DeepGEMM MegaMoE."""

import json
import pathlib

from hlse_compile import cuda

DEEP_GEMM_INCLUDE = pathlib.Path(
    "/workspace/dev/baselines/evolving-infra/.venv/lib/python3.12/site-packages/deep_gemm/include"
)


def compile(request):
    """Compile the DeepGEMM SM100 MegaMoE wrapper into `module.so`."""
    if not request.target.tensor_memory:
        raise SystemExit(
            f"mega_moe_sm100 requires a Blackwell target with tcgen05 tensor "
            f"memory, not {request.target.name}"
        )
    if not DEEP_GEMM_INCLUDE.is_dir():
        raise SystemExit(f"missing DeepGEMM include tree: {DEEP_GEMM_INCLUDE}")

    definitions = {
        "DG_MEGA_MAX_TOKENS": int(request.field("max_tokens")),
        "DG_MEGA_HIDDEN": int(request.field("hidden")),
        "DG_MEGA_INTER": int(request.field("inter")),
        "DG_MEGA_EXPERTS": int(request.field("experts")),
        "DG_MEGA_SHARED": int(request.field("shared")),
        "DG_MEGA_TOP": int(request.field("top")),
        "DG_MEGA_RANKS": int(request.field("ranks")),
        "DG_MEGA_SMS": int(request.field("sms")),
        "DG_MEGA_BLOCK_M": int(request.field("block_m")),
        "DG_MEGA_NUM_STAGES": int(request.field("num_stages")),
        "DG_MEGA_RING_TOKENS": int(request.field("ring_tokens")),
        "DG_MEGA_SF_RING_TOKENS": int(request.field("sf_ring_tokens")),
        "DG_MEGA_FP8_COMBINE": int(request.field("fp8_combine")),
    }
    unit = cuda.Unit(
        source=request.package / "mega_moe_sm100.cu",
        standard="c++20",
        definitions=definitions,
        includes=[DEEP_GEMM_INCLUDE],
        relaxed_constexpr=True,
        extended_lambda=True,
        suppressed=[39, 161, 174, 177, 186, 940, 3012],
    )
    cuda.native(request, [unit], libraries=["cuda"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "x_codes_ptr": "*u8",
            "x_scales_ptr": "*u8",
            "ids_ptr": "*u32",
            "weights_ptr": "*fp32",
            "live_ptr": "*u32",
            "l1_weights_ptr": "*u8",
            "l1_scales_ptr": "*u8",
            "l2_weights_ptr": "*u8",
            "l2_scales_ptr": "*u8",
            "shared_l1_weights_ptr": "*u8",
            "shared_l1_scales_ptr": "*u8",
            "shared_l2_weights_ptr": "*u8",
            "shared_l2_scales_ptr": "*u8",
            "out_ptr": "*bf16",
            "sym_unicast": "*u8",
            "sym_peers": "*u8",
            "sym_local": "*u8",
            "region_bytes": "i64",
            "local_bytes": "i64",
            "tokens": "i64",
            "rank": "i64",
            "staged_flags": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
