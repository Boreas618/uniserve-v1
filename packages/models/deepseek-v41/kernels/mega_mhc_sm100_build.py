"""Build module for DeepSeek-V4.1 Blackwell sm_100a DeepGEMM Mega-mHC."""

import json
import pathlib

from hlse_compile import cuda

DEEP_GEMM_INCLUDE = pathlib.Path(
    "/workspace/dev/baselines/evolving-infra/.venv/lib/python3.12/site-packages/deep_gemm/include"
)


def compile(request):
    """Compile the DeepGEMM SM100 Mega-mHC wrapper into `module.so`."""
    if not request.target.tensor_memory:
        raise SystemExit(
            f"mega_mhc_sm100 requires a Blackwell target with tcgen05 tensor "
            f"memory, not {request.target.name}"
        )
    if not DEEP_GEMM_INCLUDE.is_dir():
        raise SystemExit(f"missing DeepGEMM include tree: {DEEP_GEMM_INCLUDE}")

    definitions = {
        "DG_MEGA_MHC_HIDDEN": int(request.field("hidden")),
        "DG_MEGA_MHC_SPLITS": int(request.field("splits")),
        "DG_MEGA_MHC_SMS": int(request.field("sms")),
        "DG_MEGA_MHC_STORE_BF16": int(request.field("store_bf16")),
        "DG_MEGA_MHC_STORE_FP8": int(request.field("store_fp8")),
        "DG_MEGA_MHC_SF_BLOCK_M": int(request.field("sf_block_m")),
    }
    unit = cuda.Unit(
        source=request.package / "mega_mhc_sm100.cu",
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
            "x_ptr": "*bf16",
            "residual_ptr": "*bf16",
            "prev_mix_ptr": "*fp32",
            "post_mix_ptr": "*fp32",
            "comb_mix_ptr": "*fp32",
            "fn_ptr": "*fp32",
            "mix_scales_ptr": "*fp32",
            "mix_bases_ptr": "*fp32",
            "norm_weight_ptr": "*bf16",
            "new_residual_ptr": "*bf16",
            "new_prev_mix_ptr": "*fp32",
            "new_post_mix_ptr": "*fp32",
            "new_comb_mix_ptr": "*fp32",
            "y_bf16_ptr": "*bf16",
            "y_fp8_ptr": "*u8",
            "y_primary_sf_ptr": "*u8",
            "y_shared_sf_ptr": "*u8",
            "scratch_ptr": "*u8",
            "tokens": "i64",
            "prev_stride_bytes": "i64",
            "post_stride_bytes": "i64",
            "comb_stride_bytes": "i64",
            "post_byte_offset": "i64",
            "comb_byte_offset": "i64",
            "y_primary_sf_stride_token": "i64",
            "y_primary_sf_stride_word": "i64",
            "y_shared_sf_stride_word": "i64",
            "y_fp8_byte_offset": "i64",
            "y_primary_sf_byte_offset": "i64",
            "y_shared_sf_byte_offset": "i64",
            "sinkhorn_iters": "i64",
            "hc_norm_eps": "fp32",
            "hc_pre_eps": "fp32",
            "hc_post_scale": "fp32",
            "sinkhorn_eps": "fp32",
            "norm_eps": "fp32",
            "norm_scale": "fp32",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
