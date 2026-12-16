"""Build module for DeepSeek-V4.1 sm_100a 2SM DeepGEMM dense/batched linear."""

import json
import pathlib

from hlse_compile import cuda

DEEP_GEMM_INCLUDE = pathlib.Path(
    "/workspace/dev/baselines/evolving-infra/.venv/lib/python3.12/"
    "site-packages/deep_gemm/include"
)


def compile(request):
    """Compile the DeepGEMM SM100 2SM linear wrapper into `module.so`."""
    if not request.target.tensor_memory:
        raise SystemExit(
            "deepgemm_linear_sm100 requires a Blackwell target with tcgen05 "
            f"tensor memory, not {request.target.name}"
        )
    if not DEEP_GEMM_INCLUDE.is_dir():
        raise SystemExit(f"missing DeepGEMM include tree: {DEEP_GEMM_INCLUDE}")

    definitions = {
        "DG_LINEAR_SMS": int(request.field("sms")),
    }
    unit = cuda.Unit(
        source=request.package / "deepgemm_linear_sm100.cu",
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
            "a_codes_ptr": "*u8",
            "a_scales_ptr": "*u8",
            "b_codes_ptr": "*u8",
            "b_scales_ptr": "*u8",
            "sfa_scratch_ptr": "*u8",
            "aux_ptr": "*u8",
            "out_ptr": "*u8",
            "out_scales_ptr": "*u8",
            "m": "i64",
            "n": "i64",
            "k": "i64",
            "groups": "i64",
            "a_scale_layout": "i64",
            "op": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
