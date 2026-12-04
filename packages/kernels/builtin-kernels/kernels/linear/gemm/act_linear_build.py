"""Build module for native PDL `relu2` activation + cuBLASLt linear projection.

Compiles `gemm.cpp` (with `HLSE_GEMM_EMBEDDED = 1` so `hlse_gemm::run`
is linked locally without exporting a conflicting `hlse_launch`) alongside
`act_linear.cu` into one `module.so` linked with `cublasLt`.
"""

import json

from hlse_compile import cuda


def compile(request):
    pre_f32 = bool(request.field("HLSE_PRE_INPUT_F32"))
    kxn = bool(request.field("HLSE_KXN"))
    gemm_unit = cuda.Unit(
        source=request.package / "gemm.cpp",
        standard="c++20",
        definitions={
            "HLSE_INPUT_TYPE": "CUDA_R_16BF",
            "HLSE_WEIGHT_TYPE": "CUDA_R_16BF",
            "HLSE_ACCUMULATE_TYPE": "CUBLAS_COMPUTE_32F",
            "HLSE_OUTPUT_TYPE": "CUDA_R_16BF",
            "HLSE_KXN": kxn,
            "HLSE_BIAS": False,
            "HLSE_GEMM_EMBEDDED": True,
        },
    )
    act_unit = cuda.Unit(
        source=request.package / "act_linear.cu",
        standard="c++20",
        definitions={"HLSE_PRE_INPUT_F32": pre_f32},
    )
    cuda.native(request, [gemm_unit, act_unit], libraries=["cublasLt"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "out": "*u8",
            "input": "*u8",
            "weight": "*u8",
            "activated": "*u8",
            "workspace": "*u8",
            "m": "i64",
            "n": "i64",
            "k": "i64",
            "input_row_stride": "i64",
            "weight_row_stride": "i64",
            "out_row_stride": "i64",
            "workspace_bytes": "i64",
            "alpha": "fp32",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
