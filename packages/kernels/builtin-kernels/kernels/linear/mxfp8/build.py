"""Build module for `mxfp8_gemm`'s CUDA 13 cuBLASLt native kernel."""

import json

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "mxfp8_gemm.cu",
        standard="c++17",
        cuda=True,
        definitions=dict(request.fields),
    )
    cuda.native(request, [unit], libraries=["cublasLt"])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "out": "*u8",
            "codes": "*u8",
            "a_scale": "*u8",
            "weight": "*u8",
            "w_scale": "*u8",
            "m": "i64",
            "n": "i64",
            "k": "i64",
            "groups": "i64",
            "a_row_stride": "i64",
            "a_scale_stride": "i64",
            "w_scale_block_n": "i64",
            "out_row_stride": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
