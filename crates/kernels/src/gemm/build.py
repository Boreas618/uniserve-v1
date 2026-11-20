"""The build module of `gemm`'s cuBLASLt kernel.

One unit of host code, linked with cuBLASLt into a native module.

Every constant the kernel's launch computes is a definition of the unit, by
its own name (`mod.rs`): the cuBLASLt data types and compute type, the weight
order and whether a bias is added.
"""

import json

from uniserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "gemm.cpp",
        standard="c++20",
        definitions=dict(request.fields),
    )
    cuda.native(request, [unit], libraries=["cublasLt"])
    metadata = {
        "name": "uniserve_launch",
        "signature": {
            "out": "*u8",
            "input": "*u8",
            "weight": "*u8",
            "bias": "*u8",
            "m": "i64",
            "n": "i64",
            "k": "i64",
            "input_row_stride": "i64",
            "weight_row_stride": "i64",
            "out_row_stride": "i64",
            "alpha": "fp32",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
