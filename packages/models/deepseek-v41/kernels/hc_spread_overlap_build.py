"""Build module for DeepSeek-V4.1's hyper-connection spread on an aux stream.

One native module: `hc_mix_sm100` (width-split exact-FP32 mix projection),
`hc_mix_weights_sm100` (Sinkhorn weights), and their C entry, which forks a
per-stream auxiliary stream, launches both there, and joins the main stream
before the block that reads the weights (`hc_spread_overlap_sm100.cu`).
"""

import json

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "hc_spread_overlap_sm100.cu",
        standard="c++17",
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "x": "*bf16",
            "weight": "*fp32",
            "scale": "*fp32",
            "base": "*fp32",
            "partial": "*fp32",
            "out": "*fp32",
            "tokens": "i64",
            "width": "i64",
            "chunk": "i64",
            "runs": "i64",
            "iterations": "i64",
            "norm_eps": "fp32",
            "eps": "fp32",
            "phase": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
