"""Build module for the fused 1-kernel cooperative PDL `hyper_connection_mixer`.

One unit compiled into a native module whose C entry dispatches `small<1>`
(`tokens == 1`), `small<4>` (`2 <= tokens <= 4`), or `large`
(`5 <= tokens <= 128`) for `C = 4, H = 2560, rank = 320` BF16 readout mixers.
"""

import json

from evoserve_compile import cuda


def compile(request):
    unit = cuda.Unit(
        source=request.package / "hyper_mixer.cu",
        standard="c++20",
    )
    cuda.native(request, [unit])
    # Fields of `evoserve_hyper_mixer_call` in declaration order; the compile
    # base packs arguments by this signature and appends the error buffer.
    metadata = {
        "name": "evoserve_launch",
        "signature": {
            "streams": "*u8",
            "norm_w": "*u8",
            "down_w": "*u8",
            "up_w": "*u8",
            "norm_buf": "*u8",
            "partial_buf": "*u8",
            "low_buf": "*u8",
            "out": "*u8",
            "eps": "fp32",
            "tokens": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
