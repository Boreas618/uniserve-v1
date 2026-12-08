"""The build module of `frame_norm_pad`'s native kernel.

``norm_pad.cu`` is compiled into ``module.so``, whose entry
``hlse_launch`` runs one call. Host code is compiled without contraction,
so its expressions round as PyTorch's do. The module states no constant: the
storage order, the normalization branch and every extent travel in the call.
"""

import json

from hlse_compile import cuda
from hlse_compile.request import Request

#: The module's one translation unit.
SOURCE = "norm_pad.cu"


def compile(request: Request) -> None:
    """Compile ``norm_pad.cu`` into ``module.so``."""
    unit = cuda.Unit(
        source=request.package / SOURCE,
        standard="c++17",
        host_contraction=False,
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "values": "*fp32",
            "values_batch": "i64",
            "values_channel": "i64",
            "values_frame": "i64",
            "mean": "*fp32",
            "rstd": "*fp32",
            "weight": "*fp32",
            "bias": "*fp32",
            "out": "*fp32",
            "out_batch": "i64",
            "out_channel": "i64",
            "out_frame": "i64",
            "out_height": "i64",
            "out_width": "i64",
            "channels": "i64",
            "frames": "i64",
            "height": "i64",
            "width": "i64",
            "out_frames": "i64",
            "out_rows": "i64",
            "out_columns": "i64",
            "channels_per_group": "i64",
            "groups": "i64",
            "top": "i64",
            "left": "i64",
            "front": "i64",
            "reflect": "i32",
            "normalization": "i32",
            "batch": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
