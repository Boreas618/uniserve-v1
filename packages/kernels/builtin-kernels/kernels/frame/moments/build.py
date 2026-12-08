"""The build module of `frame_moments`' native kernel.

``moments.cu`` is compiled against ATen's headers into ``module.so``, whose
entry ``hlse_launch`` runs one call. The unit reuses ATen's Welford
operator and block reduction from the headers the compile environment's locked
torch distribution installs (``torch/include``), header only: the module links
nothing of torch. Host code is compiled without contraction, so its
expressions round as PyTorch's do. The module states no constant: every extent
and the epsilon travel in the call.
"""

import json

from hlse_compile import cuda, fetch
from hlse_compile.request import Request

#: The module's one translation unit.
SOURCE = "moments.cu"


def compile(request: Request) -> None:
    """Compile ``moments.cu`` into ``module.so``."""
    unit = cuda.Unit(
        source=request.package / SOURCE,
        standard="c++17",
        includes=[fetch.installed("torch", "torch/include")],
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
            "values_pixel": "i64",
            "frames": "i64",
            "pixels": "i64",
            "channels_per_group": "i64",
            "groups": "i64",
            "epsilon": "fp32",
            "mean": "*fp32",
            "rstd": "*fp32",
            "batch": "i64",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
