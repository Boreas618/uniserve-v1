"""The build module of `conv`'s cuDNN kernel.

``conv.cu`` is compiled against cuDNN's headers and linked with its library
into ``module.so``, whose entry ``hlse_launch`` runs one call.

The constants are the kernel's (`builtin-kernels`, `launch_conv`): cuDNN's
data types of the input, the filter and the output, defined by their own names
(``HLSE_CONV_INPUT``, ``HLSE_CONV_WEIGHT``, ``HLSE_CONV_OUTPUT``).
Every extent, the window, the groups, the direction, the bias, the TF32
permission and the storage order travel in the call, and so does the device
memory the convolution works in, which the caller allocates: the engine's
workspace and a staged call's FP32 buffers (``conv.h``).
"""

import json

from hlse_compile import cuda
from hlse_compile.request import Request

#: The module's one translation unit.
SOURCE = "conv.cu"


def compile(request: Request) -> None:
    """Compile ``conv.cu`` for the request's element types."""
    unit = cuda.Unit(
        source=request.package / SOURCE,
        standard="c++17",
        definitions=dict(request.fields),
    )
    cuda.native(request, [unit], libraries=["cudnn"])
    metadata = {
        "name": "hlse_launch",
        "signature": {
            "out": "*u8",
            "input": "*u8",
            "weight": "*u8",
            "bias": "*u8",
            "input_shape_0": "i64",
            "input_shape_1": "i64",
            "input_shape_2": "i64",
            "input_shape_3": "i64",
            "input_shape_4": "i64",
            "weight_shape_0": "i64",
            "weight_shape_1": "i64",
            "weight_shape_2": "i64",
            "weight_shape_3": "i64",
            "weight_shape_4": "i64",
            "out_shape_0": "i64",
            "out_shape_1": "i64",
            "out_shape_2": "i64",
            "out_shape_3": "i64",
            "out_shape_4": "i64",
            "kernel_0": "i32",
            "kernel_1": "i32",
            "kernel_2": "i32",
            "stride_0": "i32",
            "stride_1": "i32",
            "stride_2": "i32",
            "padding_0": "i32",
            "padding_1": "i32",
            "padding_2": "i32",
            "dilation_0": "i32",
            "dilation_1": "i32",
            "dilation_2": "i32",
            "groups": "i32",
            "transposed": "i32",
            "tf32": "i32",
            "channels_last": "i32",
            "workspace": "*u8",
            "workspace_bytes": "i64",
            "wide_input": "*u8",
            "wide_weight": "*u8",
            "sum": "*u8",
        },
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
