"""The build module of the range markers' kernels: one CUDA unit compiled into
the cubin of the kernel the constant `function` names.

`stamp` is a range marker, launched at the entry and the exit of a model module
and around each step; `clock` reads the device's `%globaltimer` into one word of
pinned host storage, for a calibration against the host's clocks. Both run one
thread of one warp and take no shared memory (`range_marker.cu`).
"""

from uniserve_compile import cuda

#: Each kernel's symbol and its parameters in launch order, as a module's
#: signature spells them.
KERNELS = {
    "stamp": (
        "uniserve_range_marker",
        {
            "switches": "*u32",
            "klass": "u32",
            "marker": "u32",
            "cell": "*u32",
            "mark": "u32",
            "step": "u32",
            "counter": "*u64",
            "written": "*u32",
            "stamps": "*u64",
            "filled": "*u64",
            "shift": "u32",
        },
    ),
    "clock": ("uniserve_clock", {"out": "*u64"}),
}


def compile(request):
    function = request.field("function")
    if function not in KERNELS:
        raise SystemExit(f"{request.key}: no range marker kernel is {function!r}")
    name, signature = KERNELS[function]
    unit = cuda.Unit(source=request.package / "range_marker.cu", standard="c++20")
    cuda.cubin(request, unit, cuda.Kernel(name=name, warps=1, signature=signature))
