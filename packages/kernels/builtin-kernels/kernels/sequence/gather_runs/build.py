"""The build module of the gather of runs: one CUDA unit compiled into the cubin of the entry
point the constant `function` names, each moving runs in units of its width (`gather_runs.cu`).

The engine converts a weight between two layouts with it on the device
(`backends/engine/src/memory/convert.rs`).
"""

from evoserve_compile import cuda

#: Each entry point by the width of the unit it moves, and the parameters every one takes, in
#: launch order, as a module's signature spells them.
FUNCTIONS = {
    "u128": "evoserve_gather_runs_u128",
    "u32": "evoserve_gather_runs_u32",
    "u8": "evoserve_gather_runs_u8",
}
SIGNATURE = {
    "index": "*u32",
    "source": "*u8",
    "target": "*u8",
    "runs": "i64",
    "run_bytes": "i64",
    "input": "i64",
    "output": "i64",
    "matrices": "i64",
}


def compile(request):
    function = request.field("function")
    if function not in FUNCTIONS:
        raise SystemExit(f"{request.key}: no gather of runs moves units of {function!r}")
    unit = cuda.Unit(source=request.package / "gather_runs.cu", standard="c++20")
    cuda.cubin(
        request,
        unit,
        cuda.Kernel(name=FUNCTIONS[function], warps=8, signature=SIGNATURE, shared=0),
    )
