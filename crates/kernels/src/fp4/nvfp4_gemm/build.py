"""The build module of `nvfp4_gemm`'s CuTe DSL kernel.

One set of constants -> one module.

The constants are the output's element type and the problem's three extents
(``m``, ``n``, ``k``), which the kernel's launch computes (``mod.rs``); the
build refuses a problem of other than whole tiles. The product is a dense
``[m, n]`` tile product over packed E2M1 operands with E4M3 block scales in the
128x4 swizzle, so one module covers exactly the problem size its constants
name.

The kernel is CUTLASS's tutorial NVFP4 GEMM, the ``cutlass-nvfp4-gemm`` pin,
with ``nvfp4_gemm.patch`` applied to a staged copy (:func:`kernels`). The CTA's
tile is the kernel's choice: 128 rows by 256 columns of the product and 256
elements of the contraction, the smallest tile CUTLASS's block-scaled FP4
instruction pair forms. ``entry.cpp`` is the module's C entry.
"""

import importlib

import cutlass
from uniserve_compile import cute_dsl as driver
from uniserve_compile import fetch

#: The pinned source of the kernel, and its module once the pin is loaded.
PIN = "cutlass-nvfp4-gemm"
MODULE = "tutorial_gemm.nvfp4_gemm_0"

#: The product's element types, by the operator's name.
OUTPUTS = {"bf16": cutlass.BFloat16, "f16": cutlass.Float16}

#: The CTA's product tile, the contraction step it reduces over, and the
#: instruction's contraction step.
TILE_MN = (128, 256)
TILE_K = 256
MMA_INST_SHAPE_K = 64

#: The alignment, in bytes, of every operand's base: the operands and both
#: scale fields move by TMA, and the product's rows are stored in 16-byte units.
ALIGN = 16


def kernels(request):
    """The kernel's module: the pin, patched in the build's scratch and loaded.

    The pin is fetched into the cache of pinned sources from the locked
    distribution, staged as a copy (the patch changes it, the cache stays the
    distribution's bytes) under the build's output, in a dot directory the
    cache does not publish, and imported from there (``fetch.load``).
    The staged file stays while the build runs: the DSL reads a kernel's
    source when it traces it.
    """
    pinned = fetch.pin(PIN)
    staged = request.output / f".{PIN}"
    try:
        names = list(fetch.manifest(pinned, request.cache))
        fetch.fetch(pinned, request.cache, names, request.jobs)
        fetch.stage(pinned, request.cache, staged, names, copy=True)
        fetch.apply_patch(staged, request.package / "nvfp4_gemm.patch")
        fetch.load(pinned, staged)
    except fetch.FetchError as error:
        raise SystemExit(str(error)) from error
    return importlib.import_module(MODULE)


def spec(request):
    """The compilation of the module the request's constants name."""
    m = request.field("m")
    n = request.field("n")
    k = request.field("k")
    # The CTA computes whole output tiles over whole contraction steps.
    if m % TILE_MN[0] or n % TILE_MN[1] or k % TILE_K:
        raise SystemExit(
            f"{request.key}: [{m}, {n}] over {k} is no problem of whole "
            f"{TILE_MN[0]}x{TILE_MN[1]} output tiles reducing over "
            f"{TILE_K}-element steps"
        )
    out_dtype = OUTPUTS[request.field("output")]
    kernel = kernels(request).Nvfp4GemmKernel(
        tile_mn=TILE_MN,
        mma_inst_shape_k=MMA_INST_SHAPE_K,
        acc_dtype=cutlass.Float32,
        out_dtype=out_dtype,
        tmem_columns=request.target.tensor_memory_columns,
    )
    return {
        "name": "nvfp4_gemm",
        "compile": driver.kernel(
            kernel.launch,
            # The entry passes the activation, the weight, both scale
            # matrices, the alpha and the output, then the three extents, which
            # the kernel compiles in.
            [
                driver.pointer(cutlass.Float4E2M1FN, ALIGN),
                driver.pointer(cutlass.Float4E2M1FN, ALIGN),
                driver.pointer(cutlass.Float8E4M3FN, ALIGN),
                driver.pointer(cutlass.Float8E4M3FN, ALIGN),
                driver.pointer(cutlass.Float32, ALIGN),
                driver.pointer(out_dtype, ALIGN),
                m,
                n,
                k,
            ],
            {},
        ),
        # The module states the problem it was compiled for, so a call of other
        # extents is refused instead of run against the compiled tiles.
        "unit": "entry.cpp",
        "definitions": {
            "UNISERVE_NVFP4_M": m,
            "UNISERVE_NVFP4_N": n,
            "UNISERVE_NVFP4_K": k,
        },
    }
