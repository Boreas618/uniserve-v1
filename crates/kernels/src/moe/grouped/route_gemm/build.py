"""The build module of `route_gemm`'s CuTe DSL kernel.

One set of constants -> one module.

FC2 of a mixture of experts over the MoE sort's tile metadata: multiply each
permuted tile's rows by the expert's down projection and store each route's row
of the model's hidden width. The constants are the element type, the MMA tile
and the cluster (``mod.rs``); the widths, the expert count and the row counts
are the call's. ``entry.cpp`` is the module's C entry, and the kernel derives
from FlashInfer's MoE grouped GEMMs (``uniserve_kernels.grouped_gemm`` states
the provenance).
"""

import cutlass
import route_gemm as kernels
from uniserve_compile import cute_dsl as driver

#: The element types the kernel serves, by the operator's name.
DTYPES = {"bf16": cutlass.BFloat16, "f16": cutlass.Float16}

#: The alignment, in bytes, of every operand's base: the operands move by TMA
#: and each product row by a bulk copy of whole 16-byte units.
ALIGN = 16


def spec(request):
    """The compilation of the module the request's constants name."""
    tiler = tuple(request.field("tile"))
    element = DTYPES[request.field("dtype")]
    kernel = kernels.RouteGroupedGemmKernel(
        mma_tiler_mn=tiler,
        cluster_shape_mn=tuple(request.field("cluster")),
        smem_capacity=request.target.shared_memory,
        tmem_columns=request.target.tensor_memory_columns,
    )
    # The row counts, both widths and the expert count are the call's runtime
    # words: the kernel's grids derive from the tile count at launch, so the
    # compilation states only their types.
    return {
        "name": "route_gemm",
        "unit": "entry.cpp",
        "compile": driver.kernel(
            kernel.wrapper,
            [
                driver.pointer(element, ALIGN),
                driver.pointer(element, ALIGN),
                driver.pointer(element, ALIGN),
                driver.pointer(cutlass.Int32, ALIGN),
                driver.pointer(cutlass.Int32, ALIGN),
                driver.pointer(cutlass.Int32, ALIGN),
                driver.pointer(cutlass.Int32, ALIGN),
                driver.scalar(cutlass.Int64),
                driver.scalar(cutlass.Int64),
                driver.scalar(cutlass.Int64),
                driver.scalar(cutlass.Int64),
                driver.scalar(cutlass.Int64),
                # The multiprocessors of the device the launch runs on.
                driver.scalar(cutlass.Int32),
            ],
            {"tile_size": tiler[0]},
        ),
    }
