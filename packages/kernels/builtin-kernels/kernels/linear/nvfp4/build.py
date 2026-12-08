"""The build module of `nvfp4_gemm`'s CuTe DSL product.

One set of constants, one module. The constants are the kernel launch's
(`quantized.rs`): the output's element type (``output``, ``bf16`` or ``f16``),
the output columns ``n``, the contraction ``k`` and whether the epilogue adds a
bias (``bias``). The row count is a launch value of the module, so one module
serves every row count of a projection.

The kernel is CUTLASS's tutorial NVFP4 GEMM, the ``cutlass-nvfp4-gemm`` pin,
with ``nvfp4_gemm.patch`` applied to a staged copy (:func:`kernels`). The CTA's
tile is the kernel's: 128 rows by 256 columns of the product and 256 elements
of the contraction, the smallest tile CUTLASS's block-scaled FP4 instruction
pair forms, so ``n`` and ``k`` are whole multiples of 256. ``entry.cpp`` is the
module's C entry, whose call structure (``nvfp4_gemm.h``) the compile base
packs from this module's ``metadata.json``.
"""

import importlib.util
import json

import cutlass
from hlse_compile import cute_dsl as driver

#: The name the export gives the launcher and its header
#: (``nvfp4_product.h``), which the entry unit includes.
EXPORT = "nvfp4_product"

#: The product's element types, by the operator's name.
OUTPUTS = {"bf16": cutlass.BFloat16, "f16": cutlass.Float16}

#: The CTA's product tile, the contraction step it reduces over, and the
#: instruction's contraction step.
TILE_MN = (128, 256)
TILE_K = 256
MMA_INST_SHAPE_K = 64

#: The alignment, in bytes, of the operands' bases: the operands and both
#: scale fields move by TMA, and the product's rows are stored in 16-byte
#: units. The tensor scales are single FP32 words.
ALIGN = 16
WORD = 4

#: The positional launch the compile base packs into `HlseNvfp4GemmCall`
#: (`nvfp4_gemm.h`).
METADATA = {
    "name": "hlse_launch",
    "signature": {
        "x_values": "*u8",
        "x_scales": "*u8",
        "x_scale": "*fp32",
        "values": "*u8",
        "scales": "*u8",
        "scale": "*fp32",
        "bias": "*u8",
        "out": "*u8",
        "rows": "i64",
        "n": "i64",
        "k": "i64",
    },
    "error_bytes": 512,
}


def kernels(request):
    """Loads this package's CuTe DSL NVFP4 GEMM kernel module."""
    source = request.package / "nvfp4_gemm.py"
    spec = importlib.util.spec_from_file_location("hlse_nvfp4_gemm", source)
    if spec is None or spec.loader is None:
        raise SystemExit(f"{request.key}: cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def spec(request):
    """The compilation of the module the request's constants name."""
    if (
        not request.target.tensor_memory
        or not request.target.tensor_memory_columns
    ):
        raise SystemExit(
            f"{request.key}: nvfp4_gemm requires a target with tcgen05 tensor "
            f"memory, not {request.target.name}"
        )
    n = request.field("n")
    k = request.field("k")
    # The CTA computes whole output tiles over whole contraction steps; the
    # rows are the launch's and any count is served.
    if n % TILE_MN[1] or k % TILE_K:
        raise SystemExit(
            f"{request.key}: {n} output columns over {k} elements are no "
            f"problem of whole {TILE_MN[1]}-column tiles reducing over "
            f"{TILE_K}-element steps"
        )
    out_dtype = OUTPUTS[request.field("output")]
    kernel = kernels(request).Nvfp4GemmKernel(
        tile_mn=TILE_MN,
        mma_inst_shape_k=MMA_INST_SHAPE_K,
        acc_dtype=cutlass.Float32,
        out_dtype=out_dtype,
        biased=bool(request.field("bias")),
        tmem_columns=request.target.tensor_memory_columns,
    )
    request.output.mkdir(parents=True, exist_ok=True)
    (request.output / "metadata.json").write_text(
        json.dumps(METADATA, indent=2)
    )
    return {
        "name": EXPORT,
        "compile": driver.kernel(
            kernel.launch,
            # The entry passes the encoded activation and its block scales,
            # the weight and its block scales, the two tensor scales, the
            # bias and the output, then the row count; `n` and `k` are
            # compiled in.
            [
                driver.pointer(cutlass.Float4E2M1FN, ALIGN),
                driver.pointer(cutlass.Float4E2M1FN, ALIGN),
                driver.pointer(cutlass.Float8E4M3FN, ALIGN),
                driver.pointer(cutlass.Float8E4M3FN, ALIGN),
                driver.pointer(cutlass.Float32, WORD),
                driver.pointer(cutlass.Float32, WORD),
                driver.pointer(out_dtype, ALIGN),
                driver.pointer(out_dtype, ALIGN),
                driver.scalar(cutlass.Int32),
                n,
                k,
            ],
            {},
        ),
        "unit": "entry.cpp",
        # The module states the problem it was compiled for, so a call of
        # other extents is refused instead of run against the compiled tiles.
        "definitions": {
            "HLSE_NVFP4_N": n,
            "HLSE_NVFP4_K": k,
            "HLSE_NVFP4_BIAS": bool(request.field("bias")),
        },
    }
