"""Normalized patches of an 8-bit image: the Triton program of ``patchify``.

The output is Qwen2-VL's image processor's ``pixel_values``: row ``n`` is the
``n``-th patch in merge order (the ``merge × merge`` patches of each block
together, blocks in raster order, a block's patches in raster order), and a
row's elements are ``[channel, frame, y, x]`` of the patch, the same pixels
repeated over the ``temporal`` frames of a still image.

An element is ``(x - mean[c]) / std[c]`` in FP32, the difference and the
quotient each rounded once (``div_rn``, the IEEE division), which is what
torchvision's ``normalize`` computes over the image cast to FP32. The store
converts to the output's element type with round-to-nearest-even, Triton's
default conversion.

The source is contiguous ``[channels, rows, columns]``; extents are launch
values, so one module serves every image of an element type.
"""

import triton
import triton.language as tl
from uniserve_kernels import dependent_launch


@triton.jit
def _patchify_kernel(
    source,
    mean,
    std,
    out,
    rows,
    columns,
    patch,
    merge,
    temporal,
    patches,
    width,
    BLOCK: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Store one block of the patches.

    Grid: ``ceil(patches · width / BLOCK)`` programs, ``width`` a row's
    ``channels · temporal · patch²`` elements.
    """
    dependent_launch.prologue(PDL)

    program = tl.program_id(0)
    index = (program * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    live = index < patches * width

    # The element of the row: channel, frame (a repeat), and the pixel's place
    # in the patch.
    element = index % width
    x = element % patch
    y = (element // patch) % patch
    channel = element // (patch * patch * temporal)

    # The patch: its place in its merge block, the block's place among the
    # blocks.
    number = index // width
    inner = number % (merge * merge)
    block = number // (merge * merge)
    blocks_across = columns // (patch * merge)
    patch_row = (block // blocks_across) * merge + inner // merge
    patch_column = (block % blocks_across) * merge + inner % merge

    pixel = (patch_row * patch + y) * columns + patch_column * patch + x
    value = tl.load(
        source + channel * rows * columns + pixel, mask=live, other=0
    )
    average = tl.load(mean + channel, mask=live, other=0.0)
    deviation = tl.load(std + channel, mask=live, other=1.0)

    normalized = tl.math.div_rn(value.to(tl.float32) - average, deviation)
    tl.store(out + index, normalized.to(out.dtype.element_ty), mask=live)
