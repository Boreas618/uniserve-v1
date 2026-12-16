"""NVFP4 encoding: the Triton source of the ``nvfp4_quantize`` operator.

For each block ``b`` of sixteen elements of a row, under the tensor scale
``scale`` (one FP32 word in device memory, the factor that decodes the
encoding):

```text
block[b] = e4m3(max_{i in b} |x_i| / 6 / scale)
code_i   = e2m1(x_i / (block[b] · scale))        0 for a block whose scale is 0
```

so a code decodes to ``code · block scale · scale``, ModelOpt's convention.
The quotients are ``div_rn`` and the product an FP32 multiply, each rounded to
nearest, so every byte is the formula's. Two conversions are the hardware's own
rounding, so they are what the kernel calls rather than composed arithmetic:
Triton's conversion to ``float8e4nv`` is the saturating round-to-nearest-even
``cvt.rn.satfinite.e4m3x2.f32``, and ``cvt.rn.satfinite.e2m1x2.f32`` rounds a
pair of values to two E2M1 codes packed into one byte, the lower column in the
lower nibble.

The block scales are written in one of two layouts (``SWIZZLED``): the 128x4
swizzle the block-scaled tensor cores read (``checkpoint::Layout::Swizzled``),
rows padded to a multiple of 128 and scale columns to a multiple of 4, entry
``(r, c)`` of the padded matrix at

```text
c mod 4 + (c / 4) · 512 + (r mod 32) · 16 + ((r mod 128) / 32) · 4
        + (r / 128) · 128 · padded columns
```

whose padding entries are zeros and part of the tensor the operator writes, so
this launch writes them too; or row-major, ``[rows, columns / 16]`` without
padding, the layout a routed product that gathers its rows reads them in.

The kernel body imports nothing but Triton.
"""

import triton
import triton.language as tl
from hlse_kernels import dependent_launch

#: The elements one block scale covers.
GROUP = tl.constexpr(16)

#: The largest E2M1 magnitude.
E2M1_MAX = tl.constexpr(6.0)

#: The rows and scale columns of one tile of the swizzle.
TILE_ROWS = tl.constexpr(128)
TILE_COLUMNS = tl.constexpr(4)


@triton.jit
def _e4m3_byte(x):
    """The saturating round-to-nearest-even E4M3 byte of FP32 ``x``."""
    return x.to(tl.float8e4nv, fp_downcast_rounding="rtne").to(
        tl.uint8, bitcast=True
    )


@triton.jit
def _e2m1_pair(even, odd):
    """One byte of two saturating round-to-nearest-even E2M1 codes, ``even``
    in the lower nibble.
    """  # noqa: D205
    pair = tl.inline_asm_elementwise(
        "{ .reg .b8 pair; .reg .b16 wide; "
        "cvt.rn.satfinite.e2m1x2.f32 pair, $2, $1; "
        "mov.b16 wide, {pair, 0}; cvt.u32.u16 $0, wide; }",
        "=r,f,f",
        [even, odd],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return pair.to(tl.uint8)


@triton.jit
def swizzled(rows, columns, PADDED_COLUMNS: tl.constexpr):  # noqa: N803
    """Offsets of entries ``(rows, columns)`` of a block-scale matrix in the
    128x4 swizzle of ``PADDED_COLUMNS`` padded columns.
    """  # noqa: D205
    return (
        (rows // TILE_ROWS) * (PADDED_COLUMNS * TILE_ROWS)
        + (columns // TILE_COLUMNS) * (TILE_ROWS * TILE_COLUMNS)
        + (rows % 32) * 16
        + ((rows % TILE_ROWS) // 32) * TILE_COLUMNS
        + columns % TILE_COLUMNS
    )


@triton.jit
def _nvfp4_quantize_kernel(
    x_ptr,
    scale_ptr,
    values_ptr,
    scales_ptr,
    rows,
    x_row_stride,
    COLUMNS: tl.constexpr,  # noqa: N803
    BLOCK: tl.constexpr,  # noqa: N803
    SWIZZLED: tl.constexpr,  # noqa: N803
    PADDED_COLUMNS: tl.constexpr,  # noqa: N803
    PADDED_TILE: tl.constexpr,  # noqa: N803
    PDL: tl.constexpr,  # noqa: N803
):
    """Encode a row's block; grid ``(rows, cdiv(COLUMNS, BLOCK))``.

    ``x`` is ``[rows, COLUMNS]`` with unit column stride and rows
    ``x_row_stride`` apart, ``values`` ``[rows, COLUMNS / 2]`` contiguous bytes
    and ``scales`` the swizzled ``[cdiv(rows, 128) · 128, PADDED_COLUMNS]``
    bytes when ``SWIZZLED``, the row-major ``[rows, COLUMNS / 16]`` ones
    otherwise. ``BLOCK`` is a multiple of sixteen; a block past ``COLUMNS`` is
    masked whole, since ``COLUMNS`` is whole blocks.
    """
    dependent_launch.prologue(PDL)
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    chunks = tl.num_programs(1)

    scale = tl.load(scale_ptr)

    index = chunk * BLOCK + tl.arange(0, BLOCK)
    live = index < COLUMNS
    x = tl.load(x_ptr + row * x_row_stride + index, mask=live, other=0.0).to(
        tl.float32
    )

    blocks = tl.reshape(x, [BLOCK // GROUP, GROUP])
    amax = tl.max(tl.abs(blocks), axis=1)
    scale_bytes = _e4m3_byte(
        tl.math.div_rn(tl.math.div_rn(amax, E2M1_MAX), scale)
    )
    denominator = scale_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    denominator = denominator * scale

    # A block whose scale rounds to zero encodes to zeros: its quotient is no
    # number, and every code of it decodes to zero at any value.
    quotient = tl.where(
        denominator[:, None] != 0.0,
        tl.math.div_rn(blocks, denominator[:, None]),
        0.0,
    )
    even, odd = tl.split(tl.reshape(quotient, [BLOCK // 2, 2]))
    pairs = chunk * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
    tl.store(
        values_ptr + row * (COLUMNS // 2) + pairs,
        _e2m1_pair(even, odd),
        mask=pairs < COLUMNS // 2,
    )

    groups = chunk * (BLOCK // GROUP) + tl.arange(0, BLOCK // GROUP)
    if SWIZZLED:
        destination = swizzled(row, groups, PADDED_COLUMNS)
    else:
        destination = row * (COLUMNS // GROUP) + groups
    tl.store(
        scales_ptr + destination, scale_bytes, mask=groups < COLUMNS // GROUP
    )
    if SWIZZLED:
        # The swizzle's padding, zeros: the last chunk of a row writes the row's
        # padding columns, and the padding rows are spread over every program, a
        # whole padded row each.
        if chunk == chunks - 1:
            extra = COLUMNS // GROUP + tl.arange(0, TILE_COLUMNS)
            tl.store(
                scales_ptr + swizzled(row, extra, PADDED_COLUMNS),
                tl.zeros([TILE_COLUMNS], tl.uint8),
                mask=extra < PADDED_COLUMNS,
            )
        padded_rows = tl.cdiv(rows, TILE_ROWS) * TILE_ROWS
        programs = tl.num_programs(0) * chunks
        padding = tl.arange(0, PADDED_TILE)
        padding_row = rows + row * chunks + chunk
        while padding_row < padded_rows:
            tl.store(
                scales_ptr + swizzled(padding_row, padding, PADDED_COLUMNS),
                tl.zeros([PADDED_TILE], tl.uint8),
                mask=padding < PADDED_COLUMNS,
            )
            padding_row += programs
