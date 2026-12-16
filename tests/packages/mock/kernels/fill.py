"""Fills a tensor deterministically from seed and element index."""

import triton
import triton.language as tl


@triton.jit
def fill(out_ptr, seed, count, BLOCK: tl.constexpr):  # noqa: N803
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < count

    # Multiplicative hash of element index and seed, centred in [-1/32, 1/32),
    # so kernels never encounter zeros, denormals, or out-of-range values
    # regardless of target float dtype.
    mixed = ((index.to(tl.uint64) + seed.to(tl.uint64)) * 2654435761) & 0xFFFF
    values = (mixed.to(tl.float32) / 65536.0 - 0.5) / 16.0

    tl.store(out_ptr + index, values.to(out_ptr.dtype.element_ty), mask=mask)
