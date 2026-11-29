"""The MXFP8 row encoder of ``mxfp4_fused_moe`` on a GPU.

``moe/mxfp8_rows.py`` encodes each block of 32 elements of a BF16 row under
one UE8M0 scale, by FlashInfer's rule (``cvt_warp_fp16_to_mxfp8``): the
block's largest magnitude times ``1 / 448`` (FP32, rounded to nearest) is
rounded up to a power of two, the scale, and each element divided by it is
rounded to the nearest E4M3 code. These tests launch the Triton program as
the package does (``src/quantized_moe.rs``) and compare its bytes with that
rule evaluated independently in torch: the scale from the FP64 exponent of
the FP32 quotient, the codes by torch's E4M3 rounding.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 9,
        reason="requires a CUDA device with E4M3 conversions",
    ),
]

#: The kernel's source, as the package compiles it.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "moe"
    / "mxfp8_rows.py"
)

#: The blocks of 32 elements one program encodes (the package's
#: ``MXFP8_BLOCKS``).
BLOCKS = 16


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The kernel's module, loaded from its file."""
    spec = importlib.util.spec_from_file_location("mxfp8_rows", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode(kernel: ModuleType, x: torch.Tensor):
    """The encoder's codes and scales of ``x``, as the package launches it."""
    rows, columns = x.shape
    codes = torch.full((rows, columns), 0xAA, dtype=torch.uint8, device="cuda")
    scales = torch.full(
        (rows, columns // 32), 0xAA, dtype=torch.uint8, device="cuda"
    )
    grid = (rows, -(-(columns // 32) // BLOCKS))
    kernel._mxfp8_rows_kernel[grid](
        x, codes, scales, rows, columns, x.stride(0), BLOCKS=BLOCKS, num_warps=4
    )
    torch.cuda.synchronize()
    return codes, scales


def reference(x: torch.Tensor):
    """FlashInfer's MXFP8 encoding of ``x``: E4M3 bytes and UE8M0 codes.

    The scale is ``2^ceil(log2 s)`` of the FP32 quotient ``s``, its code the
    biased exponent, at least 0 (``2^-127``); a block of code 0 is encoded as
    zeros, FlashInfer's sentinel.
    """
    rows, columns = x.shape
    blocks = x.float().reshape(rows, columns // 32, 32)
    largest = blocks.abs().amax(dim=-1)
    s = (largest * torch.tensor(1.0 / 448.0, dtype=torch.float32)).double()

    # s = m · 2^e with m in [0.5, 1): a power of two is 2^(e - 1) itself.
    mantissa, exponent = torch.frexp(s)
    power = torch.where(mantissa == 0.5, exponent - 1, exponent)
    code = (power + 127).clamp(min=0)
    code = torch.where(s == 0, torch.zeros_like(code), code)

    # Code 0's reciprocal is zero: its elements are signed zeros.
    scale = torch.pow(2.0, (code - 127).double())
    quotient = torch.where(
        code[..., None] > 0,
        blocks.double() / scale[..., None],
        blocks.double() * 0.0,
    )
    codes = quotient.clamp(-448.0, 448.0).float().to(torch.float8_e4m3fn)
    return codes.view(torch.uint8).reshape(rows, columns), code.to(torch.uint8)


def rows_of_every_range(columns: int, generator) -> torch.Tensor:
    """BF16 rows over the encodings' range, each block of its own magnitude.

    The rows hold normal values of magnitudes from 2^-100 to 2^100, blocks of
    zeros, blocks whose largest magnitude is ``448 · 2^k`` exactly (the codes
    reach 448 and the scale is exactly ``s``), blocks just past such a
    magnitude (the scale rounds up), the largest BF16 magnitudes, and blocks
    small enough that ``s`` is an FP32 subnormal (codes 0 and 1).
    """
    rows = 24
    values = torch.randn(
        rows, columns // 32, 32, device="cuda", generator=generator
    )
    exponents = torch.randint(
        -100, 100, (rows, columns // 32, 1), device="cuda", generator=generator
    )
    x = values * torch.pow(2.0, exponents.float())
    x[0] = 0.0
    x[1, ::3] = 0.0
    # The largest magnitude 1.75 · 2^k = 448 · 2^(k - 8), at a random lane.
    for row, power in ((2, 0), (3, 20), (4, -40)):
        x[row] = x[row].clamp(-1.0, 1.0) * 2.0**power
        x[row, :, 5] = 1.75 * 2.0**power
    # The next BF16 value above it: s is just past a power of two.
    x[5] = x[5].clamp(-1.0, 1.0)
    x[5, :, 7] = -1.7578125
    x[6, :, :] = torch.finfo(torch.bfloat16).max * values[6].clamp(-1.0, 1.0)
    x[6, :, 0] = -torch.finfo(torch.bfloat16).max
    # Largest magnitudes 2^-120, 2^-119 and 2^-118: s is an FP32 subnormal
    # at or below 2^-127 (code 0), or above it (code 1).
    for row, power in ((7, -120), (8, -119), (9, -118)):
        x[row] = values[row].clamp(-1.0, 1.0) * 2.0**power
        x[row, :, 0] = 2.0**power
    return x.reshape(rows, columns).to(torch.bfloat16)


@pytest.mark.parametrize("columns", [8192, 544])
def test_the_encoder_writes_flashinfer_s_codes_and_scales(kernel, columns):
    generator = torch.Generator(device="cuda").manual_seed(5)
    x = rows_of_every_range(columns, generator)

    codes, scales = encode(kernel, x)
    expected_codes, expected_scales = reference(x)

    assert torch.equal(scales, expected_scales)
    assert torch.equal(codes, expected_codes)
    # The boundary rows reach the largest code, the subnormal ones their two
    # smallest scale codes.
    assert (
        codes[2:5].view(torch.float8_e4m3fn).float().abs().amax(dim=1) == 448.0
    ).all()
    assert set(scales[7:9].unique().tolist()) == {0}
    assert set(scales[9].unique().tolist()) == {1}


def test_the_encoder_reads_strided_rows(kernel):
    generator = torch.Generator(device="cuda").manual_seed(6)
    wide = torch.randn(7, 1024 + 96, device="cuda", generator=generator)
    x = wide.to(torch.bfloat16)[:, :1024]

    codes, scales = encode(kernel, x)
    expected_codes, expected_scales = reference(x.contiguous())

    assert torch.equal(scales, expected_scales)
    assert torch.equal(codes, expected_codes)
