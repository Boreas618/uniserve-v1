"""The normed combine of ``mxfp4_fused_moe`` on a GPU.

``moe/combine_normed.py`` sums each token's held routes, each route's product
row normalized by its expert's RMSNorm and rounded to BF16 before its weight
(Ergo's per-expert output norm):

```text
x      = products[expanded[t, k]]
y      = bf16(x · rsqrt(mean(x²) + eps) · norm[e])
out[t] = Σ_k weights[t, k] · y                 FP32, rounded to BF16
```

A route without a row (``-1``: another rank's expert, ``-2``: a row past the
live ones) adds nothing. These tests launch the Triton program as the package
does (``src/quantized_moe.rs``), the sort's maps as the unsigned words the
launch states them as, and compare with the formula in FP64 within the
roundings of the kernel's FP32 arithmetic.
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
        not torch.cuda.is_available(), reason="requires a CUDA device"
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
    / "combine_normed.py"
)

#: The unit roundoff of FP32 and half an ulp of BF16, relative.
UNIT = 2.0**-24
BF16_HALF = 2.0**-8

#: The relative error of the approximate reciprocal square root
#: (``rsqrt.approx.f32``: at most 2^-22.9).
RSQRT = 2.0**-22


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The kernel's module, loaded from its file."""
    spec = importlib.util.spec_from_file_location("combine_normed", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def combine_normed(
    kernel, products, expanded, weights, tile_to_expert, norm, eps, tile
):
    """The kernel's sum, launched as ``src/quantized_moe.rs`` launches it."""
    tokens, top = weights.shape
    hidden = products.shape[1]
    block = 1 << (hidden - 1).bit_length()
    out = torch.full(
        (tokens, hidden), torch.nan, dtype=torch.bfloat16, device="cuda"
    )
    kernel._combine_normed_kernel[(tokens,)](
        products,
        expanded.view(torch.uint32),
        weights,
        tile_to_expert.view(torch.uint32),
        norm,
        out,
        tokens,
        eps,
        TOP=top,
        HIDDEN=hidden,
        TILE=tile,
        BLOCK=block,
        num_warps=16 if block >= 4096 else 8,
    )
    torch.cuda.synchronize()
    return out


def reference(products, expanded, weights, tile_to_expert, norm, eps, tile):
    """The sum in FP64 and the bound of the kernel's roundings.

    Each route's normalized row ``z`` carries the FP32 error of its sum of
    squares (``hidden · 2^-24`` of the mean, half of it through the square
    root), the approximate reciprocal square root and two products, then its
    BF16 rounding (half an ulp); the weighted sum adds ``top · 2^-24`` of its
    terms and the output's BF16 rounding.
    """
    tokens, top = weights.shape
    hidden = products.shape[1]
    relative = hidden * UNIT / 2 + RSQRT + 2 * UNIT
    out = torch.zeros(tokens, hidden, dtype=torch.float64, device="cuda")
    spread = torch.zeros_like(out)
    for k in range(top):
        row = expanded[:, k].long()
        held = row >= 0
        x = products[row.clamp(min=0)].double()
        expert = tile_to_expert[row.clamp(min=0) // tile].long()
        z = (
            x
            / torch.sqrt((x * x).mean(dim=1, keepdim=True) + eps)
            * norm[expert].double()
        )
        w = weights[:, k].double()[:, None] * held[:, None]
        out += w * z
        spread += w.abs() * z.abs()
    bound = (
        spread * (relative + BF16_HALF) * (1 + 2 * BF16_HALF)
        + top * UNIT * spread
    )
    bound = bound + (out.abs() + bound) * BF16_HALF
    return out, bound


@pytest.mark.parametrize(
    ("hidden", "tile", "eps"),
    [(8192, 8, 1e-12), (8192, 128, 1e-12), (1000, 16, 1e-6)],
)
def test_each_route_is_normalized_by_its_expert_before_its_weight(
    kernel, hidden, tile, eps
):
    generator = torch.Generator(device="cuda").manual_seed(17)
    tokens, top, held, tiles = 40, 8, 6, 64
    rows = tiles * tile

    def normal(*shape):
        return torch.randn(*shape, device="cuda", generator=generator)

    # Route outputs of very different magnitudes, which the norm equalizes.
    magnitude = torch.pow(
        10.0,
        torch.randint(-3, 4, (rows, 1), device="cuda", generator=generator),
    )
    products = (normal(rows, hidden) * magnitude).to(torch.bfloat16)
    norm = normal(held, hidden).abs() + 0.5
    tile_to_expert = torch.randint(
        0, held, (tiles,), device="cuda", generator=generator
    ).to(torch.int32)
    expanded = torch.randperm(rows, device="cuda", generator=generator)[
        : tokens * top
    ]
    expanded = expanded.reshape(tokens, top).to(torch.int32)
    # Routes to other ranks' experts and rows past the live ones add nothing;
    # a token none of whose routes is held gets zeros.
    expanded[::3, 2] = -1
    expanded[1::5, 5] = -2
    expanded[7] = -1
    weights = torch.rand(tokens, top, device="cuda", generator=generator)

    out = combine_normed(
        kernel, products, expanded, weights, tile_to_expert, norm, eps, tile
    )
    expected, bound = reference(
        products, expanded, weights, tile_to_expert, norm, eps, tile
    )

    error = (out.double() - expected).abs()
    assert (error <= bound).all(), (error - bound).max().item()
    assert (out[7] == 0).all()


def test_a_zero_route_stays_zero(kernel):
    # A route of zeros normalizes to zeros (eps keeps the root finite).
    hidden, tile = 512, 8
    products = torch.zeros(16, hidden, dtype=torch.bfloat16, device="cuda")
    expanded = torch.tensor([[0, 9]], dtype=torch.int32, device="cuda")
    weights = torch.tensor([[0.5, 0.5]], device="cuda")
    tile_to_expert = torch.zeros(2, dtype=torch.int32, device="cuda")
    norm = torch.ones(1, hidden, device="cuda")

    out = combine_normed(
        kernel, products, expanded, weights, tile_to_expert, norm, 1e-12, tile
    )

    assert (out == 0).all()
