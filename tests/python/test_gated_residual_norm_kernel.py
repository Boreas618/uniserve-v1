"""The boundary of a sandwich-normed sublayer with a gated residual on a GPU.

``element/residual/gated_residual_norm.py`` (``gated_residual_norm``) computes,
per row, Ergo's sublayer boundary over its FP32 residual stream (Hugging Face's
``ErgoDecoderLayer``: ``post_*_layernorm``, the residual gate ``sigmoid(s)`` and
``sqrt(1 + sigmoid(s)) · exp(-softplus(s) / 2)``, the next ``*_layernorm``),
with the shared expert's own norm and its BF16 add before the post-norm:

```text
shared   = bf16(rmsnorm(shared) · shared_weight)
branch   = bf16(branch + shared)
branch   = rmsnorm(branch) · post_weight
residual = sigmoid(s) · branch + sqrt(1 - sigmoid(s)²) · residual
next     = bf16(rmsnorm(residual) · next_weight)
```

These tests launch the Triton program as the package does
(``src/core.rs``) and compare it with the reference evaluated in FP64 with the
reference's BF16 roundings, over gates on both sides of the cancellation-free
form's threshold.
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
    / "element"
    / "residual"
    / "gated_residual_norm.py"
)

#: Ergo's width and RMSNorm epsilon.
WIDTH = 8192
EPS = 1e-12


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    """The kernel's module, loaded from its file."""
    spec = importlib.util.spec_from_file_location(SOURCE.stem, SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x / sqrt(mean(x²) + eps) · weight`` in FP64."""
    x = x.double()
    return (
        x
        * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
        * weight.double()
    )


def bf16(x: torch.Tensor) -> torch.Tensor:
    """``x`` rounded to BF16, read back in FP64."""
    return x.to(torch.bfloat16).double()


def reference(
    branch: torch.Tensor | None,
    shared: torch.Tensor | None,
    weights: dict[str, torch.Tensor],
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The boundary's new residual and next input.

    As Hugging Face's reference composes them, with its residual gate's own
    form.
    """
    residual = residual.double()
    if branch is not None:
        branch = branch.double()
        if shared is not None:
            branch = bf16(branch + bf16(rmsnorm(shared, weights["shared"])))
        branch = rmsnorm(branch, weights["post"])
        gate = weights["gate"].double()
        kept = torch.sqrt(1.0 + torch.sigmoid(gate)) * torch.exp(
            -0.5 * torch.nn.functional.softplus(gate)
        )
        residual = torch.sigmoid(gate) * branch + kept * residual
    return residual, rmsnorm(residual, weights["next"])


def launch(
    kernel: ModuleType,
    branch: torch.Tensor | None,
    shared: torch.Tensor | None,
    weights: dict[str, torch.Tensor],
    residual: torch.Tensor,
) -> torch.Tensor:
    """The program over every row; the residual is updated in place."""
    rows = residual.shape[0]
    out = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device="cuda")
    kernel._gated_residual_norm_kernel[(rows,)](
        branch if branch is not None else residual,
        shared if shared is not None else residual,
        weights["shared"],
        weights["post"],
        weights["gate"],
        residual,
        weights["next"],
        out,
        WIDTH,
        EPS,
        BRANCH=branch is not None,
        SHARED=shared is not None,
        BLOCK=WIDTH,
        num_warps=16,
    )
    return out


def case(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """A batch of rows and the boundary's weights.

    BF16 branch and shared outputs, an FP32 residual, and weights whose gates
    span both sides of the threshold at 1.
    """
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def normal(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return scale * torch.randn(
            *shape, generator=generator, device="cuda", dtype=torch.float32
        )

    rows = 37
    weights = {
        "shared": 1.0 + normal(WIDTH, scale=0.1),
        "post": 1.0 + normal(WIDTH, scale=0.1),
        "next": 1.0 + normal(WIDTH, scale=0.1),
        "gate": torch.linspace(-6.0, 12.0, WIDTH, device="cuda"),
    }
    return (
        normal(rows, WIDTH, scale=3.0).to(torch.bfloat16),
        normal(rows, WIDTH, scale=0.5).to(torch.bfloat16),
        normal(rows, WIDTH, scale=20.0),
        weights,
    )


@pytest.mark.parametrize("shared", [True, False])
def test_the_boundary_is_the_reference_s_composition(
    kernel: ModuleType, shared: bool
) -> None:
    branch, shared_rows, residual, weights = case(3)
    shared_rows = shared_rows if shared else None
    expected_residual, expected_next = reference(
        branch, shared_rows, weights, residual
    )

    stream = residual.clone()
    out = launch(kernel, branch, shared_rows, weights, stream)

    # The residual in FP32: a few roundings of the FP32 norm and mix, relative
    # to the row's own scale.
    scale = expected_residual.abs().amax(dim=-1, keepdim=True)
    assert ((stream.double() - expected_residual).abs() / scale).max() < 2e-6
    # The next input in BF16: within one BF16 rounding of the reference.
    error = (out.double() - expected_next).abs()
    assert (error <= expected_next.abs() * 2.0**-8 + 1e-30).all()


def test_without_a_branch_the_residual_is_normalized_alone(
    kernel: ModuleType,
) -> None:
    _, _, residual, weights = case(5)
    _, expected_next = reference(None, None, weights, residual)

    stream = residual.clone()
    out = launch(kernel, None, None, weights, stream)

    assert torch.equal(stream, residual)
    error = (out.double() - expected_next).abs()
    assert (error <= expected_next.abs() * 2.0**-8 + 1e-30).all()
