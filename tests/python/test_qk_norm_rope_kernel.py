"""The ``qk_norm_rope`` operator's programs on a GPU.

``packages/kernels/builtin-kernels/kernels/sequence/rope/qk_norm_rope.py``
normalizes each head of a step's queries and keys in place by its own RMS,
with one learned weight per channel, and then turns its leading channels by
the token's rotary factors. These checks hold two of its forms to the formula:

- a call without factors (a layer with no position encoding, NoPE) is the norm
  alone, ``x · rsqrt(mean(x²) + eps) · w``, every channel kept unrotated;
- a call turning adjacent channel pairs (GPT-J's layout, the interleaved form)
  turns channel ``2i`` with ``2i + 1``: ``(a cos − b sin, b cos + a sin)``.

Each program is launched as the package launches it, over query and key views
of one fused projection row (a token stride wider than its heads), and holds
the reference computed in FP32 from the same BF16 inputs and rounded once.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

#: The operator's source, as the package compiles it.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "sequence"
    / "rope"
    / "qk_norm_rope.py"
)

#: The head rows one program normalizes (the package's ``QK_NORM_ROWS``).
ROWS = 16

#: One tensor-parallel rank of Ergo's attention: eight query heads over one
#: key-value head of 128, the 64 over 8 of the checkpoint split eight ways.
Q_HEADS, K_HEADS, DIM = 8, 1, 128

EPS = 1e-6


@pytest.fixture(scope="module")
def kernels() -> ModuleType:
    spec = importlib.util.spec_from_file_location("qk_norm_rope", SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fused(tokens: int, generator: torch.Generator) -> torch.Tensor:
    """A fused `[tokens, q | k | v]` projection in BF16, whose query and key
    views have the row's token stride rather than their own heads' width.
    """  # noqa: D205
    width = (Q_HEADS + 2 * K_HEADS) * DIM
    return (
        3.0 * torch.randn(tokens, width, device="cuda", generator=generator)
    ).to(torch.bfloat16)


def _views(fused: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = fused.shape[0]
    query = fused[:, : Q_HEADS * DIM].view(tokens, Q_HEADS, DIM)
    key = fused[:, Q_HEADS * DIM : (Q_HEADS + K_HEADS) * DIM].view(
        tokens, K_HEADS, DIM
    )
    return query, key


def _normed(
    x: torch.Tensor, weight: torch.Tensor, centred: bool
) -> torch.Tensor:
    """Each head of `x` RMS-normalized and weighted in FP32."""
    x = x.float()
    inverse = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    gain = weight.float() + 1.0 if centred else weight.float()
    return x * inverse * gain


def _grid(tokens: int) -> tuple[int]:
    return (-(-tokens * Q_HEADS // ROWS) + -(-tokens * K_HEADS // ROWS),)


@pytest.mark.parametrize("centred", [False, True])
def test_a_call_without_factors_normalizes_every_channel_and_turns_none(
    kernels: ModuleType, centred: bool
) -> None:
    tokens = 37
    generator = torch.Generator(device="cuda").manual_seed(5)
    fused = _fused(tokens, generator)
    untouched = fused[:, (Q_HEADS + K_HEADS) * DIM :].clone()
    query, key = _views(fused)
    q_weight = torch.randn(DIM, device="cuda", generator=generator)
    k_weight = torch.randn(DIM, device="cuda", generator=generator)
    expected_query = _normed(query, q_weight, centred).to(torch.bfloat16)
    expected_key = _normed(key, k_weight, centred).to(torch.bfloat16)

    kernels._qk_norm_inplace_kernel[_grid(tokens)](
        query,
        key,
        q_weight,
        k_weight,
        tokens,
        fused.stride(0),
        fused.stride(0),
        EPS,
        Q_HEADS=Q_HEADS,
        K_HEADS=K_HEADS,
        DIM=DIM,
        ROWS=ROWS,
        CENTRED=centred,
        PDL=False,
        num_warps=4,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(query, expected_query)
    torch.testing.assert_close(key, expected_key)
    # The values beside the queries and keys in the fused row are not theirs.
    assert torch.equal(fused[:, (Q_HEADS + K_HEADS) * DIM :], untouched)


def _turned_pairs(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """`x` `[tokens, heads, dim]` turned channel `2i` with `2i + 1` by the
    `[tokens, dim / 2]` factors.
    """  # noqa: D205
    first, second = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[:, None, :], sin[:, None, :]
    turned = torch.empty_like(x)
    turned[..., 0::2] = first * cos - second * sin
    turned[..., 1::2] = second * cos + first * sin
    return turned


def test_an_interleaved_call_turns_adjacent_channel_pairs(
    kernels: ModuleType,
) -> None:
    tokens = 29
    generator = torch.Generator(device="cuda").manual_seed(9)
    fused = _fused(tokens, generator)
    query, key = _views(fused)
    q_weight = torch.randn(DIM, device="cuda", generator=generator)
    k_weight = torch.randn(DIM, device="cuda", generator=generator)
    # The factors of positions far apart, one frequency a pair.
    positions = torch.arange(tokens, device="cuda").float() * 97.0
    frequencies = 10000.0 ** (
        -torch.arange(0, DIM, 2, device="cuda").float() / DIM
    )
    angles = positions[:, None] * frequencies[None, :]
    cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
    expected_query = _turned_pairs(_normed(query, q_weight, False), cos, sin)
    expected_key = _turned_pairs(_normed(key, k_weight, False), cos, sin)

    kernels._qk_norm_rope_inplace_kernel[_grid(tokens)](
        query,
        key,
        q_weight,
        k_weight,
        cos,
        sin,
        tokens,
        fused.stride(0),
        fused.stride(0),
        EPS,
        Q_HEADS=Q_HEADS,
        K_HEADS=K_HEADS,
        DIM=DIM,
        ROTATED=DIM,
        PAIRS=DIM // 2,
        ROWS=ROWS,
        INTERLEAVED=True,
        AFFINE=True,
        CENTRED=False,
        PDL=False,
        num_warps=4,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(query, expected_query.to(torch.bfloat16))
    torch.testing.assert_close(key, expected_key.to(torch.bfloat16))


@pytest.mark.parametrize("rotate", [False, True])
def test_key_only_call_normalizes_keys_without_query(
    kernels: ModuleType, rotate: bool
) -> None:
    tokens = 29
    generator = torch.Generator(device="cuda").manual_seed(17)
    fused_kv = (
        3.0
        * torch.randn(
            tokens, 2 * K_HEADS * DIM, device="cuda", generator=generator
        )
    ).to(torch.bfloat16)
    untouched_v = fused_kv[:, K_HEADS * DIM :].clone()
    key = fused_kv[:, : K_HEADS * DIM].view(tokens, K_HEADS, DIM)
    k_weight = torch.randn(DIM, device="cuda", generator=generator)

    grid = (-(-tokens * K_HEADS // ROWS),)
    if rotate:
        positions = torch.arange(tokens, device="cuda").float() * 41.0
        frequencies = 10000.0 ** (
            -torch.arange(0, DIM, 2, device="cuda").float() / DIM
        )
        angles = positions[:, None] * frequencies[None, :]
        cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
        expected_key = _turned_pairs(
            _normed(key, k_weight, False), cos, sin
        ).to(torch.bfloat16)
        kernels._qk_norm_rope_inplace_kernel[grid](
            None,
            key,
            None,
            k_weight,
            cos,
            sin,
            tokens,
            0,
            fused_kv.stride(0),
            EPS,
            Q_HEADS=0,
            K_HEADS=K_HEADS,
            DIM=DIM,
            ROTATED=DIM,
            PAIRS=DIM // 2,
            ROWS=ROWS,
            INTERLEAVED=True,
            AFFINE=True,
            CENTRED=False,
            PDL=True,
            num_warps=4,
        )
    else:
        expected_key = _normed(key, k_weight, False).to(torch.bfloat16)
        kernels._qk_norm_inplace_kernel[grid](
            None,
            key,
            None,
            k_weight,
            tokens,
            0,
            fused_kv.stride(0),
            EPS,
            Q_HEADS=0,
            K_HEADS=K_HEADS,
            DIM=DIM,
            ROWS=ROWS,
            CENTRED=False,
            PDL=True,
            num_warps=4,
        )
    torch.cuda.synchronize()

    torch.testing.assert_close(key, expected_key)
    assert torch.equal(fused_kv[:, K_HEADS * DIM :], untouched_v)
