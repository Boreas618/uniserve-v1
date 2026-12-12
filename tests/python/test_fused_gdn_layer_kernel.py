"""The fused gated delta + routed experts layer's kernels on four GPUs.

The kernels are ``packages/models/qwen4-exp``'s ``gdn`` sources: the pack
module (``pack.cu``), which writes a layer's packed dense weights from a
rank's checkpoint shards, and the layer chain (``chain.cu``), which runs one
step of the layer on each of four ranks of a tensor split, both all-reduces
inside its own kernels through a multicast buffer. The chain reads the routed
experts' NVFP4 values and block scales directly from the four matrices the
model registers once for prefill and decode, in the layout the package states
for a linear-attention layer (``src/layer.rs``'s ``Projection``). Each module
is staged with the files the package names for it (``src/kernels/gdn.rs``),
built as its build module states it through the compile helper
(``hlse_compile.cuda``), and launched through its C entry with ctypes.

A step's requests read their recurrent state from pages of two arenas, the
convolution window and the rule's matrices
(``hlse::context::Field``), and write the state after each position to
the pages the step names: in a decode the live page in place, in a
verification each position's token page and the live page. The expected
values are the layer's definition in float32 (the challenge's
``reference.py`` the kernels were written against, with this state
contract), and the bounds are that challenge's: relative L2 error of the
streams 2%, the combine logits 8%, the block output 20% (the routed experts
compute in NVFP4, and near-ties can pick another tenth expert), each written
state 5%, and any one row at most five times its bound. Every byte of an
arena outside the pages a step names is left as it was.

The chain's plan entry (``hlse_plan``, ``hlse_plan.h``) does the host work a
launch does first, the kernels' function attributes, before any capture of a
launch: a launch of a planned device captured in the global capture mode sets
no attribute, as the CUDA profiling interface (CUPTI) reports the runtime and
driver calls it makes.
"""

from __future__ import annotations

import ctypes
import importlib.util
import random
import re
import shutil
import sys
import threading
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from hlse_testing.kernels import cuda_driver as _driver

torch = pytest.importorskip("torch")
F = pytest.importorskip("torch.nn.functional")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.gpus(4),
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 4
        or torch.cuda.get_device_capability()[0] != 10,
        reason="requires four Blackwell data-center GPUs",
    ),
]

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "packages" / "models" / "qwen4-exp"
#: The package's kernel sources, which its module descriptions name by their
#: paths below this directory.
KERNELS = PACKAGE / "kernels"
#: The package's descriptions of the chain and pack modules (`CHAIN` and
#: `PACK`, `Source::Cuda`): each file a module's build directory holds, by the
#: name it holds it under and its path below `KERNELS`.
MODULE_SOURCES = PACKAGE / "src" / "kernels" / "gdn.rs"
#: The compile helper and the C ABI headers every native module includes.
COMPILE = ROOT / "backends" / "builder" / "python" / "src"
INCLUDE = (
    ROOT
    / "backends"
    / "builder"
    / "python"
    / "kernels"
    / "src"
    / "hlse_kernels"
    / "include"
)

# The layer on one rank of four (`weights.cuh`).
HIDDEN, HC, HC_RANK, DOWN_ROWS = 2560, 4, 320, 324
KEY_HEADS, VALUE_HEADS, HEAD_DIM = 4, 12, 128
CONV_DIM = (2 * KEY_HEADS + VALUE_HEADS) * HEAD_DIM
Z_DIM = VALUE_HEADS * HEAD_DIM
CONV_WIDTH, WINDOW_ROWS = 4, 3
EXPERTS, TOP_K, EXPERT_DIM = 512, 10, 160
WORLD = 4
RMS_EPS = 1e-6
ACTIVATION_AMAX, INTERMEDIATE_AMAX = 8.0, 16.0
FP4_MAX, E4M3_MAX = 6.0, 448.0
A13 = ACTIVATION_AMAX / (FP4_MAX * E4M3_MAX)
A2 = INTERMEDIATE_AMAX / (FP4_MAX * E4M3_MAX)
WEIGHTS_SEED = 3838

#: The rank shape the modules are built for here (the build's fields, as
#: `gdn.rs` passes them): four ranks of the tensor split.
SHAPE = {
    "ranks": WORLD,
    "key_heads": KEY_HEADS,
    "value_heads": VALUE_HEADS,
    "columns": EXPERT_DIM,
}

#: Bytes of one layer's packed dense weights, of a call's scratch and of its
#: snapshot scratch at that shape: the sizes the package passes
#: (`gdn.rs`'s `weight_bytes`, `scratch_bytes` and `snap_scratch_bytes`), which
#: the modules check against their `kW.total`, `kL.total` and `kS.total`.
WEIGHT_BYTES = 92_377_344
SCRATCH_BYTES = 55_754_752
SNAP_SCRATCH_BYTES = 16_912_384
#: The symmetric buffer the layer reserves: two all-reduces of [4 ranks][256
#: tokens][2560] bf16 and one MiB, every 16-bit word armed with -0.0.
SYMMETRIC_BYTES = 2 * 4 * 256 * HIDDEN * 2 + (1 << 20)

#: The alignment of every page in an arena (`hlse::context::PAGE_ALIGN`).
PAGE_ALIGN = 256
WINDOW_PAGE = WINDOW_ROWS * CONV_DIM * 2
MATRIX_PAGE = VALUE_HEADS * HEAD_DIM * HEAD_DIM * 4
#: A page column's entry that names no page.
NO_PAGE = -1


# ---- NVFP4 (the challenge's `nvfp4.py`) ----

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
BLOCK = 16


def _dequantize(packed, scale, global_scale=1.0):
    table = torch.tensor(
        E2M1 + tuple(-v for v in E2M1),
        device=packed.device,
        dtype=torch.float32,
    )
    low = table[(packed & 0xF).long()]
    high = table[(packed >> 4).long()]
    values = torch.stack((low, high), dim=-1).flatten(-2)
    blocks = values.unflatten(-1, (-1, BLOCK)) * scale.float().unsqueeze(-1)
    return blocks.flatten(-2) * global_scale


def _codes(x):
    a = x.abs()
    magnitude = torch.zeros_like(a, dtype=torch.uint8)
    for bound in BOUNDS:
        magnitude += a > bound
    return magnitude | ((x < 0).to(torch.uint8) << 3)


def _quantize(x, global_scale):
    x = x.float()
    blocks = x.unflatten(-1, (-1, BLOCK))
    scale = (
        (blocks.abs().amax(-1) / 6.0 / global_scale)
        .clamp(max=448.0)
        .to(torch.float8_e4m3fn)
    )
    denom = scale.float().clamp(min=1e-20).unsqueeze(-1) * global_scale
    codes = _codes((blocks / denom).clamp(-6.0, 6.0)).flatten(-2)
    return codes[..., 0::2] | (codes[..., 1::2] << 4), scale


def _fake_quantize(x, global_scale):
    packed, scale = _quantize(x, global_scale)
    return _dequantize(packed, scale, global_scale)


# ---- Weights (the challenge's `generate_weights`, a rank's shards) ----


def _randn(gen, *shape, std=1.0, device):
    return (
        torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
        * std
    )


def _bf16(x):
    return x.to(torch.bfloat16)


def _hyper_connection(gen, device):
    down = _randn(
        gen,
        HC_RANK + HC,
        HC * HIDDEN,
        std=(HC * HIDDEN) ** -0.5 * 2,
        device=device,
    )
    return {
        "norm": _bf16(_randn(gen, HC * HIDDEN, std=0.1, device=device)),
        "down": _bf16(down),
        "up": _bf16(
            _randn(gen, HC * HIDDEN, HC_RANK, std=HC_RANK**-0.5, device=device)
        ),
    }


def _experts(gen, device):
    w13 = _randn(
        gen, EXPERTS, 2 * EXPERT_DIM, HIDDEN, std=HIDDEN**-0.5, device=device
    )
    w2 = _randn(
        gen,
        EXPERTS,
        HIDDEN,
        EXPERT_DIM,
        std=(EXPERT_DIM * WORLD) ** -0.5,
        device=device,
    )
    scale13 = float(w13.abs().amax()) / (FP4_MAX * E4M3_MAX)
    scale2 = float(w2.abs().amax()) / (FP4_MAX * E4M3_MAX)
    packed13, sf13 = _quantize(w13, scale13)
    packed2, sf2 = _quantize(w2, scale2)
    full = torch.full((EXPERTS,), 1.0, device=device)
    return {
        "w13": packed13,
        "w13_sf": sf13,
        "w13_gs": full * scale13,
        "w2": packed2,
        "w2_sf": sf2,
        "w2_gs": full * scale2,
    }


def generate_weights(seed: int = WEIGHTS_SEED) -> list[dict]:
    """Each rank's shards on its own GPU; replicated ones equal everywhere."""
    gen = torch.Generator(device="cuda:0").manual_seed(seed)
    device = "cuda:0"
    shared = {
        "attn_hc": _hyper_connection(gen, device),
        "mlp_hc": _hyper_connection(gen, device),
        "gate": _bf16(
            _randn(gen, EXPERTS, HIDDEN, std=HIDDEN**-0.5 * 2, device=device)
        ),
        "shared_expert_gate": _bf16(
            _randn(gen, 1, HIDDEN, std=HIDDEN**-0.5, device=device)
        ),
    }
    out = []
    for rank in range(WORLD):
        local = {
            "in_proj_qkvz": _bf16(
                _randn(
                    gen,
                    CONV_DIM + Z_DIM,
                    HIDDEN,
                    std=HIDDEN**-0.5,
                    device=device,
                )
            ),
            "in_proj_ba": _bf16(
                _randn(
                    gen,
                    2 * VALUE_HEADS,
                    HIDDEN,
                    std=HIDDEN**-0.5,
                    device=device,
                )
            ),
            "conv1d": _bf16(
                _randn(gen, CONV_DIM, CONV_WIDTH, std=0.5, device=device)
            ),
            "A_log": torch.log(
                torch.rand(VALUE_HEADS, generator=gen, device=device) * 15 + 1
            ),
            "dt_bias": _bf16(_randn(gen, VALUE_HEADS, std=1.0, device=device)),
            "norm": _bf16(1 + _randn(gen, HEAD_DIM, std=0.05, device=device)),
            "out_proj": _bf16(
                _randn(
                    gen,
                    HIDDEN,
                    Z_DIM,
                    std=(Z_DIM * WORLD) ** -0.5,
                    device=device,
                )
            ),
            "shared_gate_up": _bf16(
                _randn(
                    gen, 2 * EXPERT_DIM, HIDDEN, std=HIDDEN**-0.5, device=device
                )
            ),
            "shared_down": _bf16(
                _randn(
                    gen,
                    HIDDEN,
                    EXPERT_DIM,
                    std=(EXPERT_DIM * WORLD) ** -0.5,
                    device=device,
                )
            ),
            **_experts(gen, device),
        }
        target = f"cuda:{rank}"
        ranked = {
            key: (
                {name: t.to(target) for name, t in value.items()}
                if isinstance(value, dict)
                else value.to(target)
            )
            for key, value in shared.items()
        }
        ranked |= {key: value.to(target) for key, value in local.items()}
        out.append(ranked)
    return out


# ---- The routed experts as the model registers them ----
#
# The arithmetic of the weight store's layouts (`backends/weights/src/
# layout.rs`: `held_rows`, `held_position`; `Layout::extents` and
# `Padding::whole` in `sdk/hlse/src/lib.rs`), over index tensors: each maps an
# element of a row-major matrix, its row already moved to its held row, to its
# offset in the held matrix of `rows` x `cols` elements (the matrix's extents
# after its padding).

#: The edge of the 128 x 4 atom a block-scale tile holds (`Tiles::Swizzled`,
#: `Tiles::SwizzledK`): the block-scaled tensor cores' scale layout.
SCALE_ATOM_ROWS, SCALE_ATOM_COLUMNS = 128, 4


def _whole(extent: int, multiple: int) -> int:
    """`extent` extended to whole multiples of `multiple` (`Padding::whole`)."""
    return -(-extent // multiple) * multiple


def _interleaved(rows: int, block: int, device) -> torch.Tensor:
    """The held row of each row of a stack of two halves (`Rows::Interleaved`).

    The halves alternate in blocks of `block` rows, the second half's block
    first: a stack of up rows then gate rows holds gate, up, gate, up, ...
    """
    row = torch.arange(rows, device=device)
    half = rows // 2
    within = row % half
    first = (row < half).long()
    return (2 * (within // block) + first) * block + within % block


def _blocked(
    row: torch.Tensor,
    column: torch.Tensor,
    rows: int,
    cols: int,
    tile: tuple[int, int, int],
    column_major: bool,
) -> torch.Tensor:
    """Offsets under `Tiles::Blocked { rows, columns, width, column_major }`.

    Tiles of `tile[0]` rows by `tile[1]` columns, edge tiles unpadded, each
    held as its runs of `tile[2]` columns over its rows; tiles follow each
    other along the row (row-major) or down the column (column-major).
    """
    height_max, width_max, width = tile
    top = row // height_max * height_max
    left = column // width_max * width_max
    height = (rows - top).clamp(max=height_max)
    if column_major:
        base = left * rows + top * (cols - left).clamp(max=width_max)
    else:
        base = top * cols + left * height
    run = (column - left) // width * height + row - top
    return base + run * width + column % width


def _swizzled(
    row: torch.Tensor,
    column: torch.Tensor,
    rows: int,
    cols: int,
    k_major: bool,
) -> torch.Tensor:
    """Offsets under `Tiles::Swizzled` (atoms along the row) or `SwizzledK`.

    A 128 x 4 atom holds row `r`'s four scales at `(r % 32) * 16 + (r % 128 /
    32) * 4`; `SwizzledK` orders the atoms of one four-column group of every
    128-row band before the next group's.
    """
    atom_rows, atom_cols = SCALE_ATOM_ROWS, SCALE_ATOM_COLUMNS
    if k_major:
        atom = (column // atom_cols) * -(-rows // atom_rows) + row // atom_rows
    else:
        atom = (row // atom_rows) * -(-cols // atom_cols) + column // atom_cols
    within = (row % 32) * 16 + (row % atom_rows) // 32 * 4 + column % atom_cols
    return atom * atom_rows * atom_cols + within


def _held(
    matrices: torch.Tensor,
    held_rows: torch.Tensor,
    extents: tuple[int, int],
    offsets,
) -> torch.Tensor:
    """`matrices` [E, rows, cols] of bytes in a layout, every padding zero.

    Element (r, c) of each matrix lies at `offsets(held_rows[r], c)` of its
    held matrix of `extents`.
    """
    stack, rows, cols = matrices.shape
    device = matrices.device
    column = torch.arange(cols, device=device)
    at = offsets(held_rows[:, None], column[None, :]).flatten()
    held = torch.zeros(
        stack, extents[0] * extents[1], dtype=torch.uint8, device=device
    )
    held[:, at] = matrices.view(torch.uint8).flatten(1)
    return held.view(stack, *extents)


def held_experts(w: dict) -> tuple[torch.Tensor, ...]:
    """A rank's routed experts in the layouts a linear-attention layer reads.

    The four matrices the model registers once for prefill and decode, in the
    layouts `src/layer.rs`'s `Projection` states for `LinearAttention`, with
    the extents `src/kernels/experts.rs`'s `check_stacks` holds the chain to:

    - `up_gate` [E][2 ED][H / 2] E2M1 pairs: each expert's up rows then its
      gate rows (`layers::nn::experts`'s stack order), interleaved in blocks
      of 16 rows (`Rows::Interleaved { block: 16 }`, a gate block first), rows
      padded to 64, in 128-row x 32-byte tiles of 16-byte runs, tiles along
      the row (`Tiles::Blocked`, row-major);
    - `up_gate_scales` [E][2 ED padded to 128][H / 16] E4M3, rows
      interleaved alike, in 128 x 4 atoms along the row (`Tiles::Swizzled`);
    - `down` [E][H][ED / 2] E2M1 pairs, columns padded to 16 bytes, in the
      same tiles placed down the column (`Tiles::Blocked`, column-major);
    - `down_scales` [E][H][ED / 16 padded to 4] E4M3, in 128 x 4 atoms of
      every 128-row band of one four-column group before the next group's
      (`Tiles::SwizzledK`).

    The layouts' padding holds zeros. The generated `w13` holds each expert's
    gate rows `0 .. ED`, then its up rows `ED .. 2 ED`.
    """
    device = w["w13"].device
    rows13 = 2 * EXPERT_DIM
    index = torch.arange(EXPERT_DIM, device=device)
    up_then_gate = torch.cat((index + EXPERT_DIM, index))
    interleaved = _interleaved(rows13, 16, device)
    tile = (128, 32, 16)

    # The first product's values: rows padded to 64, then the tiles.
    value_cols = HIDDEN // 2
    value_rows = _whole(rows13, 64)
    up_gate = _held(
        w["w13"][:, up_then_gate],
        interleaved,
        (value_rows, value_cols),
        lambda r, c: _blocked(r, c, value_rows, value_cols, tile, False),
    )
    scale_cols = HIDDEN // 16
    up_gate_scales = _held(
        w["w13_sf"].view(torch.uint8)[:, up_then_gate],
        interleaved,
        (_whole(rows13, SCALE_ATOM_ROWS), _whole(scale_cols, 4)),
        lambda r, c: _swizzled(r, c, rows13, scale_cols, False),
    )

    # The second product's values: columns padded to 16 bytes.
    stored = torch.arange(HIDDEN, device=device)
    down_cols = _whole(EXPERT_DIM // 2, 16)
    down = _held(
        w["w2"],
        stored,
        (HIDDEN, down_cols),
        lambda r, c: _blocked(r, c, HIDDEN, down_cols, tile, True),
    )
    down_scale_cols = EXPERT_DIM // 16
    down_scales = _held(
        w["w2_sf"].view(torch.uint8),
        stored,
        (_whole(HIDDEN, SCALE_ATOM_ROWS), _whole(down_scale_cols, 4)),
        lambda r, c: _swizzled(r, c, HIDDEN, down_scale_cols, True),
    )
    return (
        up_gate,
        up_gate_scales.view(torch.float8_e4m3fn),
        down,
        down_scales.view(torch.float8_e4m3fn),
    )


def pack_inputs(w: dict) -> list[torch.Tensor]:
    """A rank's dense shards and scales in the order and shapes of `pack.h`."""
    hc = (w["attn_hc"], w["mlp_hc"])
    f32 = torch.float32
    return [
        hc[0]["down"].contiguous(),
        hc[0]["up"].contiguous(),
        hc[0]["norm"].to(f32).contiguous(),
        hc[1]["down"].contiguous(),
        hc[1]["up"].contiguous(),
        hc[1]["norm"].to(f32).contiguous(),
        torch.cat((w["in_proj_qkvz"], w["in_proj_ba"])).contiguous(),
        w["conv1d"].to(f32).contiguous(),
        w["A_log"].to(f32).contiguous(),
        w["dt_bias"].to(f32).contiguous(),
        w["norm"].to(f32).contiguous(),
        w["out_proj"].contiguous(),
        torch.cat(
            (w["gate"], w["shared_gate_up"], w["shared_expert_gate"])
        ).contiguous(),
        w["shared_down"].contiguous(),
        # The [up, gate] tensor scales, one value serving both.
        torch.stack((w["w13_gs"], w["w13_gs"])).to(f32).contiguous(),
        w["w2_gs"].to(f32).contiguous(),
        torch.full((1,), A13, dtype=f32, device=w["gate"].device),
        torch.full((1,), A2, dtype=f32, device=w["gate"].device),
    ]


# ---- A step (requests, their pages) ----


@dataclass(frozen=True)
class Request:
    """One request of a step.

    ``fresh`` starts at position 0 (a zero state), ``padding`` names no page,
    ``checkpoint`` keeps the state after that position of the span (-1 for
    none), ``live_last`` makes its last position's token page the live page.
    ``queries`` is its own positions, the first of the span (0: the whole
    span), as a verification row of fewer drafts than the step's stride
    holds: the rest of its span is padding, no request's positions.
    """

    fresh: bool = False
    padding: bool = False
    checkpoint: int = -1
    live_last: bool = False
    queries: int = 0

    def positions(self, span: int) -> int:
        """The request's own positions of a step of ``span``."""
        return self.queries or span


@dataclass
class Case:
    span: int
    requests: list[Request]
    seed: int

    @property
    def tokens(self) -> int:
        return self.span * len(self.requests)


@dataclass
class Arena:
    """One field's arena on one rank: the pages a step names, noise around."""

    data: torch.Tensor  # uint8
    page_bytes: int
    live: list[int]
    check: list[int]
    token: list[int]
    named: list[int] = field(default_factory=list)


START = 100  # positions every request has seen before the step


def _place(count: int, page_bytes: int, chooser: random.Random) -> list[int]:
    """Byte offsets of ``count`` pages, permuted, each after a gap."""
    stride = -(-page_bytes // PAGE_ALIGN) * PAGE_ALIGN
    order = list(range(count))
    chooser.shuffle(order)
    offsets, at = [0] * count, 0
    for index in order:
        at += chooser.randrange(1, 4) * PAGE_ALIGN
        offsets[index] = at
        at += stride
    return offsets + [at + PAGE_ALIGN]


def make_arena(case: Case, page_bytes: int, device, chooser) -> Arena:
    """Pages for every request's live, checkpoint and token pages."""
    n = len(case.requests)
    span = case.span
    count = 2 * n + case.tokens
    *offsets, total = _place(count, page_bytes, chooser)
    data = torch.randint(
        0,
        256,
        (total,),
        dtype=torch.uint8,
        device=device,
        generator=torch.Generator(device=device).manual_seed(
            chooser.randrange(1 << 30)
        ),
    )
    live, check, token, kept = [], [], [], []
    for r, req in enumerate(case.requests):
        live.append(NO_PAGE if req.padding else offsets[r])
        check.append(
            offsets[n + r]
            if req.checkpoint >= 0 and not req.padding
            else NO_PAGE
        )
        own = req.positions(span)
        for t in range(span):
            if span == 1 or req.padding:
                token.append(NO_PAGE)
            elif req.live_last and t == own - 1:
                token.append(live[-1])
            else:
                token.append(offsets[2 * n + r * span + t])
            # A padding position's token page is named, as the step's token
            # pages name one for every position, and keeps nothing.
            if t < own:
                kept.append(token[-1])
    arena = Arena(data, page_bytes, live, check, token)
    arena.named = sorted({o for o in live + check + kept if o >= 0})
    return arena


def page(arena: Arena, offset: int, dtype, shape) -> torch.Tensor:
    return (
        arena.data[offset : offset + arena.page_bytes].view(dtype).view(shape)
    )


# ---- The reference (the challenge's `reference.py`, this state contract) ----


def _combine_norm(hidden, block_output, logits, weight):
    tokens = hidden.shape[0]
    h = hidden.float().view(tokens, HC, HIDDEN)
    gain = 2.0 * torch.sigmoid(logits.float() / HC)
    h = _bf16(h + block_output.float()[:, None, :] * gain[:, :, None]).float()
    normed = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + RMS_EPS)
    normed = _bf16(normed * (1.0 + weight.float().view(HC, HIDDEN))).float()
    return h, normed


def _mix(normed, hc):
    tokens = normed.shape[0]
    both = normed.flatten(1) @ hc["down"].float().T
    low, injection = both[:, :HC_RANK], both[:, HC_RANK : HC_RANK + HC]
    low = _bf16(F.silu(low / HC)).float()
    gate = _bf16(low @ hc["up"].float().T).float().view(tokens, HC, HIDDEN)
    mixed = _bf16((torch.sigmoid(gate) * normed).mean(1)).float()
    return mixed, _bf16(injection)


def _conv(x, windows, span, weight):
    """Each request's conv over its window then its positions.

    Returns the outputs and each request's window after each position.
    """
    out = torch.empty_like(x)
    after = []
    for b, history in enumerate(windows):
        rows = torch.cat((history.float(), x[b * span : (b + 1) * span]))
        for t in range(span):
            win = rows[t : t + CONV_WIDTH]
            out[b * span + t] = F.silu((win * weight.float().T).sum(0))
        after.append([rows[t + 1 : t + 1 + WINDOW_ROWS] for t in range(span)])
    return out, after


def _delta_rule(mixed, b_in, a_in, matrices, span, w):
    """The gated delta rule from each request's state.

    Returns the outputs and each request's state after each position.
    """
    q_end = KEY_HEADS * HEAD_DIM
    k_end = 2 * q_end
    out = torch.empty(
        mixed.shape[0], VALUE_HEADS, HEAD_DIM, device=mixed.device
    )
    group = VALUE_HEADS // KEY_HEADS
    after = []
    for r, state in enumerate(matrices):
        s = state.clone()  # [head, value, key]
        states = []
        for t in range(span):
            i = r * span + t
            q = mixed[i, :q_end].view(KEY_HEADS, HEAD_DIM)
            k = mixed[i, q_end:k_end].view(KEY_HEADS, HEAD_DIM)
            v = mixed[i, k_end:].view(VALUE_HEADS, HEAD_DIM)
            q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
            q = q * HEAD_DIM**-0.5
            k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
            q = q.repeat_interleave(group, 0)
            k = k.repeat_interleave(group, 0)
            decay = torch.exp(
                -torch.exp(w["A_log"])
                * F.softplus(a_in[i].float() + w["dt_bias"].float())
            )
            beta = torch.sigmoid(b_in[i].float())
            s = s * decay[:, None, None]
            delta = (v - (s * k[:, None, :]).sum(-1)) * beta[:, None]
            s = s + delta[:, :, None] * k[:, None, :]
            out[i] = (s * q[:, None, :]).sum(-1)
            states.append(s)
        after.append(states)
    return out, after


def _gdn(x, windows, matrices, span, w):
    qkvz = x @ w["in_proj_qkvz"].float().T
    ba = x @ w["in_proj_ba"].float().T
    b_in, a_in = _bf16(ba[:, :VALUE_HEADS]), _bf16(ba[:, VALUE_HEADS:])
    mixed = _bf16(qkvz[:, :CONV_DIM]).float()
    z = _bf16(qkvz[:, CONV_DIM:]).float()
    conv_out, window_after = _conv(mixed, windows, span, w["conv1d"])
    o, matrix_after = _delta_rule(
        _bf16(conv_out).float(), b_in, a_in, matrices, span, w
    )
    o = _bf16(o).float()
    o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + RMS_EPS)
    o = o * w["norm"].float() * torch.sigmoid(z.view(-1, VALUE_HEADS, HEAD_DIM))
    y = _bf16(o.flatten(1)).float() @ w["out_proj"].float().T
    return y, window_after, matrix_after


def _route(x, gate):
    logits = x @ gate.float().T
    top, ids = logits.topk(TOP_K, dim=-1)
    return ids, torch.softmax(top, dim=-1)


def _moe(x, ids, weights, w):
    out = torch.zeros_like(x)
    quantized = _fake_quantize(x, A13)
    for e in ids.unique().tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        w13 = _dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e])
        w2 = _dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e])
        h = quantized[rows] @ w13.T
        h = _fake_quantize(F.silu(h[:, :EXPERT_DIM]) * h[:, EXPERT_DIM:], A2)
        out.index_add_(0, rows, (h @ w2.T) * weights[rows, slot, None])
    return out


def _shared(x, w):
    h = x @ w["shared_gate_up"].float().T
    h = F.silu(h[:, :EXPERT_DIM]) * h[:, EXPERT_DIM:]
    gate = torch.sigmoid(x @ w["shared_expert_gate"].float().T)
    return (_bf16(h).float() @ w["shared_down"].float().T) * gate


def reference(inputs: dict, weights: list[dict], sources: list[dict], span):
    """The layer in float32 on cuda:0, every rank's share summed."""
    device = "cuda:0"
    on = lambda t: t.to(device)  # noqa: E731
    w0 = weights[0]
    hc_a = {k: on(v) for k, v in w0["attn_hc"].items()}
    hc_m = {k: on(v) for k, v in w0["mlp_hc"].items()}
    h1, normed = _combine_norm(
        on(inputs["streams"]),
        on(inputs["output"]),
        on(inputs["logits"]),
        hc_a["norm"],
    )
    block_in, logits1 = _mix(normed, hc_a)

    attn = torch.zeros(block_in.shape[0], HIDDEN, device=device)
    windows_after, matrices_after = [], []
    for rank, w in enumerate(weights):
        local = {k: on(v) for k, v in w.items() if isinstance(v, torch.Tensor)}
        y, wa, ma = _gdn(
            block_in,
            [on(s) for s in sources[rank]["windows"]],
            [on(s) for s in sources[rank]["matrices"]],
            span,
            local,
        )
        attn += _bf16(y).float()
        windows_after.append(wa)
        matrices_after.append(ma)

    h2, normed = _combine_norm(
        _bf16(h1.flatten(1)), _bf16(attn), logits1, hc_m["norm"]
    )
    block_in, logits2 = _mix(normed, hc_m)
    ids, route_weights = _route(block_in, on(w0["gate"]))
    out = torch.zeros_like(block_in)
    for w in weights:
        local = {k: on(v) for k, v in w.items() if isinstance(v, torch.Tensor)}
        moe = _moe(block_in, ids, route_weights, local) + _shared(
            block_in, local
        )
        out += _bf16(moe).float()
    return {
        "streams": _bf16(h2.flatten(1)),
        "output": _bf16(out),
        "logits": logits2,
        "windows": windows_after,
        "matrices": matrices_after,
    }


ROW_FACTOR = 5.0
ROW_NORM_FLOOR = 0.1


def compare(output, ref, tol):
    """The challenge's `checks.compare`: relative L2, and per row."""
    out, r = output.float(), ref.float().to(output.device)
    assert out.shape == r.shape, (out.shape, r.shape)
    assert torch.isfinite(out).all(), "NaN or Inf"
    diff = out - r
    err = float(diff.norm() / r.norm().clamp(min=1e-12))
    rows = diff.flatten(1).norm(dim=-1) if r.dim() > 1 else diff.abs()
    norms = r.flatten(1).norm(dim=-1) if r.dim() > 1 else r.abs()
    floor = (ROW_NORM_FLOOR * norms.mean()).clamp(min=1e-12)
    worst = float((rows / torch.maximum(norms, floor)).max())
    ok = err <= tol and worst <= ROW_FACTOR * tol
    return ok, f"{err:.3e} (worst row {worst:.3e}, bound {tol:g})"


# ---- The modules, the multicast buffer ----


class LayerCall(ctypes.Structure):
    """`hlse_gdn_layer_call` (`gdn_layer.h`)."""

    _fields_ = (
        [
            (name, ctypes.c_void_p)
            for name in (
                "streams",
                "output",
                "logits",
                "weights",
                "up_gate",
                "up_gate_scales",
                "down",
                "down_scales",
                "snap_scratch",
                "window",
                "matrices",
                "window_pages",
                "window_checkpoint_pages",
                "window_token_pages",
                "matrix_pages",
                "matrix_checkpoint_pages",
                "matrix_token_pages",
                "lengths",
                "queries",
                "checkpoints",
                "unicast",
                "multicast",
                "peers",
                "local",
                "scratch",
                "streams_out",
                "output_out",
                "logits_out",
            )
        ]
        + [
            (name, ctypes.c_int64)
            for name in (
                "weight_bytes",
                "snap_scratch_bytes",
                "region_bytes",
                "local_bytes",
                "scratch_bytes",
                "rank",
                "ranks",
                "tokens",
                "requests",
                "span",
                "per_token",
                "multiprocessors",
                "part",
            )
        ]
        + [("error", ctypes.c_char * 512)]
    )


class PackCall(ctypes.Structure):
    """`hlse_gdn_pack_call` (`pack.h`)."""

    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "attn_down",
            "attn_up",
            "attn_norm",
            "mlp_down",
            "mlp_up",
            "mlp_norm",
            "in_proj",
            "conv",
            "a_log",
            "dt_bias",
            "norm",
            "out_proj",
            "router",
            "shared_down",
            "up_gate_scale",
            "down_scale",
            "hidden_scale",
            "gated_scale",
            "packed",
        )
    ] + [("packed_bytes", ctypes.c_int64), ("error", ctypes.c_char * 512)]


def module_files(source: str) -> dict[str, Path]:
    """The files of the package's module `source` (`CHAIN` or `PACK`).

    As `gdn.rs` states them: each file by the name the module's build
    directory holds it under, which its includes and build module name it by.
    """
    text = MODULE_SOURCES.read_text()
    found = re.search(
        rf"const {source}: Source = Source::Cuda {{(.*?)\n}};", text, re.S
    )
    assert found is not None, f"{MODULE_SOURCES} states no module {source}"
    files = re.findall(r'kernel_file!\("([^"]+)",\s*"([^"]+)"\)', found[1])
    assert files, f"the module {source} names no files"
    return {name: KERNELS / path for name, path in files}


def _build(source: str, directory: Path):
    """Builds the package's module `source` as its build module states it.

    The module's files are staged in a directory of their own under the names
    the package gives them, as the compile base stages a module's sources;
    the result is the module's library.
    """
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, "the CUDA toolkit compiles the modules"
    package = directory / f"{source.lower()}-sources"
    package.mkdir()
    for name, path in module_files(source).items():
        shutil.copyfile(path, package / name)
    sys.path.insert(0, str(COMPILE))
    try:
        from hlse_compile import toolchain as toolchains
        from hlse_compile.request import Target

        spec = importlib.util.spec_from_file_location(
            f"fused_gdn_{source.lower()}_build", package / "build.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = directory / source.lower()
        output.mkdir()
        host = toolchains.host_compiler()
        assert "available" in host, host.get("missing")
        toolchain = types.SimpleNamespace(
            require_cuda=lambda: types.SimpleNamespace(
                nvcc=str(Path(CUDA_HOME) / "bin" / "nvcc"),
                stubs=str(Path(CUDA_HOME) / "lib64" / "stubs"),
                lib=str(Path(CUDA_HOME) / "lib64"),
            ),
            require_kernels=lambda: types.SimpleNamespace(include=str(INCLUDE)),
            require_host_compiler=lambda: toolchains.HostCompiler(
                **host["available"]
            ),
        )
        request = types.SimpleNamespace(
            module=source,
            package=package,
            output=output,
            target=Target.named("sm_100a"),
            # Each module is one translation unit: one compiler at a time.
            jobs=1,
            toolchain=toolchain,
            field=SHAPE.__getitem__,
        )
        module.compile(request)
    finally:
        sys.path.remove(str(COMPILE))
    library = ctypes.CDLL(str(output / "module.so"))
    library.hlse_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.hlse_launch.restype = ctypes.c_int32
    return library


def _check(result, what):
    assert result == 0, f"{what}: CUDA driver error {result}"


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle_types", ctypes.c_int),
        ("location", _Location),
        ("win32", ctypes.c_void_p),
        ("compression", ctypes.c_ubyte),
        ("rdma", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _Access(ctypes.Structure):
    _fields_ = [("location", _Location), ("flags", ctypes.c_int)]


class _MulticastProp(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_uint),
        ("size", ctypes.c_size_t),
        ("handle_types", ctypes.c_ulonglong),
        ("flags", ctypes.c_ulonglong),
    ]


@dataclass
class Symmetric:
    """The layer's symmetric buffer as `hlse::collective::Symmetric`."""

    extent: int
    multicast: int
    unicast: list[int]
    peers: int


def symmetric(size: int) -> Symmetric:
    """A multicast object over one allocation per GPU, every 16-bit word -0.0.

    As the challenge's ``comm.py`` makes it; every GPU reads every rank's
    memory at ``peers + r * extent``.
    """
    cu = _driver()
    devices = list(range(WORLD))
    for device in devices:
        torch.cuda.set_device(device)
        torch.zeros(1, device=device)
    prop = _MulticastProp(WORLD, size, 0, 0)
    granularity = ctypes.c_size_t()
    _check(
        cu.cuMulticastGetGranularity(
            ctypes.byref(granularity), ctypes.byref(prop), 1
        ),
        "granularity",
    )
    extent = -(-size // granularity.value) * granularity.value
    prop.size = extent
    handle = ctypes.c_uint64()
    _check(
        cu.cuMulticastCreate(ctypes.byref(handle), ctypes.byref(prop)),
        "cuMulticastCreate",
    )
    for device in devices:
        dev = ctypes.c_int()
        _check(cu.cuDeviceGet(ctypes.byref(dev), device), "cuDeviceGet")
        _check(cu.cuMulticastAddDevice(handle, dev), "cuMulticastAddDevice")
    access = (_Access * WORLD)(*[_Access(_Location(1, d), 3) for d in devices])

    def mapped(target, bytes_, at=None, va=None):
        if va is None:
            va = ctypes.c_uint64()
            _check(
                cu.cuMemAddressReserve(
                    ctypes.byref(va),
                    ctypes.c_size_t(bytes_),
                    ctypes.c_size_t(0),
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                ),
                "reserve",
            )
        address = va.value + (at or 0)
        _check(
            cu.cuMemMap(
                ctypes.c_uint64(address),
                ctypes.c_size_t(extent),
                ctypes.c_size_t(0),
                target,
                ctypes.c_uint64(0),
            ),
            "map",
        )
        _check(
            cu.cuMemSetAccess(
                ctypes.c_uint64(address),
                ctypes.c_size_t(extent),
                access,
                ctypes.c_size_t(WORLD),
            ),
            "access",
        )
        return va

    memory = []
    for device in devices:
        torch.cuda.set_device(device)
        alloc = _AllocProp(type=1, location=_Location(1, device))
        h = ctypes.c_uint64()
        _check(
            cu.cuMemCreate(
                ctypes.byref(h),
                ctypes.c_size_t(extent),
                ctypes.byref(alloc),
                ctypes.c_uint64(0),
            ),
            "cuMemCreate",
        )
        _check(
            cu.cuMulticastBindMem(
                handle,
                ctypes.c_size_t(0),
                h,
                ctypes.c_size_t(0),
                ctypes.c_size_t(extent),
                ctypes.c_ulonglong(0),
            ),
            "bind",
        )
        memory.append(h)
    unicast = [mapped(h, extent).value for h in memory]
    multicast = mapped(handle, extent).value
    peers_va = ctypes.c_uint64()
    _check(
        cu.cuMemAddressReserve(
            ctypes.byref(peers_va),
            ctypes.c_size_t(WORLD * extent),
            ctypes.c_size_t(0),
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
        ),
        "reserve",
    )
    for r, h in enumerate(memory):
        mapped(h, extent, at=r * extent, va=peers_va)
    for device in devices:
        torch.cuda.set_device(device)
        _check(
            cu.cuMemsetD16_v2(
                ctypes.c_uint64(unicast[device]),
                ctypes.c_ushort(0x8000),
                ctypes.c_size_t(extent // 2),
            ),
            "sentinel",
        )
        torch.cuda.synchronize(device)
    return Symmetric(extent, multicast, unicast, peers_va.value)


@dataclass
class Layer:
    """Everything a run reads that outlives one case."""

    chain: object
    weights: list[dict]
    packed: list[torch.Tensor]
    #: Each rank's routed experts as the model registers them (`held_experts`).
    experts: list[tuple[torch.Tensor, ...]]
    buffer: Symmetric
    local: list[torch.Tensor]
    scratch: list[torch.Tensor]
    snap_scratch: list[torch.Tensor]
    multiprocessors: int


def make_layer(directory: Path) -> Layer:
    """Builds the modules, packs every rank's weights, makes the buffer."""
    pack = _build("PACK", directory)
    chain = _build("CHAIN", directory)
    weights = generate_weights()
    packed, experts = [], []
    for rank, w in enumerate(weights):
        torch.cuda.set_device(rank)
        experts.append(held_experts(w))
        inputs = pack_inputs(w)
        out = torch.empty(WEIGHT_BYTES, dtype=torch.uint8, device=rank)
        call = PackCall(
            *[t.data_ptr() for t in inputs], out.data_ptr(), WEIGHT_BYTES
        )
        status = pack.hlse_launch(
            ctypes.byref(call), torch.cuda.current_stream(rank).cuda_stream
        )
        assert status == 0, call.error.decode()
        torch.cuda.synchronize(rank)
        packed.append(out)
    buffer = symmetric(SYMMETRIC_BYTES)
    return Layer(
        chain=chain,
        weights=weights,
        packed=packed,
        experts=experts,
        buffer=buffer,
        local=[
            torch.zeros(256, dtype=torch.uint8, device=r) for r in range(WORLD)
        ],
        scratch=[
            torch.empty(SCRATCH_BYTES, dtype=torch.uint8, device=r)
            for r in range(WORLD)
        ],
        snap_scratch=[
            torch.empty(SNAP_SCRATCH_BYTES, dtype=torch.uint8, device=r)
            for r in range(WORLD)
        ],
        multiprocessors=torch.cuda.get_device_properties(
            0
        ).multi_processor_count,
    )


@pytest.fixture(scope="module")
def layer(tmp_path_factory) -> Layer:
    return make_layer(tmp_path_factory.mktemp("fused_gdn_layer"))


@dataclass
class Staged:
    """A case's tensors on the four ranks and its calls, ready to launch."""

    case: Case
    inputs: dict
    sources: list
    arenas: list
    outs: list
    calls: list
    keep: list


def stage(layer: Layer, case: Case) -> Staged:
    """A step's inputs, arenas and calls on the four ranks."""
    chooser = random.Random(case.seed)
    tokens, span, n = case.tokens, case.span, len(case.requests)
    gen = torch.Generator(device="cuda:0").manual_seed(case.seed)
    inputs = {
        "streams": _bf16(_randn(gen, tokens, HC * HIDDEN, device="cuda:0")),
        "output": _bf16(_randn(gen, tokens, HIDDEN, std=0.5, device="cuda:0")),
        "logits": _bf16(_randn(gen, tokens, HC, device="cuda:0")),
    }
    own = [r.positions(span) for r in case.requests]
    lengths = [q if r.fresh else START + q for r, q in zip(case.requests, own)]
    checkpoints = [
        START + r.checkpoint + 1 if r.checkpoint >= 0 else 0
        for r in case.requests
    ]

    arenas, sources, columns, outs = [], [], [], []
    for rank in range(WORLD):
        device = f"cuda:{rank}"
        window = make_arena(case, WINDOW_PAGE, device, chooser)
        matrices = make_arena(case, MATRIX_PAGE, device, chooser)
        windows, states = [], []
        for r, req in enumerate(case.requests):
            w_state = _bf16(
                _randn(gen, WINDOW_ROWS, CONV_DIM, std=0.5, device="cuda:0")
            )
            m_state = _randn(
                gen, VALUE_HEADS, HEAD_DIM, HEAD_DIM, std=0.1, device="cuda:0"
            )
            if not req.padding:
                page(
                    window,
                    window.live[r],
                    torch.bfloat16,
                    (WINDOW_ROWS, CONV_DIM),
                ).copy_(w_state)
                page(
                    matrices,
                    matrices.live[r],
                    torch.float32,
                    (VALUE_HEADS, HEAD_DIM, HEAD_DIM),
                ).copy_(m_state)
            zero = req.fresh or req.padding
            windows.append(torch.zeros_like(w_state) if zero else w_state)
            states.append(torch.zeros_like(m_state) if zero else m_state)
        sources.append({"windows": windows, "matrices": states})
        before = (window.data.clone(), matrices.data.clone())
        col = {
            "window_pages": torch.tensor(
                window.live, dtype=torch.int64, device=device
            ),
            "window_checkpoint_pages": torch.tensor(
                window.check, dtype=torch.int64, device=device
            ),
            "window_token_pages": torch.tensor(
                window.token, dtype=torch.int64, device=device
            ),
            "matrix_pages": torch.tensor(
                matrices.live, dtype=torch.int64, device=device
            ),
            "matrix_checkpoint_pages": torch.tensor(
                matrices.check, dtype=torch.int64, device=device
            ),
            "matrix_token_pages": torch.tensor(
                matrices.token, dtype=torch.int64, device=device
            ),
            "lengths": torch.tensor(lengths, dtype=torch.int32, device=device),
            "queries": torch.tensor(own, dtype=torch.int32, device=device),
            "checkpoints": torch.tensor(
                checkpoints, dtype=torch.int32, device=device
            ),
        }
        arenas.append((window, matrices, before))
        columns.append(col)
        outs.append(
            {
                "streams": torch.empty(
                    tokens, HC * HIDDEN, dtype=torch.bfloat16, device=device
                ),
                "output": torch.empty(
                    tokens, HIDDEN, dtype=torch.bfloat16, device=device
                ),
                "logits": torch.empty(
                    tokens, HC, dtype=torch.bfloat16, device=device
                ),
            }
        )
    staged = [
        {k: v.to(f"cuda:{r}") for k, v in inputs.items()} for r in range(WORLD)
    ]
    for rank in range(WORLD):
        torch.cuda.synchronize(rank)

    calls = []
    for rank in range(WORLD):
        col, out, (window, matrices, _) = (
            columns[rank],
            outs[rank],
            arenas[rank],
        )
        call = LayerCall(
            staged[rank]["streams"].data_ptr(),
            staged[rank]["output"].data_ptr(),
            staged[rank]["logits"].data_ptr(),
            layer.packed[rank].data_ptr(),
            *[matrix.data_ptr() for matrix in layer.experts[rank]],
            layer.snap_scratch[rank].data_ptr(),
            window.data.data_ptr(),
            matrices.data.data_ptr(),
            *[
                col[k].data_ptr()
                for k in (
                    "window_pages",
                    "window_checkpoint_pages",
                    "window_token_pages",
                    "matrix_pages",
                    "matrix_checkpoint_pages",
                    "matrix_token_pages",
                    "lengths",
                    "queries",
                    "checkpoints",
                )
            ],
            layer.buffer.unicast[rank],
            layer.buffer.multicast,
            layer.buffer.peers,
            layer.local[rank].data_ptr(),
            layer.scratch[rank].data_ptr(),
            out["streams"].data_ptr(),
            out["output"].data_ptr(),
            out["logits"].data_ptr(),
            WEIGHT_BYTES,
            SNAP_SCRATCH_BYTES,
            layer.buffer.extent,
            256,
            SCRATCH_BYTES,
            rank,
            WORLD,
            tokens,
            n,
            span,
            int(span > 1),
            layer.multiprocessors,
            0,
        )
        calls.append(call)
    return Staged(case, inputs, sources, arenas, outs, calls, [columns, staged])


def launch(layer: Layer, staged: Staged, parts: bool = False) -> None:
    """Launches the step on every rank, then waits for all of them.

    In one launch of the whole chain, or in ``parts`` as the package issues
    it: the stages up to the routed block's combine, then the state writes on
    a side stream beside the routed block, joined after it.
    """
    for rank, call in enumerate(staged.calls):
        torch.cuda.set_device(rank)
        main = torch.cuda.current_stream(rank)

        def go(part, stream, call=call):
            call.part = part
            status = layer.chain.hlse_launch(
                ctypes.byref(call), stream.cuda_stream
            )
            assert status == 0, call.error.decode()

        if not parts:
            go(0, main)
            continue
        go(1, main)
        go(2, main)
        go(3, main)
    for rank in range(WORLD):
        torch.cuda.synchronize(rank)


def check(layer: Layer, staged: Staged) -> None:
    """Compares a launched step with the reference."""
    case, outs, arenas = staged.case, staged.outs, staged.arenas
    span = case.span
    ref = reference(staged.inputs, layer.weights, staged.sources, span)
    # The outputs of a padding position are no request's.
    live = torch.tensor(
        [
            not r.padding and t < r.positions(span)
            for r in case.requests
            for t in range(span)
        ],
        device="cuda:0",
    )
    failures = []
    for name, tol in (("streams", 2e-2), ("logits", 8e-2), ("output", 0.2)):
        for rank in range(WORLD):
            got = outs[rank][name].to("cuda:0")[live]
            ok, msg = compare(got, ref[name][live], tol)
            if not ok:
                failures.append(f"{name} rank {rank}: {msg}")

    for rank in range(WORLD):
        window, matrices, before = arenas[rank]
        for arena, kind, shape, dtype in (
            (window, "windows", (WINDOW_ROWS, CONV_DIM), torch.bfloat16),
            (
                matrices,
                "matrices",
                (VALUE_HEADS, HEAD_DIM, HEAD_DIM),
                torch.float32,
            ),
        ):
            got, want = [], []
            for r, req in enumerate(case.requests):
                if req.padding:
                    continue
                after = ref[kind][rank][r]
                own = req.positions(span)
                for t in range(own):
                    offset = arena.token[r * span + t]
                    if offset >= 0:
                        got.append(page(arena, offset, dtype, shape))
                        want.append(after[t])
                if req.checkpoint >= 0:
                    got.append(page(arena, arena.check[r], dtype, shape))
                    want.append(after[req.checkpoint])
                # The live state is the one after the request's last own
                # position, whatever padding follows it in the span.
                got.append(page(arena, arena.live[r], dtype, shape))
                want.append(after[own - 1])
            ok, msg = compare(
                torch.stack(got).float().flatten(1),
                torch.stack([x.float() for x in want]).flatten(1),
                5e-2,
            )
            if not ok:
                failures.append(f"{kind} rank {rank}: {msg}")
            untouched = torch.ones_like(arena.data, dtype=torch.bool)
            for offset in arena.named:
                untouched[offset : offset + arena.page_bytes] = False
            original = before[0] if kind == "windows" else before[1]
            if not torch.equal(arena.data[untouched], original[untouched]):
                failures.append(
                    f"{kind} rank {rank}: bytes outside the named pages changed"
                )
    assert not failures, "; ".join(failures)


def run_case(layer: Layer, case: Case, parts: bool = False) -> None:
    """Runs one step on the four ranks and checks it against the reference."""
    staged = stage(layer, case)
    launch(layer, staged, parts)
    check(layer, staged)


def _plain(requests: int) -> list[Request]:
    return [Request() for _ in range(requests)]


DECODE = [Case(1, _plain(t), seed=100 + t) for t in (1, 4, 8, 32, 128, 256)]
VERIFY = [Case(4, _plain(t // 4), seed=200 + t) for t in (4, 8, 32, 128, 256)]


@pytest.mark.parametrize(
    "case",
    DECODE + VERIFY,
    ids=[f"decode-{c.tokens}" for c in DECODE]
    + [f"verify-{c.tokens}" for c in VERIFY],
)
def test_step_matches_the_reference(layer, case):
    """A decode or verification step of every token count the chain serves."""
    run_case(layer, case)


def test_fresh_padding_and_checkpoint_requests(layer):
    """Requests that start at position 0, name no page, or keep a checkpoint.

    A fresh request starts from a zero state, a padding request writes no
    page, a checkpoint inside the span keeps the state after its position,
    and a verification whose last token page is the live page writes it once.
    """
    edges = [
        Request(),
        Request(fresh=True),
        Request(padding=True),
        Request(checkpoint=0),
    ]
    run_case(layer, Case(1, edges, seed=300))
    edges = [
        Request(checkpoint=1),
        Request(fresh=True, live_last=True),
        Request(padding=True),
        Request(live_last=True, checkpoint=3),
    ]
    run_case(layer, Case(4, edges, seed=301))


def test_verification_rows_of_fewer_queries_than_the_span(layer):
    """Rows of different draft counts in one verification step.

    A row that verifies fewer drafts than the step's stride keeps, as its live
    state, the state after its own last position, and writes no state after a
    padding position: what the next step of the row continues from is the
    same whatever the other rows of its step verify.
    """
    rows = [
        Request(queries=1, live_last=True),
        Request(queries=2, live_last=True),
        Request(live_last=True),
        Request(queries=3, live_last=True),
        Request(queries=2, checkpoint=1, live_last=True),
        Request(queries=1, fresh=True, live_last=True),
        Request(padding=True),
        Request(queries=3),
    ]
    run_case(layer, Case(4, rows, seed=302))
    run_case(layer, Case(4, rows, seed=303), True)


def test_mixed_order_of_shapes(layer):
    """Shapes in the order a serving process runs them, repeats included.

    Each step is launched in parts, the state writes beside the routed block.
    """
    order = [
        (4, 64),
        (1, 1),
        (1, 128),
        (4, 1),
        (1, 32),
        (4, 2),
        (1, 256),
        (1, 1),
        (4, 8),
        (1, 64),
    ]
    for index, (span, requests) in enumerate(order):
        run_case(layer, Case(span, _plain(requests), seed=400 + index), True)


# ---- The plan entry ----


class PlanCall(ctypes.Structure):
    """`hlse_plan` (`hlse_plan.h`): what the plan entry reads and writes."""

    _fields_ = [
        ("scratch", ctypes.c_uint64),
        ("scratch_bytes", ctypes.c_int64),
        ("runs", ctypes.c_int32),
        ("workspace_bytes", ctypes.c_int64),
        ("state_bytes", ctypes.c_int64),
    ]


#: The CUDA runtime and driver calls that change a kernel's function
#: attributes, by the name prefix CUPTI reports (runtime names carry a version
#: suffix, such as `cudaFuncSetAttribute_v9000`).
ATTRIBUTE_CALLS = (
    "cudaFuncSetAttribute",
    "cudaFuncSetCacheConfig",
    "cudaFuncSetSharedMemConfig",
    "cuFuncSetAttribute",
    "cuFuncSetCacheConfig",
    "cuFuncSetSharedMemConfig",
    "cuKernelSetAttribute",
    "cuKernelSetCacheConfig",
)

#: CUPTI's driver and runtime API callback domains, and the call-entry site.
CUPTI_DOMAINS = (1, 2)
CUPTI_API_ENTER = 0


class _CallbackData(ctypes.Structure):
    """`CUpti_CallbackData` (`cupti_callbacks.h`), as far as it is read."""

    _fields_ = [
        ("callbackSite", ctypes.c_int),
        ("functionName", ctypes.c_char_p),
        ("functionParams", ctypes.c_void_p),
        ("functionReturnValue", ctypes.c_void_p),
        ("symbolName", ctypes.c_char_p),
        ("context", ctypes.c_void_p),
        ("contextUid", ctypes.c_uint32),
        ("correlationData", ctypes.c_void_p),
        ("correlationId", ctypes.c_uint32),
    ]


_CALLBACK = ctypes.CFUNCTYPE(
    None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p
)


def _cupti():
    """CUPTI of the CUDA libraries torch runs with (the `nvidia` wheels)."""
    import nvidia

    for root in nvidia.__path__:
        for library in sorted(Path(root).glob("*/lib/libcupti.so*")):
            return ctypes.CDLL(str(library))
    return ctypes.CDLL("libcupti.so")


class ApiCalls:
    """The CUDA runtime and driver calls this thread makes while recording.

    CUPTI reports each call on entry through one subscriber of the process;
    the names of the calls made on the recording thread inside a `record`
    block are its `names`.
    """

    def __init__(self):
        self._cupti = _cupti()
        self._thread = threading.get_ident()
        self._recording = False
        self.names: list[str] = []
        # Held for the subscription's life: CUPTI calls it from C.
        self._callback = _CALLBACK(self._entered)
        self._subscriber = ctypes.c_void_p()
        status = self._cupti.cuptiSubscribe(
            ctypes.byref(self._subscriber), self._callback, None
        )
        assert status == 0, f"cuptiSubscribe: CUPTI error {status}"
        for domain in CUPTI_DOMAINS:
            status = self._cupti.cuptiEnableDomain(
                1, self._subscriber, ctypes.c_uint32(domain)
            )
            assert status == 0, f"cuptiEnableDomain: CUPTI error {status}"

    def _entered(self, userdata, domain, cbid, data):
        if not self._recording or threading.get_ident() != self._thread:
            return
        call = ctypes.cast(data, ctypes.POINTER(_CallbackData)).contents
        if call.callbackSite == CUPTI_API_ENTER and call.functionName:
            self.names.append(call.functionName.decode())

    def record(self, work):
        """The names of the calls `work()` makes, and what it returned."""
        self.names = []
        self._recording = True
        try:
            result = work()
        finally:
            self._recording = False
        return list(self.names), result

    def close(self):
        self._cupti.cuptiUnsubscribe(self._subscriber)


def _attribute_calls(names: list[str]) -> list[str]:
    return [name for name in names if name.startswith(ATTRIBUTE_CALLS)]


def test_plan_sets_the_attributes_a_captured_launch_needs(layer, tmp_path):
    """A planned rank's launch, captured in the global mode, sets nothing.

    Under the tensor split the chain is issued as a collective, whose plan
    runs nothing on the device: its plan entry sets the kernels' function
    attributes on the rank's device, and the whole chain's launch, captured
    in the global capture mode as a forward's graph is, then succeeds and
    changes no attribute. The module is a fresh load of the chain (a copy of
    its library), whose kernels hold the device's default attributes, which
    the chain's kernels cannot launch with; the graph is never replayed, so
    no rank waits for the others.
    """
    fresh_path = tmp_path / "chain.so"
    shutil.copyfile(layer.chain._name, fresh_path)
    chain = ctypes.CDLL(str(fresh_path))
    chain.hlse_plan.argtypes = [ctypes.c_void_p] * 3
    chain.hlse_plan.restype = ctypes.c_int32
    chain.hlse_launch.argtypes = [ctypes.c_void_p] * 2
    chain.hlse_launch.restype = ctypes.c_int32

    staged = stage(layer, Case(1, _plain(4), seed=500))
    call = staged.calls[0]
    call.part = 0
    torch.cuda.set_device(0)
    stream = torch.cuda.Stream(device=0)
    handle = ctypes.c_void_p(stream.cuda_stream)

    calls = ApiCalls()
    try:
        plan = PlanCall(0, 0, 0, 0, 0)
        planned, status = calls.record(
            lambda: chain.hlse_plan(
                ctypes.byref(call), ctypes.byref(plan), handle
            )
        )
        assert status == 0, call.error.decode()
        assert plan.runs == 0, "a collective's plan runs nothing"
        assert _attribute_calls(planned), "the plan sets the attributes"

        cu = _driver()
        _check(cu.cuStreamBeginCapture_v2(handle, 0), "cuStreamBeginCapture")
        launched, status = calls.record(
            lambda: chain.hlse_launch(ctypes.byref(call), handle)
        )
        graph = ctypes.c_void_p()
        ended = cu.cuStreamEndCapture(handle, ctypes.byref(graph))
        if graph.value:
            cu.cuGraphDestroy(graph)
    finally:
        calls.close()

    assert status == 0, call.error.decode()
    _check(ended, "cuStreamEndCapture")
    assert not _attribute_calls(launched), _attribute_calls(launched)
