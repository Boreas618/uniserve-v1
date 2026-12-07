"""The short causal convolution's kernels on a GPU.

The kernels are ``packages/kernels/builtin-kernels``' ``recurrent`` sources:
the Triton program (``causal_conv1d.py``) and the CUDA programs
(``causal_conv1d_cuda.cu``). A request's window, its last inputs of every
channel, is a page of the device arena named by its byte offset
(``hlse::context::Field``): the kernels read and write exactly the pages a
step's columns name, wherever they lie, and leave every other byte of the
arena as it was.

Each layout test launches one program over the same step twice, once with the
pages at ``i · page_stride``, the layout of a pool of fixed-size blocks, and
once with the same pages in a permuted order at 256-byte-aligned offsets with
gaps of noise between them, and compares the two bit for bit. The
token-parallel prefill computes every output and window as the one-pass
program does, bit for bit, wherever a request's first token falls in its
tiles.
"""

from __future__ import annotations

import ctypes
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest
from hlse_testing.devices import check_cuda as _checked
from hlse_testing.packages import load_module

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

#: The kernels' sources, as the package compiles them.
KERNELS = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "recurrent"
)
SOURCE = KERNELS / "causal_conv1d.py"
CUDA_SOURCE = KERNELS / "causal_conv1d_cuda.cu"
INCLUDE = (
    Path(__file__).resolve().parents[2]
    / "backends"
    / "builder"
    / "python"
    / "kernels"
    / "src"
    / "hlse_kernels"
    / "include"
)

#: Channels of the convolved rows: not a multiple of any program's tile, so
#: every program covers a partial tile, and a window of them is not a whole
#: number of alignment units.
CHANNELS = 320

#: The alignment of every page in the arena (`hlse::context::PAGE_ALIGN`).
PAGE_ALIGN = 256

#: A page column's entry that names no page: `u64::MAX`, which an int64
#: column holds as −1.
NO_PAGE = -1

#: The tokens one Triton program traverses at a time, as the operator sets it.
TOKENS = 16


@dataclass(frozen=True)
class Row:
    """One request of a step.

    Its new tokens end at position ``end``; it continues from the fixture's
    window ``state`` (``None`` for a padding request, which names no page) and
    keeps a checkpoint at position ``checkpoint`` (zero for none).
    """

    count: int
    end: int
    state: int | None
    checkpoint: int = 0


#: A prompt row from position 70 that keeps a checkpoint at 192, a decode, a
#: padding request, and a verification of three tokens that keeps a
#: checkpoint after its second token.
PROMPT = Row(count=150, end=220, state=0, checkpoint=192)
DECODE = Row(count=1, end=301, state=1)
PADDING = Row(count=1, end=40, state=None)
VERIFY = Row(count=3, end=303, state=2, checkpoint=302)

#: A request whose 63 tokens end one short of the prefill's first 64-token
#: tile, so the next request's first token is that tile's last.
EDGE = Row(count=63, end=100, state=3)


@dataclass
class Step:
    """One step's results.

    Every token's output, the arena before and after the step, the bytes of
    one window, and the byte offsets of the pages the step's columns named.
    """

    out: torch.Tensor
    arena: torch.Tensor
    before: torch.Tensor
    window: int
    named: list[int]

    def page(self, offset: int) -> torch.Tensor:
        """The window the page at byte ``offset`` holds after the step."""
        return self.arena[offset : offset + self.window]

    def untouched(self) -> bool:
        """Whether every byte outside the pages the step named is as it was."""
        outside = torch.ones_like(self.arena, dtype=torch.bool)
        for offset in self.named:
            if offset >= 0:
                outside[offset : offset + self.window] = False
        return torch.equal(self.arena[outside], self.before[outside])


def place(
    pages: int, page_bytes: int, scattered: bool, seed: int
) -> tuple[list[int], int]:
    """Places ``pages`` pages of ``page_bytes`` each in an arena.

    Returns:
        The byte offset of each page and the arena's bytes: page ``i`` at
        ``i · stride`` in the reference layout, and in the scattered one in a
        permuted order, each after a gap of one to eight alignment units.
    """
    stride = -(-page_bytes // PAGE_ALIGN) * PAGE_ALIGN
    if not scattered:
        return [index * stride for index in range(pages)], pages * stride

    chooser = random.Random(seed)
    order = list(range(pages))
    chooser.shuffle(order)
    offsets = [0] * pages
    at = 0
    for index in order:
        at += chooser.randrange(1, 9) * PAGE_ALIGN
        offsets[index] = at
        at += stride
    return offsets, at + PAGE_ALIGN


@pytest.fixture(scope="module")
def inputs() -> dict[str, torch.Tensor]:
    """Every position's inputs a row draws from, and the windows it continues.

    A row's tokens are taken by position, so a row holds the same inputs in
    every step it appears in. The windows are as long as the longest history
    a test convolves.
    """
    generator = torch.Generator(device="cuda").manual_seed(0)

    def normal(*shape: int) -> torch.Tensor:
        values = torch.randn(*shape, device="cuda", generator=generator)
        return values.to(torch.bfloat16)

    return {
        "x": normal(512, CHANNELS),
        "weight": normal(CHANNELS, 4),
        "windows": normal(4, 8, CHANNELS),
    }


def _step(
    inputs: dict[str, torch.Tensor],
    rows: list[Row],
    span: int,
    history: int,
    scattered: bool,
) -> tuple[Step, dict[str, object]]:
    """The arena, columns and activations of a step over ``rows``.

    The rows are laid out at a stride of ``span`` tokens (packed when zero)
    and keep the window after each token when ``span`` is above one. The arena
    holds one page a row, one a row's checkpoint, one a token and one the step
    never names, each holding the same bytes in either layout: a row's page
    its window, every other its own noise.

    Returns:
        The step before its launch, its output still empty, and the operands
        of its launch by name.
    """
    window = history * CHANNELS * 2
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + (span or row.count))
    tokens = offsets[-1]
    pages = 2 * len(rows) + tokens + 1
    seed = len(rows) * 131 + tokens
    placed, size = place(pages, window, scattered, seed)

    generator = torch.Generator(device="cuda").manual_seed(7)
    arena = torch.randint(
        0, 256, (size,), dtype=torch.uint8, device="cuda", generator=generator
    )
    noise = torch.randint(
        0, 256, (pages, window), dtype=torch.uint8, device="cuda",
        generator=generator,
    )  # fmt: skip
    for index, offset in enumerate(placed):
        arena[offset : offset + window] = noise[index]
    for index, row in enumerate(rows):
        if row.state is not None:
            state = inputs["windows"][row.state, :history].contiguous()
            at = placed[index]
            arena[at : at + window] = state.view(torch.uint8).flatten()

    live = [
        placed[index] if row.state is not None else NO_PAGE
        for index, row in enumerate(rows)
    ]
    kept = [
        placed[len(rows) + index]
        if row.checkpoint and row.state is not None
        else NO_PAGE
        for index, row in enumerate(rows)
    ]
    after = placed[2 * len(rows) : 2 * len(rows) + tokens]
    per_token = span > 1
    token_pages = after if per_token else [NO_PAGE] * tokens

    picked = []
    for row in rows:
        picked.append(torch.arange(row.end - row.count, row.end))
        picked.append(torch.zeros((span or row.count) - row.count))
    picked = torch.cat(picked).long().cuda()

    def u32(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    def pages_of(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int64, device="cuda")

    out = torch.empty(tokens, CHANNELS, dtype=torch.bfloat16, device="cuda")
    operands = {
        "x": inputs["x"][picked].contiguous(),
        "out": out,
        "offsets": u32(offsets),
        "queries": u32([row.count for row in rows]),
        "lengths": u32([row.end for row in rows]),
        "pages": pages_of(live),
        "checkpoints": u32([row.checkpoint for row in rows]),
        "checkpoint_pages": pages_of(kept),
        "token_pages": pages_of(token_pages),
        "state": arena.view(torch.bfloat16),
        "per_token": int(per_token),
        "rows": len(rows),
        "tokens": tokens,
    }
    named = live + kept + (after if per_token else [])
    return Step(out, arena, arena.clone(), window, named), operands


def _same(dense: Step, scattered: Step) -> None:
    """Asserts that both steps computed the same outputs and windows."""
    assert torch.equal(dense.out, scattered.out)
    for ours, theirs in zip(dense.named, scattered.named, strict=True):
        assert (ours < 0) == (theirs < 0)
        if ours >= 0:
            assert torch.equal(dense.page(ours), scattered.page(theirs))
    assert scattered.untouched()


#: The steps a test convolves: a packed prompt beside a decode and a padding
#: request, and a verification beside a padding request.
STEPS = [
    pytest.param([PROMPT, DECODE, PADDING], 0, id="packed"),
    pytest.param([VERIFY, PADDING], 3, id="verification"),
]

#: The taps and their spacing: Qwen3.6's four adjacent taps, and three taps
#: two inputs apart, which the CUDA program keeps in its general ring.
SHAPES = [
    pytest.param((4, 1), id="width-4"),
    pytest.param((3, 2), id="width-3-dilated"),
]


@pytest.fixture(scope="module")
def triton_program() -> ModuleType:
    """The Triton program's module, loaded from its file."""
    return load_module("causal_conv1d", SOURCE)


def _triton(program: ModuleType, step: Step, ops: dict, shape: tuple) -> None:
    """Launches the Triton program over a step, as the operator does."""
    width, dilation = shape
    history = (width - 1) * dilation
    block = min(1 << (CHANNELS - 1).bit_length(), 256)
    weight = ops["weight"]
    program._causal_conv1d_kernel[(-(-CHANNELS // block), ops["rows"])](
        ops["x"], weight, step.out, ops["offsets"], ops["queries"],
        ops["lengths"], ops["pages"], ops["checkpoints"],
        ops["checkpoint_pages"], ops["token_pages"], ops["state"],
        ops["x"].stride(0), ops["per_token"], CHANNELS=CHANNELS, WIDTH=width,
        DILATION=dilation, ACTIVATION=True,
        KEPT=1 << (history - 1).bit_length(), BLOCK=block, TOKENS=TOKENS,
        num_warps=4,
    )  # fmt: skip
    torch.cuda.synchronize()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(("rows", "span"), STEPS)
def test_the_triton_program_over_scattered_pages_matches_the_block_layout(
    triton_program, inputs, rows, span, shape
):
    width, dilation = shape
    history = (width - 1) * dilation
    results = []
    for scattered in (False, True):
        step, ops = _step(inputs, rows, span, history, scattered)
        ops["weight"] = inputs["weight"][:, :width].contiguous()
        _triton(triton_program, step, ops, shape)
        results.append(step)

    _same(*results)


# ---- The CUDA programs (`causal_conv1d_cuda.cu`) ----


@pytest.fixture(scope="module")
def cuda_programs(tmp_path_factory):
    """The CUDA programs' modules by taps and spacing.

    Each module holds the three programs, compiled by nvcc from the package's
    source for BF16 inputs with the definitions its build states, once on
    first use.
    """
    from cuda.bindings import driver
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, "the CUDA toolkit compiles the program"
    major, minor = torch.cuda.get_device_capability()
    directory = tmp_path_factory.mktemp("causal_conv1d_cuda")
    modules: dict[tuple[int, int], object] = {}

    def module(width: int, dilation: int) -> object:
        if (width, dilation) in modules:
            return modules[width, dilation]

        cubin = directory / f"conv_{width}_{dilation}.cubin"
        definitions = {
            "HLSE_DTYPE": 1,
            "HLSE_WIDTH": width,
            "HLSE_DILATION": dilation,
            "HLSE_ACTIVATION": 1,
        }
        nvcc = Path(CUDA_HOME) / "bin" / "nvcc"
        subprocess.run(
            [
                str(nvcc),
                "-cubin",
                f"-arch=sm_{major}{minor}a",
                "-std=c++20",
                f"-I{INCLUDE}",
                *[f"-D{name}={value}" for name, value in definitions.items()],
                str(CUDA_SOURCE),
                "-o",
                str(cubin),
            ],
            check=True,
        )
        # The module loads into torch's primary context, made current by its
        # first allocation on the device.
        torch.zeros(1, device="cuda")
        loaded = _checked(driver.cuModuleLoadData(cubin.read_bytes()))
        modules[width, dilation] = loaded
        return loaded

    yield module
    for loaded in modules.values():
        _checked(driver.cuModuleUnload(loaded))


def _launch(module, name: str, grid: tuple, threads: int, arguments: list):
    """Launches program ``name`` of ``module`` and waits for it."""
    from cuda.bindings import driver

    function = _checked(driver.cuModuleGetFunction(module, name.encode()))
    values = tuple(
        value.data_ptr() if isinstance(value, torch.Tensor) else value
        for value, _ in arguments
    )
    types = tuple(kind for _, kind in arguments)
    stream = torch.cuda.current_stream().cuda_stream
    _checked(
        driver.cuLaunchKernel(
            function, *grid, threads, 1, 1, 0, stream, (values, types), 0
        )
    )
    torch.cuda.synchronize()


def _cuda(module, step: Step, ops: dict, prefill: bool) -> None:
    """Launches the CUDA programs over a step, as the operator does.

    A packed step takes the token-parallel prefill when ``prefill``, which
    also writes each request's window and checkpoint window, and the one-pass
    program otherwise.
    """
    pointer, i32 = ctypes.c_void_p, ctypes.c_int32
    x, weight, state = ops["x"], ops["weight"], ops["state"]
    columns = [
        (ops[name], pointer) for name in ("offsets", "queries", "lengths")
    ]
    strides = [(CHANNELS, i32), (x.stride(0), i32)]
    rows, tokens = ops["rows"], ops["tokens"]

    if prefill:
        prefill = [(x, pointer), (weight, pointer), (step.out, pointer)]
        prefill += [*columns, (ops["pages"], pointer)]
        prefill += [(ops["checkpoints"], pointer)]
        prefill += [(ops["checkpoint_pages"], pointer), (state, pointer)]
        prefill += [*strides, (rows, i32), (tokens, i32)]
        grid = (-(-CHANNELS // 128), -(-tokens // 64), 1)
        _launch(module, "causal_conv1d_prefill", grid, 128, prefill)
        return

    short = [(x, pointer), (weight, pointer), (step.out, pointer), *columns]
    short += [(ops[name], pointer) for name in ("pages", "checkpoints")]
    short += [(ops["checkpoint_pages"], pointer)]
    short += [(ops["token_pages"], pointer), (state, pointer)]
    short += [*strides, (ops["per_token"], i32)]
    grid = (-(-CHANNELS // 128), rows, 1)
    _launch(module, "causal_conv1d_short", grid, 128, short)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(
    ("rows", "span", "prefill"),
    [
        pytest.param([PROMPT, DECODE, PADDING], 0, False, id="packed"),
        pytest.param([PROMPT, DECODE, PADDING], 0, True, id="packed-prefill"),
        pytest.param([VERIFY, PADDING], 3, False, id="verification"),
    ],
)
def test_the_cuda_programs_over_scattered_pages_match_the_block_layout(
    cuda_programs, inputs, rows, span, prefill, shape
):
    width, dilation = shape
    history = (width - 1) * dilation
    module = cuda_programs(width, dilation)
    results = []
    for scattered in (False, True):
        step, ops = _step(inputs, rows, span, history, scattered)
        ops["weight"] = inputs["weight"][:, :width].contiguous()
        _cuda(module, step, ops, prefill)
        results.append(step)

    _same(*results)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_prefill_computes_what_the_one_pass_program_does(
    cuda_programs, inputs, shape
):
    """The token-parallel prefill's outputs and windows, bit for bit.

    The tile that holds a request's first token reads its old window and
    writes the new one; here the prompt's first token is the last of the
    first tile, so its first outputs lie in the next tile, whose own outputs
    start after them.
    """
    width, dilation = shape
    history = (width - 1) * dilation
    module = cuda_programs(width, dilation)
    results = []
    for prefill in (False, True):
        step, ops = _step(
            inputs, [EDGE, PROMPT, DECODE, PADDING], 0, history, True
        )
        ops["weight"] = inputs["weight"][:, :width].contiguous()
        _cuda(module, step, ops, prefill)
        results.append(step)

    one_pass, prefilled = results
    assert torch.equal(prefilled.out, one_pass.out)
    for offset in one_pass.named:
        if offset >= 0:
            assert torch.equal(prefilled.page(offset), one_pass.page(offset))
    assert prefilled.untouched()
