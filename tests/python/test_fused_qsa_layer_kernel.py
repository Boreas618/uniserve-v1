"""The sparse layer's native module on four GPUs against its float32 definition.

The module (`packages/models/qwen4-exp/kernels/qsa`) runs one step of a
decoder layer of indexed sparse attention and a sparse MoE over four hyper-
connected streams at four tensor-parallel ranks
(`qwen4_exp::fused::ops::SparseLayer`).
These checks build it as its build module states it, from the files the
package's module description names (`SOURCE` in `src/kernels/qsa/mod.rs`,
staged under the names it gives them; the `hlse_compile.cuda` calls are
recorded and compiled here by nvcc against the compile environment's
CUTLASS). They launch its stages by the codes its header states
(`sparse_layer.h`) in the order the package's kernel sequences them
(`src/kernels/qsa/mod.rs`), with PyTorch's GEMM where the package calls the
runtime's and the cache write of the runtime's `kv_write` (rows rounded into a
BF16 cache, or quantized into an E4M3 cache by each block's growing scale).
The routed experts are handed to the module in the layout the model registers
them in (`held_experts`), and the results are held to the layer's float32
definition.

The definition and the bounds are the uploaded challenge's (`reference.py`,
relative L2 with a row allowed five times the bound): the streams 2%, the next
combine logits 12%, the block output 25% (W4A4 experts, and selection near the
512th group), the step's new key and value rows 10%; the index keys and ring
rows the step writes are held to the cache rows' bound. Where this repository's
layout differs from the challenge's, the definition follows this repository:
keys and values in blocks of 64 positions through block tables (BF16, or E4M3
times a scale a block), BF16 index keys and queries, a ring of four rows with
its rotary coordinates in its own field, and a step's tokens described by their
columns, a decode of one token a request or a verification of four.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
from hlse_testing.devices import check_cuda as _checked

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
        reason="requires four data-center Blackwell GPUs",
    ),
]

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "packages" / "models" / "qwen4-exp"
#: The package's kernel sources, which its module description names files of.
KERNELS = PACKAGE / "kernels"
#: The package's description of the module (`SOURCE`, `Source::Cuda`): each
#: file its build directory holds, by the name its includes and build module
#: use, and the package file it is.
MODULE_SOURCE = PACKAGE / "src" / "kernels" / "qsa" / "mod.rs"
#: The header that states the call structure and the stage codes.
HEADER = KERNELS / "qsa" / "sparse_layer.h"
ABI = (
    ROOT
    / "backends"
    / "builder"
    / "python"
    / "kernels"
    / "src"
    / "hlse_kernels"
    / "include"
)
#: The compile environment, whose `flashinfer-python` installs CUTLASS.
COMPILE_ENVIRONMENT = Path(
    os.environ.get(
        "HLSE_COMPILE_ENVIRONMENT",
        ROOT / "backends" / "builder" / "python" / ".venv",
    )
)

WORLD = 4
HIDDEN, STREAMS, GATE_RANK, DOWN_ROWS = 2560, 4, 320, 336
HEADS, HEAD, INDEX_HEADS, INDEX_HEAD = 6, 256, 4, 128
EXPERTS, TOP, EXPERT_COLUMNS = 512, 10, 160
#: The gated delta layer's shape at the same four ranks
#: (`layers::ops::DeltaShape`), whose routed expert kernel the module runs.
KEY_HEADS, VALUE_HEADS = 4, 12
#: The routed expert kernel's parts of an expert's columns (64, 64, 32), and
#: a row of its quantized input: 1280 bytes of E2M1 codes, 160 E4M3 scales.
EXPERT_PARTS = -(-EXPERT_COLUMNS // 64)
QUANTIZED_ROW = HIDDEN // 2 + HIDDEN // 16
GATE_ROWS, PROJECTION_ROWS = 840, 4224
COMPRESS, BLOCK_TOPK, SELECTION = 4, 512, 2052
PAGE, RING, ROTARY, THETA = 64, 4, 64, 10_000_000.0
EPS = 1e-6
FP4_MAX, E4M3_MAX = 6.0, 448.0
INPUT_SCALE = 8.0 / (FP4_MAX * E4M3_MAX)
INTERMEDIATE_SCALE = 16.0 / (FP4_MAX * E4M3_MAX)
LAMPORT_BYTES = 3 * 256 * 4 * HIDDEN * 2


# --- The module
# -----------------------------------------------------------------------------


@functools.cache
def stages() -> dict[str, int]:
    """The code of each stage, by its name, as the module's header states it.

    `HLSE_SPARSE_PACK_DENSE = 1` of `enum hlse_sparse_layer_stage` is the
    stage `pack_dense`; a launch names a stage and carries its code.
    """
    text = HEADER.read_text()
    found = re.search(
        r"enum hlse_sparse_layer_stage[^{]*\{(.*?)\};", text, re.S
    )
    assert found is not None, f"{HEADER} states no stage enumeration"
    codes = re.findall(r"HLSE_SPARSE_([A-Z_]+)\s*=\s*(\d+)", found[1])
    assert codes, f"{HEADER} names no stage"
    return {name.lower(): int(code) for name, code in codes}


def module_files() -> dict[str, Path]:
    """The module's files as the package's description names them.

    Each file by the name the module's build directory holds it under (which
    its includes and its build module name it by), mapped to the package file
    it is: the description stages, for example, `kernels/swiglu.cuh` beside
    the `qsa/` sources as `swiglu.cuh`.
    """
    text = MODULE_SOURCE.read_text()
    found = re.search(
        r"const SOURCE: Source = Source::Cuda \{(.*?)\n\};", text, re.S
    )
    assert found is not None, f"{MODULE_SOURCE} states no module SOURCE"
    files = re.findall(
        r'kernel_file!\(\s*"([^"]+)",\s*"([^"]+)"\s*\)', found[1]
    )
    assert files, "the module SOURCE names no files"
    return {name: KERNELS / path for name, path in files}


def _cutlass() -> Path:
    found = sorted(
        COMPILE_ENVIRONMENT.glob(
            "lib/python3*/site-packages/flashinfer/data/cutlass/include"
        )
    )
    if not found:
        pytest.skip(
            "the compile environment's CUTLASS headers are not installed"
        )
    return found[0]


def _recorded_build(package: Path) -> tuple[list, list, dict]:
    """The build module's units, libraries and metadata, its calls recorded.

    `package` is the directory the module's files are staged in.
    """
    recorded: dict = {}

    @dataclass
    class Unit:
        source: Path
        standard: str
        includes: tuple = ()
        relaxed_constexpr: bool = False
        definitions: dict | None = None

    def native(request, units, libraries=()):
        recorded["units"] = units
        recorded["libraries"] = list(libraries)

    compile_helper = types.ModuleType("hlse_compile")
    compile_helper.cuda = types.SimpleNamespace(Unit=Unit, native=native)
    compile_helper.fetch = types.SimpleNamespace(
        installed=lambda distribution, path: _cutlass()
    )
    output = package / "metadata"
    output.mkdir(exist_ok=True)
    shape = {
        "ranks": WORLD,
        "heads": HEADS,
        "columns": EXPERT_COLUMNS,
        "key_heads": KEY_HEADS,
        "value_heads": VALUE_HEADS,
    }
    request = types.SimpleNamespace(
        package=package, output=output, field=shape.__getitem__
    )
    saved = sys.modules.get("hlse_compile")
    sys.modules["hlse_compile"] = compile_helper
    try:
        spec = importlib.util.spec_from_file_location(
            "sparse_layer_build", package / "build.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.compile(request)
    finally:
        if saved is None:
            del sys.modules["hlse_compile"]
        else:
            sys.modules["hlse_compile"] = saved
    metadata = json.loads((output / "metadata.json").read_text())
    return recorded["units"], recorded["libraries"], metadata


class Module:
    """The compiled module and its entry, launched with a call structure."""

    def __init__(self, directory: Path):
        from torch.utils.cpp_extension import CUDA_HOME

        # The module's files staged under the names the package gives them,
        # in a directory named by their contents, as the compile base stages
        # a module's sources.
        files = module_files()
        digest = hashlib.sha256()
        for name, path in sorted(files.items()):
            digest.update(name.encode() + b"\0" + path.read_bytes())
        key = digest.hexdigest()[:16]
        package = directory / f"sources-{key}"
        for name, path in files.items():
            (package / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, package / name)
        units, libraries, metadata = _recorded_build(package)
        self.fields = list(metadata["signature"])
        library = directory / f"module-{key}.so"
        nvcc = str(Path(CUDA_HOME) / "bin" / "nvcc")
        if not library.exists():
            objects, jobs = [], []
            for unit in units:
                obj = directory / f"{Path(unit.source).name}.o"
                command = [
                    nvcc,
                    "-c",
                    "-O3",
                    f"-std={unit.standard}",
                    "-arch=sm_100a",
                    "-Xcompiler",
                    "-fPIC,-fno-gnu-unique",
                    f"-I{ABI}",
                    *[f"-I{include}" for include in unit.includes],
                    *[
                        f"-D{name}={value}"
                        for name, value in (unit.definitions or {}).items()
                    ],
                    "-o",
                    str(obj),
                    str(unit.source),
                ]
                if unit.relaxed_constexpr:
                    command.insert(2, "--expt-relaxed-constexpr")
                jobs.append(
                    subprocess.Popen(
                        command,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                    )
                )
                objects.append(obj)
            for job in jobs:
                out, _ = job.communicate()
                assert job.returncode == 0, out.decode()[-4000:]
            exports = directory / "exports.map"
            exports.write_text(
                "{\n  global:\n    hlse_*;\n  local:\n    *;\n};\n"
            )
            subprocess.run(
                [
                    nvcc,
                    "--shared",
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_100a",
                    "-Xcompiler",
                    "-fPIC,-fno-gnu-unique",
                    "-Xlinker",
                    f"--version-script={exports}",
                    *map(str, objects),
                    "-lcudart",
                    *[f"-l{name}" for name in libraries],
                    "-o",
                    str(library),
                ],
                check=True,
            )
        self.library = ctypes.CDLL(str(library))
        self.library.hlse_launch.restype = ctypes.c_int32
        self.library.hlse_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]

        class Call(ctypes.Structure):
            _fields_ = [
                *[(name, ctypes.c_int64) for name in self.fields],
                ("error", ctypes.c_char * metadata["error_bytes"]),
            ]

        self.Call = Call

    def launch(self, stage: str, stream, **values) -> None:
        call = self.Call()
        call.stage = stages()[stage]
        for name, value in values.items():
            assert name in self.fields, name
            if isinstance(value, torch.Tensor):
                value = value.data_ptr()
            setattr(call, name, int(value or 0))
        status = self.library.hlse_launch(
            ctypes.byref(call), ctypes.c_void_p(stream.cuda_stream)
        )
        assert status == 0, call.error.decode()


@pytest.fixture(scope="module")
def module(tmp_path_factory) -> Module:
    _cutlass()
    cache = Path(
        os.environ.get("HLSE_QSA_BUILD", tmp_path_factory.mktemp("qsa"))
    )
    cache.mkdir(parents=True, exist_ok=True)
    return Module(cache)


# --- The symmetric buffer
# -------------------------------------------------------------------


@dataclass
class Symmetric:
    """A multicast buffer of every rank, as `collective::symmetric` lends it."""

    multicast: int
    unicast: list
    local: list
    region: int


def symmetric(bytes_: int) -> Symmetric:
    from cuda.bindings import driver as cu

    for device in range(WORLD):
        torch.cuda.set_device(device)
        torch.zeros(1, device=f"cuda:{device}")
    prop = cu.CUmulticastObjectProp()
    prop.numDevices = WORLD
    prop.size = bytes_
    granularity = _checked(
        cu.cuMulticastGetGranularity(
            prop,
            cu.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED,
        )
    )
    size = -(-bytes_ // granularity) * granularity
    prop.size = size
    handle = _checked(cu.cuMulticastCreate(prop))
    for device in range(WORLD):
        _checked(
            cu.cuMulticastAddDevice(handle, _checked(cu.cuDeviceGet(device)))
        )

    def mapped(memory) -> int:
        address = _checked(cu.cuMemAddressReserve(size, 0, 0, 0))
        _checked(cu.cuMemMap(address, size, 0, memory, 0))
        access = []
        for device in range(WORLD):
            desc = cu.CUmemAccessDesc()
            desc.location.type = (
                cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            )
            desc.location.id = device
            desc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            access.append(desc)
        _checked(cu.cuMemSetAccess(address, size, access, len(access)))
        return int(address)

    unicast, local = [], []
    for device in range(WORLD):
        torch.cuda.set_device(device)
        alloc = cu.CUmemAllocationProp()
        alloc.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        alloc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        alloc.location.id = device
        memory = _checked(cu.cuMemCreate(size, alloc, 0))
        _checked(cu.cuMulticastBindMem(handle, 0, memory, 0, size, 0))
        address = mapped(memory)
        # The reservation's fill: every 32-bit word the Lamport sentinel.
        _checked(cu.cuMemsetD32(address, 0x80000000, size // 4))
        unicast.append(address)
        local.append(
            torch.zeros(64, dtype=torch.uint8, device=f"cuda:{device}")
        )
    torch.cuda.set_device(0)
    multicast = mapped(handle)
    for device in range(WORLD):
        torch.cuda.synchronize(device)
    return Symmetric(multicast, unicast, local, size)


@pytest.fixture(scope="module")
def buffer() -> Symmetric:
    return symmetric(LAMPORT_BYTES)


# --- The layer's definition (the challenge's reference.py, in this repository's
# layout) -------


def bf16(x):
    return x.to(torch.bfloat16)


def randn(gen, *shape, std=1.0, device="cuda:0"):
    return (
        torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
        * std
    )


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def dequantize(packed, scale, global_scale=1.0):
    table = torch.tensor(E2M1 + tuple(-v for v in E2M1), device=packed.device)
    values = torch.stack(
        (table[(packed & 0xF).long()], table[(packed >> 4).long()]), -1
    ).flatten(-2)
    return (
        values.unflatten(-1, (-1, 16)) * scale.float().unsqueeze(-1)
    ).flatten(-2) * global_scale


def quantize(x, global_scale):
    blocks = x.float().unflatten(-1, (-1, 16))
    scale = (
        (blocks.abs().amax(-1) / 6.0 / global_scale)
        .clamp(max=448.0)
        .to(torch.float8_e4m3fn)
    )
    scaled = (
        blocks / (scale.float().clamp(min=1e-20).unsqueeze(-1) * global_scale)
    ).clamp(-6, 6)
    magnitude = torch.zeros_like(scaled, dtype=torch.uint8)
    for bound in BOUNDS:
        magnitude += scaled.abs() > bound
    codes = (magnitude | ((scaled < 0).to(torch.uint8) << 3)).flatten(-2)
    return codes[..., 0::2] | (codes[..., 1::2] << 4), scale


def fake_quantize(x, global_scale):
    return dequantize(*quantize(x, global_scale), global_scale)


def hyper_connection(gen):
    down = torch.zeros(DOWN_ROWS, STREAMS * HIDDEN, device="cuda:0")
    down[: GATE_RANK + STREAMS] = randn(
        gen,
        GATE_RANK + STREAMS,
        STREAMS * HIDDEN,
        std=(STREAMS * HIDDEN) ** -0.5 * 2,
    )
    return {
        "norm": bf16(randn(gen, STREAMS * HIDDEN, std=0.1)),
        "down": bf16(down),
        "up": bf16(
            randn(gen, STREAMS * HIDDEN, GATE_RANK, std=GATE_RANK**-0.5)
        ),
    }


@functools.cache
def weights() -> list[dict]:
    """Every rank's shards of one layer, drawn as the challenge draws them."""
    gen = torch.Generator(device="cuda:0").manual_seed(3839)
    shared = {
        "attention": hyper_connection(gen),
        "moe": hyper_connection(gen),
        "router": bf16(randn(gen, EXPERTS, HIDDEN, std=HIDDEN**-0.5 * 2)),
        "shared_expert_gate": bf16(randn(gen, 1, HIDDEN, std=HIDDEN**-0.5)),
        "index_proj": bf16(
            randn(gen, (INDEX_HEADS + 1) * INDEX_HEAD, HIDDEN, std=HIDDEN**-0.5)
        ),
        "index_q_norm": bf16(randn(gen, INDEX_HEAD, std=0.05)),
        "index_k_norm": bf16(randn(gen, INDEX_HEAD, std=0.05)),
        "q_norm": bf16(randn(gen, HEAD, std=0.05)),
        "k_norm": bf16(randn(gen, HEAD, std=0.05)),
    }
    kv_proj = [
        bf16(randn(gen, 2 * HEAD, HIDDEN, std=HIDDEN**-0.5)) for _ in range(2)
    ]
    ranks = []
    for rank in range(WORLD):
        w13 = randn(gen, EXPERTS, 2 * EXPERT_COLUMNS, HIDDEN, std=HIDDEN**-0.5)
        w2 = randn(
            gen,
            EXPERTS,
            HIDDEN,
            EXPERT_COLUMNS,
            std=(EXPERT_COLUMNS * WORLD) ** -0.5,
        )
        scale13 = float(w13.abs().amax()) / (FP4_MAX * E4M3_MAX)
        scale2 = float(w2.abs().amax()) / (FP4_MAX * E4M3_MAX)
        w13q, w13s = quantize(w13, scale13)
        w2q, w2s = quantize(w2, scale2)
        del w13, w2
        ranks.append(
            {
                **shared,
                "q_proj": bf16(
                    randn(gen, 2 * HEADS * HEAD, HIDDEN, std=HIDDEN**-0.5)
                ),
                "o_proj": bf16(
                    randn(
                        gen,
                        HIDDEN,
                        HEADS * HEAD,
                        std=(4 * HEADS * HEAD) ** -0.5,
                    )
                ),
                "shared_gate_up": bf16(
                    randn(gen, 2 * EXPERT_COLUMNS, HIDDEN, std=HIDDEN**-0.5)
                ),
                "shared_down": bf16(
                    randn(gen, HIDDEN, EXPERT_COLUMNS, std=640**-0.5)
                ),
                "kv_proj": kv_proj[rank // 2],
                "w13": w13q,
                "w13_sf": w13s,
                "w13_gs": torch.full((EXPERTS,), scale13, device="cuda:0"),
                "w2": w2q,
                "w2_sf": w2s,
                "w2_gs": torch.full((EXPERTS,), scale2, device="cuda:0"),
            }
        )
    return ranks


def rope_angles(positions):
    inv = 1.0 / (
        THETA
        ** (
            torch.arange(0, ROTARY, 2, device=positions.device).float() / ROTARY
        )
    )
    return positions.float()[..., None] * inv


def norm_rope(x, weight, positions):
    """Gemma RMSNorm, then NeoX rotation of 64 channels by BF16 cos and sin."""
    y = (
        x.float()
        * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + EPS)
        * (1.0 + weight.float())
    )
    y = bf16(y).float()
    angles = rope_angles(positions)
    cos, sin = bf16(angles.cos()).float(), bf16(angles.sin()).float()
    if y.dim() == 3:
        cos, sin = cos[:, None, :], sin[:, None, :]
    r0, r1 = y[..., :32], y[..., 32:64]
    return torch.cat(
        (r0 * cos - r1 * sin, r1 * cos + r0 * sin, y[..., 64:]), dim=-1
    )


def combine_norm(hidden, block, logits, weight):
    tokens = hidden.shape[0]
    h = hidden.float().view(tokens, STREAMS, HIDDEN)
    gain = 2.0 * torch.sigmoid(logits.float() / STREAMS)
    h = bf16(h + block.float()[:, None, :] * gain[:, :, None]).float()
    normed = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS)
    return h, bf16(
        normed * (1.0 + weight.float().view(STREAMS, HIDDEN))
    ).float()


def mix(normed, hc):
    tokens = normed.shape[0]
    both = normed.flatten(1) @ hc["down"].float().T
    low, injection = (
        both[:, :GATE_RANK],
        both[:, GATE_RANK : GATE_RANK + STREAMS],
    )
    low = bf16(F.silu(low / STREAMS)).float()
    gate = bf16(low @ hc["up"].float().T).float().view(tokens, STREAMS, HIDDEN)
    return bf16((torch.sigmoid(gate) * normed).mean(1)).float(), bf16(injection)


# --- A step -------------------------------------------------------------------
# --------------


@dataclass
class Step:
    """A step's requests and caches as every rank holds them."""

    batch: int
    span: int
    kv: str
    start: torch.Tensor  # [batch] the requests' first positions of the step
    hidden: torch.Tensor
    block_output: torch.Tensor
    logits: torch.Tensor
    tables: torch.Tensor  # [batch, width] I32 block ids
    keys: list  # each KV head's cache: [blocks, PAGE, HEAD]
    values: list
    key_scales: list  # [blocks] F32 for E4M3, else None
    value_scales: list
    index_keys: torch.Tensor  # [blocks, PAGE / 4, INDEX_HEAD] BF16
    ring_keys: torch.Tensor  # [batch, RING, INDEX_HEAD] BF16
    ring_positions: torch.Tensor  # [batch, RING, 4] I32

    @property
    def tokens(self) -> int:
        return self.batch * self.span

    def positions(self) -> torch.Tensor:
        return (
            self.start[:, None]
            + torch.arange(self.span, device=self.start.device)
        ).flatten()


def make_step(batch: int, context: int, span: int, kv: str, seed: int) -> Step:
    """Requests of `span` tokens from `context` plus each one's own phase."""
    device = "cuda:0"
    gen = torch.Generator(device=device).manual_seed(seed)
    tokens = batch * span
    start = context + torch.randint(
        0, COMPRESS, (batch,), generator=gen, device=device
    )
    width = int(start.max() + span + PAGE - 1) // PAGE + 1
    blocks = 1 + batch * width
    order = (
        torch.randperm(
            blocks - 1, generator=torch.Generator().manual_seed(seed)
        )
        + 1
    )
    tables = order.view(batch, width).to(device=device, dtype=torch.int32)
    logits = torch.zeros(tokens, DOWN_ROWS, device=device)
    logits[:, GATE_RANK : GATE_RANK + STREAMS] = randn(gen, tokens, STREAMS)

    keys, values, key_scales, value_scales = [], [], [], []
    for _ in range(2):
        if kv == "bf16":
            keys.append(bf16(randn(gen, blocks, PAGE, HEAD)))
            values.append(bf16(randn(gen, blocks, PAGE, HEAD)))
            key_scales.append(None)
            value_scales.append(None)
        else:
            for planes, scales in ((keys, key_scales), (values, value_scales)):
                scale = (
                    0.5 + torch.rand(blocks, generator=gen, device=device) / 100
                )
                planes.append(
                    randn(gen, blocks, PAGE, HEAD)
                    .clamp(-E4M3_MAX, E4M3_MAX)
                    .to(torch.float8_e4m3fn)
                )
                scales.append(scale)
    ring_positions = torch.zeros(
        batch, RING, 4, dtype=torch.int32, device=device
    )
    before = start[:, None] - 1 - torch.arange(RING, device=device)[None, :]
    for axis in range(3):
        ring_positions[:, :, axis].scatter_(
            1, (before % RING).long(), before.int()
        )
    return Step(
        batch=batch,
        span=span,
        kv=kv,
        start=start,
        hidden=bf16(randn(gen, tokens, STREAMS * HIDDEN)),
        block_output=bf16(randn(gen, tokens, HIDDEN, std=0.5)),
        logits=bf16(logits)[:, GATE_RANK : GATE_RANK + STREAMS],
        tables=tables,
        keys=keys,
        values=values,
        key_scales=key_scales,
        value_scales=value_scales,
        index_keys=bf16(randn(gen, blocks, PAGE // COMPRESS, INDEX_HEAD)),
        ring_keys=bf16(randn(gen, batch, RING, INDEX_HEAD)),
        ring_positions=ring_positions,
    )


def decoded(planes, scales):
    return (
        planes.float()
        if scales is None
        else planes.float() * scales[:, None, None]
    )


def write_rows(planes, scales, slots, rows):
    """The runtime's cache write of `rows` at `slots`.

    A BF16 cache takes the rows rounded; an E4M3 block takes a scale that
    only grows (`max |rows| / 448`), its earlier rows re-encoded by it.
    """
    block, offset = slots // PAGE, slots % PAGE
    if scales is None:
        planes[block, offset] = bf16(rows)
        return
    # Without host synchronization, so a step's graph can hold it: every
    # touched block's new scale, then its rows re-encoded by old / new (a
    # ratio of one leaves an E4M3 row as it is), then the step's rows.
    proposed = torch.zeros_like(scales).scatter_reduce(
        0, block, rows.float().abs().amax(-1) / E4M3_MAX, "amax"
    )
    new = torch.maximum(scales, proposed)
    ratio = (scales / new)[block]
    planes[block] = (
        (planes[block].float() * ratio[:, None, None])
        .clamp(-E4M3_MAX, E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    scales.copy_(new)
    planes[block, offset] = (
        (rows.float() / new[block][:, None])
        .clamp(-E4M3_MAX, E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )


@functools.cache
def _scaled_write_cubin() -> bytes:
    """Compiles the built-in quantizing cache write once for this GPU arch."""
    source = (
        ROOT
        / "packages"
        / "kernels"
        / "builtin-kernels"
        / "kernels"
        / "attention"
        / "kv_write_scaled_cuda.cu"
    )
    major, minor = torch.cuda.get_device_capability()
    nvcc = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc"
    arch = f"sm_{major}{minor}" + ("a" if major >= 9 else "")
    with tempfile.TemporaryDirectory(prefix="hlse-kv-write-") as directory:
        cubin = Path(directory) / "kv_write_scaled.cubin"
        subprocess.run(
            [
                nvcc,
                "-std=c++17",
                f"-arch={arch}",
                "-cubin",
                "-o",
                cubin,
                source,
            ],
            check=True,
        )
        return cubin.read_bytes()


@functools.cache
def scaled_write(device: int):
    """The quantizing CUDA cache write loaded into ``device``'s CUDA context."""
    from cuda.bindings import driver

    torch.cuda.set_device(device)
    torch.zeros(1, device=f"cuda:{device}")
    cubin = _scaled_write_cubin()
    module = _checked(driver.cuModuleLoadData(cubin))
    func = _checked(
        driver.cuModuleGetFunction(module, b"hlse_kv_write_scaled_bf16")
    )
    return driver, module, func


def runtime_write(
    keys,
    values,
    key_scales,
    value_scales,
    key_written,
    value_written,
    slots,
    key_rows,
    value_rows,
):
    """Quantize and write both E4M3 planes as the runtime's `kv_write` does."""
    key_rows = key_rows.contiguous()
    value_rows = value_rows.contiguous()
    tokens = key_rows.shape[0]
    driver, _module, func = scaled_write(torch.cuda.current_device())
    params = (
        (key_rows.data_ptr(), ctypes.c_void_p),
        (value_rows.data_ptr(), ctypes.c_void_p),
        (0, ctypes.c_void_p),
        (0, ctypes.c_void_p),
        (slots.data_ptr(), ctypes.c_void_p),
        (key_scales.data_ptr(), ctypes.c_void_p),
        (value_scales.data_ptr(), ctypes.c_void_p),
        (keys.data_ptr(), ctypes.c_void_p),
        (values.data_ptr(), ctypes.c_void_p),
        (key_written.data_ptr(), ctypes.c_void_p),
        (value_written.data_ptr(), ctypes.c_void_p),
        (tokens, ctypes.c_int64),
        (key_rows.stride(0), ctypes.c_int64),
        (value_rows.stride(0), ctypes.c_int64),
        (PAGE, ctypes.c_int32),
        (keys.shape[0], ctypes.c_int64),
        (values.shape[0], ctypes.c_int64),
        (keys.stride(0), ctypes.c_int64),
        (values.stride(0), ctypes.c_int64),
        (HEAD, ctypes.c_int32),
        (1, ctypes.c_int32),
        (0, ctypes.c_int32),
    )
    stream = torch.cuda.current_stream().cuda_stream
    _checked(
        driver.cuLaunchKernel(
            func,
            tokens,
            2,
            1,
            256,
            1,
            1,
            0,
            stream,
            (
                tuple(value for value, _ in params),
                tuple(kind for _, kind in params),
            ),
            0,
        )
    )


def slots_of(step: Step) -> torch.Tensor:
    positions = step.positions()
    request = torch.arange(step.tokens, device=positions.device) // step.span
    blocks = step.tables[request, positions // PAGE].long()
    return blocks * PAGE + positions % PAGE


def reference(step: Step) -> dict:
    """The layer's step in float32 on GPU 0, and the caches it leaves."""
    w = weights()
    positions = step.positions()
    tokens = step.tokens
    h1, normed = combine_norm(
        step.hidden, step.block_output, step.logits, w[0]["attention"]["norm"]
    )
    x, injection1 = mix(normed, w[0]["attention"])

    # The indexer: compressed keys of the groups the step completes, the ring,
    # the selection.
    index = bf16(x @ w[0]["index_proj"].float().T)
    q_index = bf16(
        norm_rope(
            index[:, : INDEX_HEADS * INDEX_HEAD].view(
                -1, INDEX_HEADS, INDEX_HEAD
            ),
            w[0]["index_q_norm"],
            positions,
        )
    ).float()
    raw = index[:, INDEX_HEADS * INDEX_HEAD :]
    index_keys = step.index_keys.clone()
    ring_keys, ring_positions = (
        step.ring_keys.clone(),
        step.ring_positions.clone(),
    )
    written_groups = []
    for b in range(step.batch):
        first = int(step.start[b])
        for t in range(step.span):
            position = first + t
            if (position + 1) % COMPRESS:
                continue
            members = []
            for member in range(position - COMPRESS + 1, position + 1):
                members.append(
                    raw[b * step.span + member - first].float()
                    if member >= first
                    else ring_keys[b, member % RING].float()
                )
            pooled = bf16(torch.stack(members).mean(0))
            key = norm_rope(
                pooled[None],
                w[0]["index_k_norm"],
                torch.tensor([position - COMPRESS + 1], device=raw.device),
            )[0]
            group = position // COMPRESS
            block = int(step.tables[b, group // (PAGE // COMPRESS)])
            index_keys[block, group % (PAGE // COMPRESS)] = bf16(key)
            written_groups.append((block, group % (PAGE // COMPRESS)))
        for t in range(step.span):
            position = first + t
            ring_keys[b, position % RING] = raw[b * step.span + t]
            ring_positions[b, position % RING, :3] = position
    selected, token_scores = [], []
    for i in range(tokens):
        b, position = i // step.span, int(positions[i])
        visible = (position + 1) // COMPRESS
        group_blocks = step.tables[b].long()
        keys = index_keys[group_blocks].flatten(0, 1)[:visible].float()
        scores = torch.relu(q_index[i] @ keys.T).sum(0)
        token_scores.append(scores)
        chosen = scores.topk(min(BLOCK_TOPK, visible)).indices
        groups = (
            chosen[:, None] * COMPRESS + torch.arange(COMPRESS, device=x.device)
        ).flatten()
        tail = visible * COMPRESS
        selected.append(
            torch.cat(
                (groups, torch.arange(tail, position + 1, device=x.device))
            )
        )

    # Attention on every rank, each over its own key/value head's cache.
    slots = slots_of(step)
    caches = {
        "keys": [k.clone() for k in step.keys],
        "values": [v.clone() for v in step.values],
        "key_scales": [s if s is None else s.clone() for s in step.key_scales],
        "value_scales": [
            s if s is None else s.clone() for s in step.value_scales
        ],
    }
    new_rows = [None, None]
    attended = torch.zeros(tokens, HIDDEN, device=x.device)
    for rank in range(WORLD):
        local = w[rank]
        head = rank // 2
        q_all = x @ local["q_proj"].float().T
        kv = x @ local["kv_proj"].float().T
        heads = bf16(q_all).float().view(tokens, HEADS, 2, HEAD)
        q = bf16(norm_rope(heads[:, :, 0], local["q_norm"], positions)).float()
        gate = heads[:, :, 1]
        k = bf16(
            norm_rope(bf16(kv[:, :HEAD]).float(), local["k_norm"], positions)
        )
        v = bf16(kv[:, HEAD:])
        if rank % 2 == 0:
            write_rows(
                caches["keys"][head], caches["key_scales"][head], slots, k
            )
            write_rows(
                caches["values"][head], caches["value_scales"][head], slots, v
            )
            new_rows[head] = (k.float(), v.float())
        keys = decoded(caches["keys"][head], caches["key_scales"][head])
        values = decoded(caches["values"][head], caches["value_scales"][head])
        out = torch.empty(tokens, HEADS, HEAD, device=x.device)
        for i in range(tokens):
            chosen = selected[i]
            blocks = step.tables[i // step.span].long()[chosen // PAGE]
            rows_k, rows_v = (
                keys[blocks, chosen % PAGE],
                values[blocks, chosen % PAGE],
            )
            out[i] = (
                torch.softmax((q[i] @ rows_k.T) * HEAD**-0.5, dim=-1) @ rows_v
            )
        out = bf16(out).float() * torch.sigmoid(gate)
        attended += bf16(
            bf16(out.flatten(1)).float() @ local["o_proj"].float().T
        ).float()

    h2, normed = combine_norm(
        bf16(h1.flatten(1)), bf16(attended), injection1, w[0]["moe"]["norm"]
    )
    x2, injection2 = mix(normed, w[0]["moe"])
    logits = x2 @ w[0]["router"].float().T
    top, ids = logits.topk(TOP, dim=-1)
    route = torch.softmax(top, dim=-1)
    block_out = torch.zeros_like(x2)
    quantized = fake_quantize(x2, INPUT_SCALE)
    for local in w:
        routed = torch.zeros_like(x2)
        for e in ids.unique().tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            w13 = dequantize(
                local["w13"][e], local["w13_sf"][e], local["w13_gs"][e]
            )
            w2 = dequantize(
                local["w2"][e], local["w2_sf"][e], local["w2_gs"][e]
            )
            hh = quantized[rows] @ w13.T
            hh = fake_quantize(
                F.silu(hh[:, :EXPERT_COLUMNS]) * hh[:, EXPERT_COLUMNS:],
                INTERMEDIATE_SCALE,
            )
            routed.index_add_(0, rows, (hh @ w2.T) * route[rows, slot, None])
        hh = x2 @ local["shared_gate_up"].float().T
        hh = F.silu(hh[:, :EXPERT_COLUMNS]) * hh[:, EXPERT_COLUMNS:]
        shared = (
            bf16(hh).float() @ local["shared_down"].float().T
        ) * torch.sigmoid(x2 @ local["shared_expert_gate"].float().T)
        block_out += bf16(routed + shared).float()
    return {
        "hidden": bf16(h2.flatten(1)),
        "block_output": bf16(block_out),
        "injection": injection2,
        "new_rows": new_rows,
        "index_keys": index_keys,
        "written_groups": written_groups,
        "ring_keys": ring_keys,
        "ring_positions": ring_positions,
        "scores": token_scores,
    }


# --- The routed experts as the serving model holds them
# --------------------------------------------------------
#
# The model registers each rank's routed experts once, in the layouts the
# routed expert kernel reads (`Projection::up_gate` and `Projection::down`,
# `src/layer.rs`; both layers of the model hold their experts alike), and
# every step hands the module the four stacks (`RoutedExperts`,
# `kernels/qsa/experts.h`). The functions below state those layouts as
# `backends/weights/src/layout.rs` arranges a row-major matrix into them: a
# row order, zero padding of the rows and columns to whole multiples, then a
# tiling of the padded matrix. Positions count stored elements: E2M1 pairs
# (one byte each) or E4M3 block scales.


def interleaved_rows(rows: int, block: int, device) -> torch.Tensor:
    """The held row of each row of a stacked pair (`Rows::Interleaved`).

    The stack's first half (an expert's up rows) takes the odd blocks of
    `block` rows and its second half (the gate rows) the even ones, so the
    held rows run gate, up, gate, up, ... in blocks of `block`.
    """
    row = torch.arange(rows, device=device)
    half = rows // 2
    within = row % half
    return (
        2 * (within // block) + (row < half).long()
    ) * block + within % block


def blocked_tiles(
    row: torch.Tensor,
    column: torch.Tensor,
    rows: int,
    columns: int,
    column_major: bool,
    height: int = 128,
    width: int = 32,
    run: int = 16,
) -> torch.Tensor:
    """Where `Tiles::Blocked` holds element (`row`, `column`) of a padded
    matrix.

    `rows` x `columns` are the padded extents. The matrix is cut into tiles
    of `height` rows and `width` columns (edge tiles as large as what is
    left), placed along the rows or, `column_major`, down the columns; a
    tile holds its runs of `run` columns one after the other, each run's rows
    in order.
    """  # noqa: D205
    top = row // height * height
    left = column // width * width
    band = (rows - top).clamp(max=height)
    if column_major:
        base = left * rows + top * (columns - left).clamp(max=width)
    else:
        base = top * columns + left * band
    within = (column - left) // run * band + row - top
    return base + within * run + column % run


def swizzled_tiles(
    row: torch.Tensor, column: torch.Tensor, columns: int
) -> torch.Tensor:
    """Where `Tiles::Swizzled` holds block scale (`row`, `column`).

    The 128 x 4 atoms of the block-scaled MMA, row tile by row tile, each
    atom's rows 32 apart interleaved in groups of four bytes.
    """
    atom = (row // 128) * -(-columns // 4) + column // 4
    return atom * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + column % 4


def swizzled_k_tiles(
    row: torch.Tensor, column: torch.Tensor, rows: int
) -> torch.Tensor:
    """Where `Tiles::SwizzledK` holds block scale (`row`, `column`): the same
    atoms as `swizzled_tiles`, every row tile's atom of one four-column group
    before the next group's.
    """  # noqa: D205
    atom = (column // 4) * -(-rows // 128) + row // 128
    return atom * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + column % 4


def arranged(stack, held_rows, position, held_shape) -> torch.Tensor:
    """Each matrix of `stack` `[experts, rows, columns]` in its held layout.

    Element (r, c) of a matrix lies at `position(held_rows[r], c)` of a
    matrix of `held_shape` whose other elements (the layout's padding) are
    zero.
    """
    experts, rows, columns = stack.shape
    device = stack.device
    at = position(
        held_rows[:, None], torch.arange(columns, device=device)[None, :]
    ).flatten()
    held = torch.zeros(
        experts,
        held_shape[0] * held_shape[1],
        dtype=torch.uint8,
        device=device,
    )
    held[:, at] = stack.view(torch.uint8).flatten(1)
    return held.view(experts, *held_shape)


def held_experts(w: dict) -> tuple[torch.Tensor, ...]:
    """A rank's routed experts in the layouts the module reads them in.

    The one place this test states the experts' layout (`Projection`,
    `src/layer.rs`), from the rank's generated shards: `w13` `[E][2 ED][H /
    2]` E2M1 pairs (each expert's ED gate rows, then its ED up rows) with
    `w13_sf` `[E][2 ED][H / 16]` E4M3 block scales, and `w2` `[E][H][ED / 2]`
    with `w2_sf` `[E][H][ED / 16]`. The model stacks an expert's up rows
    before its gate rows (`experts.rs`'s `UP_GATE`), then:

    - `up_gate` `[E][2 ED padded to 64][H / 2]`: rows interleaved in blocks
      of 16, padded with zero rows, in 128-row x 32-byte tiles of 16-byte
      runs along the rows (`Tiles::Blocked`);
    - `up_gate_scales` `[E][2 ED padded to 128][H / 16]`: the same row order
      in 128 x 4 atoms (`Tiles::Swizzled`);
    - `down` `[E][H][ED / 2 padded to 16]`: stored rows, zero columns, in the
      same tiles placed down the columns (`Tiles::Blocked`, column-major);
    - `down_scales` `[E][H][ED / 16 padded to 4]`: `Tiles::SwizzledK`.

    Returns the four stacks, the scales as E4M3.
    """
    device = w["w13"].device
    ed = EXPERT_COLUMNS
    gate, up = slice(0, ed), slice(ed, 2 * ed)
    up_gate = torch.cat((w["w13"][:, up], w["w13"][:, gate]), dim=1)
    up_gate_scales = torch.cat(
        (w["w13_sf"][:, up], w["w13_sf"][:, gate]), dim=1
    )

    stacked_rows = interleaved_rows(2 * ed, 16, device)
    value_rows = -(-2 * ed // 64) * 64
    values = arranged(
        up_gate,
        stacked_rows,
        lambda row, column: blocked_tiles(
            row, column, value_rows, HIDDEN // 2, False
        ),
        (value_rows, HIDDEN // 2),
    )
    scale_rows = -(-2 * ed // 128) * 128
    value_scales = arranged(
        up_gate_scales,
        stacked_rows,
        lambda row, column: swizzled_tiles(row, column, HIDDEN // 16),
        (scale_rows, HIDDEN // 16),
    )

    stored_rows = torch.arange(HIDDEN, device=device)
    down_bytes = -(-(ed // 2) // 16) * 16
    down_scales = -(-(ed // 16) // 4) * 4
    down = arranged(
        w["w2"],
        stored_rows,
        lambda row, column: blocked_tiles(
            row, column, HIDDEN, down_bytes, True
        ),
        (HIDDEN, down_bytes),
    )
    down_scale_tiles = arranged(
        w["w2_sf"],
        stored_rows,
        lambda row, column: swizzled_k_tiles(row, column, HIDDEN),
        (HIDDEN, down_scales),
    )
    return (
        values,
        value_scales.view(torch.float8_e4m3fn),
        down,
        down_scale_tiles.view(torch.float8_e4m3fn),
    )


# --- The module's step on four ranks
# --------------------------------------------------------


class Rank:
    """One rank's weights as the module reads them, and its stream."""

    def __init__(self, module: Module, rank: int):
        self.rank, self.device = rank, f"cuda:{rank}"
        torch.cuda.set_device(rank)
        self.stream = torch.cuda.Stream(device=self.device)
        w = {
            k: (
                v.to(self.device)
                if isinstance(v, torch.Tensor)
                else {a: b.to(self.device) for a, b in v.items()}
                if isinstance(v, dict)
                else v
            )
            for k, v in weights()[rank].items()
        }
        self.w = w
        with torch.cuda.stream(self.stream):
            self.projection = torch.cat(
                (w["q_proj"], w["kv_proj"], w["index_proj"])
            ).contiguous()
            self.gate = torch.cat(
                (
                    w["router"],
                    w["shared_gate_up"],
                    w["shared_expert_gate"],
                    torch.zeros(
                        7, HIDDEN, dtype=torch.bfloat16, device=self.device
                    ),
                )
            ).contiguous()
            self.tiles = {}
            for name, weight in (
                ("projection", self.projection),
                ("o_proj", w["o_proj"]),
                ("gate", self.gate),
            ):
                columns, inner = weight.shape
                out = torch.empty(
                    -(-columns // 16) * 8 * -(-inner // 128) * 512,
                    dtype=torch.uint8,
                    device=self.device,
                )
                module.launch(
                    "pack_dense",
                    self.stream,
                    pack_source=weight,
                    pack_tiles=out,
                    pack_rows=columns,
                    pack_columns=inner,
                )
                self.tiles[name] = out
            for name in ("attention", "moe"):
                out = torch.empty(
                    STREAMS * HIDDEN * GATE_RANK * 2,
                    dtype=torch.uint8,
                    device=self.device,
                )
                module.launch(
                    "pack_stream_gates",
                    self.stream,
                    pack_source=w[name]["up"],
                    pack_tiles=out,
                )
                self.tiles[name] = out
            # The routed experts as the model registers them, which every
            # step's expert products read in place.
            self.experts = held_experts(w)
            # Each expert's gate and up output scales, then the input's and
            # the intermediate's global scales (`kernels/qsa/pack.cuh`).
            self.first_scales = torch.empty(
                2 * EXPERTS + 2, dtype=torch.float32, device=self.device
            )
            self.second_scales = torch.empty(
                EXPERTS, dtype=torch.float32, device=self.device
            )
            scales = torch.tensor(
                [INPUT_SCALE, INTERMEDIATE_SCALE], device=self.device
            )
            module.launch(
                "pack_scales",
                self.stream,
                # The [up, gate] tensor scales, one value serving both.
                pack_source=torch.stack(
                    (w["w13_gs"], w["w13_gs"])
                ).contiguous(),
                pack_scales=w["w2_gs"],
                pack_input_scale=scales[0:1],
                pack_intermediate_scale=scales[1:2],
                pack_output=self.first_scales,
                pack_output_scales=self.second_scales,
            )
            self.inv_freq = 1.0 / (
                THETA
                ** (
                    torch.arange(0, ROTARY, 2, device=self.device).float()
                    / ROTARY
                )
            )
        self.stream.synchronize()
        for name in ("w13", "w13_sf", "w2", "w2_sf"):
            del self.w[name]


@pytest.fixture(scope="module")
def ranks(module) -> list[Rank]:
    return [Rank(module, rank) for rank in range(WORLD)]


@dataclass
class Bound:
    """A rank's copy of a step's inputs and caches, and its columns."""

    arena: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    index_keys: torch.Tensor
    key_scales: torch.Tensor | None
    value_scales: torch.Tensor | None
    written: torch.Tensor
    key_written: torch.Tensor
    value_written: torch.Tensor
    tables: torch.Tensor
    ring: torch.Tensor
    ring_key_pages: torch.Tensor
    ring_position_pages: torch.Tensor
    columns: dict
    stride: int
    index_stride: int
    inputs: list


def bind(step: Step, rank: int) -> Bound:
    """The caches as fields of one arena.

    A block holds the head's keys, its values and the index keys of its
    positions, each part at a multiple of 256 bytes, so every field's blocks
    lie at the block's stride rather than its own
    extent's.
    """
    device = f"cuda:{rank}"
    head = rank // 2
    element = 2 if step.kv == "bf16" else 1
    kv_bytes = PAGE * HEAD * element
    index_bytes = PAGE // COMPRESS * INDEX_HEAD * 2
    block_bytes = 2 * kv_bytes + index_bytes + 256
    blocks = step.keys[0].shape[0]
    arena = torch.randint(
        0, 0x38, (blocks, block_bytes), dtype=torch.uint8, device=device
    )
    dtype = torch.bfloat16 if step.kv == "bf16" else torch.float8_e4m3fn

    def field(offset, count, dtype_, shape):
        flat = arena.view(dtype_) if dtype_.itemsize > 1 else arena.view(dtype_)
        size = dtype_.itemsize
        view = flat[:, offset // size : (offset + count) // size]
        return view.unflatten(1, shape)

    keys = field(0, kv_bytes, dtype, (PAGE, HEAD))
    values = field(kv_bytes, kv_bytes, dtype, (PAGE, HEAD))
    index_keys = field(
        2 * kv_bytes,
        index_bytes,
        torch.bfloat16,
        (PAGE // COMPRESS, INDEX_HEAD),
    )
    keys.copy_(step.keys[head].to(device))
    values.copy_(step.values[head].to(device))
    index_keys.copy_(step.index_keys.to(device))
    key_scales = (
        None
        if step.key_scales[head] is None
        else step.key_scales[head].to(device).clone()
    )
    value_scales = (
        None
        if step.value_scales[head] is None
        else step.value_scales[head].to(device).clone()
    )

    # The ring: each request's key page and coordinate page in one arena of
    # 256-byte pages.
    ring = torch.zeros(step.batch * 2 * 1024, dtype=torch.uint8, device=device)
    key_pages = (
        torch.arange(step.batch, device=device, dtype=torch.int64) * 2048
    )
    position_pages = key_pages + 1024
    ring_keys = ring.view(torch.bfloat16)
    ring_words = ring.view(torch.int32)
    for b in range(step.batch):
        ring_keys[
            int(key_pages[b]) // 2 : int(key_pages[b]) // 2 + RING * INDEX_HEAD
        ] = step.ring_keys[b].flatten().to(device)
        ring_words[
            int(position_pages[b]) // 4 : int(position_pages[b]) // 4 + RING * 4
        ] = step.ring_positions[b].flatten().to(device)

    tokens, span = step.tokens, step.span
    token = torch.arange(tokens, device=device)
    request = token // span
    columns = {
        "entry": request.to(torch.int32).view(torch.int32),
        "position": step.positions().to(device=device, dtype=torch.int32),
        "state_entry": request.to(torch.int32),
        "live": torch.ones(tokens, dtype=torch.uint8, device=device),
        "leading": (token % span).to(torch.int32),
        "trailing": (span - 1 - token % span).to(torch.int32),
        "slots": slots_of(step).to(device=device, dtype=torch.int64),
    }
    written = torch.zeros(blocks, dtype=torch.uint8, device=device)
    return Bound(
        arena=arena,
        keys=keys,
        values=values,
        index_keys=index_keys,
        key_scales=key_scales,
        value_scales=value_scales,
        written=written,
        # An E4M3 block's flag tells the write its scale holds rows (every
        # block of the step's cache does); a BF16 cache's flags start down,
        # for the check that the stage raises them.
        key_written=torch.full_like(written, int(step.kv != "bf16")),
        value_written=torch.full_like(written, int(step.kv != "bf16")),
        tables=step.tables.to(device),
        ring=ring,
        ring_key_pages=key_pages,
        ring_position_pages=position_pages,
        columns=columns,
        stride=block_bytes // element,
        index_stride=block_bytes // 2,
        inputs=[
            x.to(device) for x in (step.hidden, step.block_output, step.logits)
        ],
    )


def gemm_f32(x, weight):
    """`x · weightᵀ` of BF16 operands into FP32 (FP32 accumulation).

    The runtime's GEMM computes a product of an FP32 output the same way.
    """
    return torch.mm(x, weight.t(), out_dtype=torch.float32)


#: The co-resident blocks a multiprocessor holds of the sparse attention
#: kernel (`__launch_bounds__(128, 4)`, `attention.cuh`).
ATTENTION_BLOCKS_PER_SM = 4
#: The radix selector's bins, the score vectors a part may hold, and the parts
#: a row's selection runs in (`radix_parts` of `src/kernels/qsa/mod.rs`).
RADIX_BINS, RADIX_MAX_VECTORS = 4096, 4
RADIX_MIN_PARTS, RADIX_MAX_PARTS = 2, 16


#: The 64-row output tiles of a hyper-connection's down projection
#: (`GATE_RANK + STREAMS` rows).
HYPER_DOWN_TILES = -(-(GATE_RANK + STREAMS) // 64)


def hyper_splits(rows: int, multiprocessors: int) -> int:
    """The K splits of a hyper-connection's down product, as the package plans.

    Ten for at most 16 rows, 16 for at most 32, and above that 20 while the
    20-split grid fits two blocks a multiprocessor, else 16
    (`hc_k_splits` of `src/kernels/qsa/mod.rs`).
    """
    if rows <= 16:
        return 10
    if rows <= 32:
        return 16
    if HYPER_DOWN_TILES * 20 * -(-rows // 64) <= 2 * multiprocessors:
        return 20
    return 16


def splits_of(rows: int, multiprocessors: int) -> int:
    """The attention's splits of a token's selection, as the package plans.

    One 64-position tile a split for four rows; eight splits while every
    row's eight fit one co-resident wave of the attention kernel, else four.
    """
    if rows <= 4:
        return -(-SELECTION // 64)
    if rows * 8 <= ATTENTION_BLOCKS_PER_SM * multiprocessors:
        return 8
    return 4


def _power_of_two_at_least(value: int) -> int:
    return 1 << max(value - 1, 0).bit_length()


def radix_parts(columns: int, chunk: int, multiprocessors: int) -> int:
    """The radix selector's parts of a row of `columns`, as the package plans.

    At least the parts that hold a row in four vectors of bins, at most the
    parts of one vector each, within the power of two of the
    multiprocessors each of the `chunk` rows a launch selects may use.
    """

    def clamp(value: int, low: int, high: int) -> int:
        return min(max(value, low), high)

    least = clamp(
        _power_of_two_at_least(-(-columns // (RADIX_MAX_VECTORS * RADIX_BINS))),
        RADIX_MIN_PARTS,
        RADIX_MAX_PARTS,
    )
    single = clamp(
        _power_of_two_at_least(-(-columns // RADIX_BINS)),
        least,
        RADIX_MAX_PARTS,
    )
    budget = clamp(
        multiprocessors // max(chunk, 1), RADIX_MIN_PARTS, RADIX_MAX_PARTS
    )
    wave = 1 << (budget.bit_length() - 1)
    return max(min(wave, single), least)


def run(
    module: Module,
    ranks: list[Rank],
    buffer: Symmetric,
    step: Step,
    bound: list[Bound],
) -> list[dict]:
    """The package's sequence of the module's stages, on every rank.

    Each stage is launched on every rank before the next, so a rank waiting in
    a collective never holds back the host.
    """
    tokens = step.tokens
    rows = max(tokens, 4)
    states: list[dict] = [{} for _ in ranks]

    def each(function):
        for r, rank in enumerate(ranks):
            torch.cuda.set_device(r)
            with torch.cuda.stream(rank.stream):
                function(r, rank, states[r])

    def common(rank):
        return {
            "rows": rows,
            "tokens": tokens,
            "multiprocessors": torch.cuda.get_device_properties(
                rank.rank
            ).multi_processor_count,
        }

    def padded(x):
        if x.shape[0] == rows:
            return x
        return torch.cat(
            (x.contiguous(), x.new_zeros(rows - x.shape[0], x.shape[1]))
        )

    def hyper(r, rank, s, name, hidden, block, logits):
        dev = rank.device
        out = {
            key: torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
            for key, width in (
                ("next", STREAMS * HIDDEN),
                ("normed", STREAMS * HIDDEN),
                ("low", GATE_RANK),
                ("injection", STREAMS),
                ("mixed", HIDDEN),
            )
        }
        hc = rank.w[name]
        module.launch(
            "hyper_norm",
            rank.stream,
            **common(rank),
            hc_hidden=hidden,
            hc_block=block,
            hc_logits=logits,
            hc_logits_stride=logits.stride(0),
            hc_norm=hc["norm"],
            hc_down=hc["down"],
            hc_up_tiles=rank.tiles[name],
            hc_next=out["next"],
            hc_normed=out["normed"],
            hc_low=out["low"],
            hc_injection=out["injection"],
            hc_mixed=out["mixed"],
        )
        if rows != 4:
            # The module's split-K down projection writes each split's FP32
            # partial products ([rows, splits * DOWN_ROWS]) and reduces them.
            splits = hyper_splits(
                rows,
                torch.cuda.get_device_properties(
                    rank.rank
                ).multi_processor_count,
            )
            partial = torch.empty(
                rows, splits * DOWN_ROWS, dtype=torch.float32, device=dev
            )
            module.launch(
                "hyper_low",
                rank.stream,
                **common(rank),
                hc_normed=out["normed"],
                hc_down=hc["down"],
                hc_product=partial,
                hc_low=out["low"],
                hc_injection=out["injection"],
                hc_k_splits=splits,
            )
            module.launch(
                "hyper_mix",
                rank.stream,
                **common(rank),
                hc_low=out["low"],
                hc_up_tiles=rank.tiles[name],
                hc_normed=out["normed"],
                hc_mixed=out["mixed"],
            )
            s.setdefault("keep", []).append(partial)
        s[name] = out

    def attention_hyper(r, rank, s):
        inputs = [padded(x) for x in bound[r].inputs]
        s.setdefault("keep", []).extend(inputs)
        hyper(r, rank, s, "attention", *inputs)

    def attention(r, rank, s):
        dev, b = rank.device, bound[r]
        x = s["attention"]["mixed"]
        if rows == 4:
            projected = torch.empty(
                rows, PROJECTION_ROWS, dtype=torch.bfloat16, device=dev
            )
            module.launch(
                "project",
                rank.stream,
                **common(rank),
                block_input=x,
                qkv_tiles=rank.tiles["projection"],
                projected=projected,
            )
        else:
            projected = F.linear(x, rank.projection).contiguous()
        query = torch.empty(rows, HEADS, HEAD, dtype=torch.bfloat16, device=dev)
        index_query = torch.empty(
            rows, INDEX_HEADS, INDEX_HEAD, dtype=torch.bfloat16, device=dev
        )
        key = torch.empty(rows, HEAD, dtype=torch.bfloat16, device=dev)
        value = torch.empty(rows, HEAD, dtype=torch.bfloat16, device=dev)
        c = b.columns
        ring_keys = b.ring.view(torch.bfloat16)
        ring_words = b.ring.view(torch.int32)
        module.launch(
            "prepare",
            rank.stream,
            **common(rank),
            projected=projected,
            q_norm=rank.w["q_norm"],
            k_norm=rank.w["k_norm"],
            index_q_norm=rank.w["index_q_norm"],
            index_k_norm=rank.w["index_k_norm"],
            inv_freq=rank.inv_freq,
            position=c["position"],
            entry=c["entry"],
            state_entry=c["state_entry"],
            live=c["live"],
            leading=c["leading"],
            trailing=c["trailing"],
            query=query,
            index_query=index_query,
            key=key,
            value=value,
            index_keys=b.index_keys,
            index_stride=b.index_stride,
            groups_per_block=PAGE // COMPRESS,
            index_tables=b.tables,
            index_width=b.tables.shape[1],
            index_written=b.written,
            slots=c["slots"],
            ring_keys=ring_keys,
            ring_positions=ring_words,
            ring_key_pages=b.ring_key_pages,
            ring_position_pages=b.ring_position_pages,
            capacity=RING,
            lanes=4,
            axes=3,
            kv_dtype=4 if step.kv == "bf16" else 6,
            kv_keys=b.keys,
            kv_values=b.values,
            kv_stride=b.stride,
            page=PAGE,
            key_written=b.key_written,
            value_written=b.value_written,
        )
        # An E4M3 cache takes the rows from the runtime's write, on the rank's
        # stream after the prepare stage; a BF16 cache from the stage itself.
        if step.kv != "bf16":
            runtime_write(
                b.keys,
                b.values,
                b.key_scales,
                b.value_scales,
                b.key_written,
                b.value_written,
                c["slots"],
                key[:tokens],
                value[:tokens],
            )
        columns = b.tables.shape[1] * PAGE // COMPRESS
        scores = torch.empty(rows, columns, dtype=torch.float32, device=dev)
        top_width = -(-columns // 4096) * 512
        top_scores = torch.empty(
            2, rows, top_width, dtype=torch.float32, device=dev
        )
        top_indices = torch.empty(
            2, rows, top_width, dtype=torch.int32, device=dev
        )
        chosen = torch.empty(rows, SELECTION, dtype=torch.int32, device=dev)
        # Host-planned sharding, top-k selector mode, radix parts, and attention
        # splits as the package plans them (`src/kernels/qsa/layer.rs`).
        multiprocessors = torch.cuda.get_device_properties(
            rank.rank
        ).multi_processor_count
        shard = (
            (
                (rows >= 8 * WORLD and rows % (4 * WORLD) == 0)
                or (rows >= 2 * WORLD and rows % WORLD == 0 and columns > 20480)
            )
            and columns <= 65536
            and multiprocessors >= rows // WORLD
        )
        select_chunk = rows // WORLD if shard else rows
        if columns <= 20480:
            select_mode = 1
        elif (columns <= 65536 and (shard or rows <= 64)) or (
            rows <= 4 and columns <= 262_144
        ):
            select_mode = 2
        else:
            select_mode = 3
        parts = (
            radix_parts(columns, select_chunk, multiprocessors)
            if select_mode == 2
            else 0
        )
        splits = splits_of(rows, multiprocessors)
        partial = torch.empty(
            rows, HEADS, splits, HEAD, dtype=torch.float32, device=dev
        )
        lse = torch.empty(rows, HEADS, splits, dtype=torch.float32, device=dev)
        attended = torch.empty(
            rows, HEADS * HEAD, dtype=torch.bfloat16, device=dev
        )
        module.launch(
            "attend",
            rank.stream,
            **common(rank),
            projected=projected,
            position=c["position"],
            entry=c["entry"],
            live=c["live"],
            leading=c["leading"],
            trailing=c["trailing"],
            index_query=index_query,
            index_keys=b.index_keys,
            index_stride=b.index_stride,
            groups_per_block=PAGE // COMPRESS,
            index_tables=b.tables,
            index_width=b.tables.shape[1],
            query=query,
            scores=scores,
            columns=columns,
            top_scores=top_scores,
            top_indices=top_indices,
            top_width=top_width,
            chosen=chosen,
            select_mode=select_mode,
            shard_attend=int(shard),
            radix_parts=parts,
            attention_splits=splits,
            kv_keys=b.keys,
            kv_values=b.values,
            key_scales=b.key_scales,
            value_scales=b.value_scales,
            kv_stride=b.stride,
            page=PAGE,
            kv_tables=b.tables,
            kv_width=b.tables.shape[1],
            kv_dtype=4 if step.kv == "bf16" else 6,
            kv_blocks=b.keys.shape[0],
            partial=partial,
            lse=lse,
            attended=attended,
            **(collective(rank, r) if shard else {}),
        )
        s["attended"], s["projected"], s["chosen"] = attended, projected, chosen
        s.setdefault("keep", []).extend(
            (
                query,
                index_query,
                key,
                value,
                scores,
                top_scores,
                top_indices,
                chosen,
                partial,
                lse,
            )
        )

    def collective(rank, r):
        return {
            "unicast": buffer.unicast[r],
            "multicast": buffer.multicast,
            "local": buffer.local[r],
            "region_bytes": buffer.region,
            "rank": r,
            "ranks": WORLD,
        }

    def output(r, rank, s):
        out = torch.empty(
            rows, HIDDEN, dtype=torch.bfloat16, device=rank.device
        )
        if rows == 4:
            module.launch(
                "output",
                rank.stream,
                **common(rank),
                **collective(rank, r),
                attended=s["attended"],
                o_tiles=rank.tiles["o_proj"],
                reduce_output=out,
            )
        else:
            # The module's output projection reads o_proj's weight itself and
            # all-reduces its product in the same stage.
            module.launch(
                "output",
                rank.stream,
                **common(rank),
                **collective(rank, r),
                attended=s["attended"],
                reduce_input=rank.w["o_proj"],
                reduce_output=out,
            )
        s["output"] = out

    def moe_hyper(r, rank, s):
        a = s["attention"]
        hyper(r, rank, s, "moe", a["next"], s["output"], a["injection"])

    def experts(r, rank, s):
        dev = rank.device
        x = s["moe"]["mixed"]
        choices = rows * TOP
        # Up to 16 rows each choice's parts have their own slots.
        parts = EXPERT_PARTS if rows <= 16 else 1
        t = {}
        if rows in (4, 32):
            t["logits"] = torch.empty(
                rows, GATE_ROWS, dtype=torch.float32, device=dev
            )
        else:
            t["logits"] = gemm_f32(x, rank.gate)
        for name, shape, dtype in (
            ("expert_counts", (EXPERTS + 1,), torch.int32),
            ("expert_lists", (EXPERTS * 256 * 2,), torch.int32),
            ("choice_experts", (choices,), torch.int32),
            ("choice_weights", (choices,), torch.float32),
            ("choice_scales", (choices * 2,), torch.float32),
            ("shared_mid", (rows, EXPERT_COLUMNS), torch.bfloat16),
            ("quantized", (rows, QUANTIZED_ROW), torch.uint8),
            ("routed", (choices * parts, HIDDEN), torch.float32),
        ):
            t[name] = torch.empty(shape, dtype=dtype, device=dev)
        module.launch(
            "experts",
            rank.stream,
            **common(rank),
            block_input=x,
            gate_tiles=rank.tiles["gate"],
            fuse_router=int(rows in (4, 32)),
            up_gate=rank.experts[0],
            up_gate_scales=rank.experts[1],
            down=rank.experts[2],
            down_scales=rank.experts[3],
            first_scales=rank.first_scales,
            second_scales=rank.second_scales,
            **t,
        )
        s["experts"] = t

    def combine(r, rank, s):
        t = s["experts"]
        out = torch.empty(
            rows, HIDDEN, dtype=torch.bfloat16, device=rank.device
        )
        # The combine computes the shared expert's down projection itself at
        # every step size (no precomputed shared product).
        module.launch(
            "combine",
            rank.stream,
            **common(rank),
            **collective(rank, r),
            shared_mid=t["shared_mid"],
            shared_down=rank.w["shared_down"],
            routed=t["routed"],
            logits=t["logits"],
            combined=out,
        )
        s["block_out"] = out

    for stage in (
        attention_hyper,
        attention,
        output,
        moe_hyper,
        experts,
        combine,
    ):
        each(stage)
    for r in range(WORLD):
        torch.cuda.synchronize(r)
    return [
        {
            "hidden": s["moe"]["next"][:tokens],
            "block_output": s["block_out"][:tokens],
            "injection": s["moe"]["injection"][:tokens],
            "chosen": s["chosen"][:tokens],
        }
        for s in states
    ]


ROW_FACTOR, ROW_NORM_FLOOR = 5.0, 0.1


def compare(output, ref, tol: float) -> tuple[bool, str]:
    """Relative L2 overall within `tol`, and every row within five times it."""
    out, r = output.float(), ref.float()
    if not torch.isfinite(out).all():
        return False, "NaN or Inf"
    diff = out - r
    err = float(diff.norm() / r.norm().clamp(min=1e-12))
    rows = diff.flatten(1).norm(dim=-1)
    norms = r.flatten(1).norm(dim=-1)
    floor = (ROW_NORM_FLOOR * norms.mean()).clamp(min=1e-12)
    worst = float((rows / torch.maximum(norms, floor)).max())
    return (
        err <= tol and worst <= ROW_FACTOR * tol,
        f"{err:.3e} (worst row {worst:.3e}, bound {tol:g})",
    )


def check(
    step: Step, outputs: list[dict], bound: list[Bound], expect: dict
) -> list[str]:
    """Every bound the step misses, by name."""
    failures, report = [], []
    for name, tol in (
        ("hidden", 2e-2),
        ("injection", 0.12),
        ("block_output", 0.25),
    ):
        for r in range(WORLD):
            ok, message = compare(
                outputs[r][name].to("cuda:0"), expect[name], tol
            )
            if r == 0:
                report.append(f"{name}: {message}")
            if not ok:
                failures.append(f"rank {r} {name}: {message}")
    slots = slots_of(step)
    if step.kv == "bf16":
        # The stage writes a BF16 cache itself and raises each written block's
        # flags, as the runtime's write does.
        for r in range(WORLD):
            blocks = (slots // PAGE).to(bound[r].key_written.device)
            for flags in (bound[r].key_written, bound[r].value_written):
                if not bool((flags[blocks] == 1).all()):
                    failures.append(f"rank {r}: a written block's flag is down")
    for head in range(2):
        b = bound[2 * head]
        keys = decoded(b.keys, b.key_scales).to("cuda:0")
        values = decoded(b.values, b.value_scales).to("cuda:0")
        for name, plane, want in (
            ("keys", keys, expect["new_rows"][head][0]),
            ("values", values, expect["new_rows"][head][1]),
        ):
            got = plane[slots // PAGE, slots % PAGE]
            ok, message = compare(got, want, 0.1)
            report.append(f"new {name} head {head}: {message}")
            if not ok:
                failures.append(f"new {name}, head {head}: {message}")
    for r in range(WORLD):
        b = bound[r]
        if expect["written_groups"]:
            blocks = torch.tensor(
                [g[0] for g in expect["written_groups"]],
                device=b.index_keys.device,
            )
            within = torch.tensor(
                [g[1] for g in expect["written_groups"]],
                device=b.index_keys.device,
            )
            got = b.index_keys[blocks, within].to("cuda:0")
            want = expect["index_keys"][
                blocks.to("cuda:0"), within.to("cuda:0")
            ]
            ok, message = compare(got, want, 0.1)
            if r == 0:
                report.append(f"index keys: {message}")
            if not ok:
                failures.append(f"rank {r} index keys: {message}")
        ring_keys = b.ring.view(torch.bfloat16)
        ring_words = b.ring.view(torch.int32)
        keys = torch.stack(
            [
                ring_keys[int(p) // 2 : int(p) // 2 + RING * INDEX_HEAD].view(
                    RING, INDEX_HEAD
                )
                for p in b.ring_key_pages
            ]
        ).to("cuda:0")
        words = torch.stack(
            [
                ring_words[int(p) // 4 : int(p) // 4 + RING * 4].view(RING, 4)
                for p in b.ring_position_pages
            ]
        ).to("cuda:0")
        ok, message = compare(
            keys.flatten(0, 1), expect["ring_keys"].flatten(0, 1), 0.1
        )
        if not ok:
            failures.append(f"rank {r} ring keys: {message}")
        if not torch.equal(words, expect["ring_positions"]):
            failures.append(f"rank {r} ring coordinates differ")
    print(f"{step.batch}x{step.span} {step.kv}: " + "; ".join(report))
    return failures


def run_case(
    module, ranks, buffer, batch, context, span, kv, seed=1
) -> list[str]:
    step = make_step(batch, context, span, kv, seed)
    expect = reference(step)
    bound = [bind(step, r) for r in range(WORLD)]
    outputs = run(module, ranks, buffer, step, bound)
    return check(step, outputs, bound, expect)


#: Decode steps (one token a request) and verification steps (four), over
#: contexts whose groups a histogram selector serves (300 to 8K), whose
#: selection runs the partition selector (64K at many tokens) or the radix
#: selector (64K at four tokens or fewer); four or fewer tokens run the module's
#: four-row kernels, 32 its 32-row router, 256 its fused experts.
CASES = [
    (1, 300, 4, "bf16"),
    (8, 3000, 4, "bf16"),
    (8, 2100, 4, "bf16"),
    (1, 8192, 4, "bf16"),
    (32, 8192, 4, "bf16"),
    (64, 8192, 4, "bf16"),
    (1, 65536, 4, "bf16"),
    (8, 65536, 4, "bf16"),
    (1, 2100, 1, "bf16"),
    (3, 2100, 1, "bf16"),
    (4, 8192, 1, "bf16"),
    (32, 8192, 1, "bf16"),
    (100, 3000, 1, "bf16"),
    (256, 2100, 1, "bf16"),
    (2, 65536, 1, "bf16"),
    (1, 8192, 4, "e4m3"),
    (8, 3000, 4, "e4m3"),
    (32, 2100, 1, "e4m3"),
    (64, 8192, 4, "e4m3"),
]


@pytest.mark.parametrize(
    ("batch", "context", "span", "kv"),
    CASES,
    ids=[f"{b}x{s}-{c}-{k}" for b, c, s, k in CASES],
)
def test_step_matches_definition(
    module, ranks, buffer, batch, context, span, kv
):
    assert run_case(module, ranks, buffer, batch, context, span, kv) == []


def test_long_context_step(module, ranks, buffer):
    """One request of four tokens at 999 000 positions, the widest radix row."""
    free = min(torch.cuda.mem_get_info(r)[0] for r in range(WORLD))
    if free < 24 << 30:
        pytest.skip("too little device memory for a million-position cache")
    assert run_case(module, ranks, buffer, 1, 999_000, 4, "bf16") == []


def test_mixed_order_in_one_process(module, ranks, buffer):
    """Shapes of every path in one process, through one buffer.

    A serving process runs every shape in some order: each step's numbers hold
    whatever ran before it.
    """
    order = [
        (64, 8192, 4, "bf16"),
        (1, 300, 4, "bf16"),
        (32, 8192, 1, "bf16"),
        (1, 65536, 4, "bf16"),
        (256, 2100, 1, "bf16"),
        (3, 2100, 1, "e4m3"),
        (8, 3000, 4, "bf16"),
        (64, 8192, 4, "bf16"),
        (1, 8192, 4, "bf16"),
    ]
    failures = []
    for seed, case in enumerate(order, start=7):
        failures += [
            f"{case}: {f}"
            for f in run_case(module, ranks, buffer, *case, seed=seed)
        ]
    assert failures == []


def test_selection_ranks_the_boundary_exactly(module, ranks, buffer):
    """Over more than 100 000 visible groups the 512th group's bin is ranked.

    The radix selector's bin of the 512th best score holds on the order of a
    thousand groups there for a few hundred slots. Each token's selected groups
    must be its best 512 by score up to the selector's sub-bin resolution
    (twelve more key bits, 2^-15 of a score), not the first members of the bin.
    """
    step = make_step(1, 600_000, 4, "bf16", seed=5)
    bound = [bind(step, r) for r in range(WORLD)]
    outputs = run(module, ranks, buffer, step, bound)
    expect = reference(step)
    chosen = outputs[0]["chosen"].to("cuda:0")
    for token, scores in enumerate(expect["scores"]):
        groups = chosen[token, : BLOCK_TOPK * COMPRESS : COMPRESS] // COMPRESS
        picked = scores[groups.long()].sort(descending=True).values
        best = scores.topk(BLOCK_TOPK).values
        gap = float(((best - picked) / best.abs().clamp(min=1e-12)).max())
        assert gap <= 2.0**-14, (
            f"token {token}: a selected group {gap:.2e} below"
        )
