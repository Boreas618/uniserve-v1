"""The quantized products' kernels of ``builtin-kernels`` on a GPU.

The operators are ``layers::ops::quantized``'s: ``dynamic_scale``,
``fp8_quantize``, ``nvfp4_quantize``, ``nvfp4_gemm``, ``fp8_gemm`` and
``dequant_gemm``, each scale the ``[1]`` F32 multiplier that decodes an
encoding (``value = code · block scale · scale``), and the routed experts'
sums over quantized stacks (``nvfp4_fused_moe``, ``dequant_fused_moe`` and
``mxfp4_fused_moe``, whose MX encodings are their block scales alone). These
tests compile the programs the package's launches compile
(``src/quantized.rs``, ``src/quantized_moe.rs``), with the same constants and
through the compile environment's own drivers, launch them as
the launches do, and compare with the operators' formulas evaluated in FP32:
an encoder's bytes exactly, a measured scale exactly, a product to the one
rounding of its FP32 result into the output's type.

The tests run in the compile environment, whose drivers and locked Triton
they compile with, on a host with a data-center Blackwell GPU
(``just test-python-kernels``).
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading

import pytest
import torch
import triton
from hlse_compile import request as request_module
from hlse_compile import toolchain as toolchain_module
from hlse_compile import triton as compile_triton
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 0),
        reason="requires a data-center Blackwell GPU (sm_100a)",
    ),
]

#: The package's kernel sources, by their paths in its ``kernels`` directory.
KERNELS = (
    pathlib.Path(__file__).resolve().parents[4]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
)

#: The target a GB200 is built for.
TARGET = request_module.Target.named("sm_100a")

#: The compiler processes one compilation may run.
JOBS = 4

#: The ranges of the two encodings: the largest E4M3 magnitude, and the
#: largest E2M1 code under the largest E4M3 block scale.
FP8_RANGE = 448.0
NVFP4_RANGE = 6.0 * 448.0

#: The constants' launch types, as ``hlse::compute::Value::Type`` states
#: them.
I32 = {"type": "i32", "aligned": False}
I64 = {"type": "i64", "aligned": False}
F32 = {"type": "fp32", "aligned": False}


def pointer(name: str, aligned: bool = True) -> dict:
    """A pointer's launch type."""
    return {"type": name, "aligned": aligned}


def extent(value: int) -> dict:
    """An ``i32`` extent, aligned when it is a multiple of sixteen
    (``triton.rs``'s ``extent``).
    """  # noqa: D205
    return {"type": "i32", "aligned": value % 16 == 0}


def element(dtype: torch.dtype) -> str:
    """A tensor element's Triton pointer type."""
    return {
        torch.bfloat16: "*bf16",
        torch.float16: "*fp16",
        torch.float32: "*fp32",
        torch.uint8: "*u8",
        torch.float8_e4m3fn: "*fp8e4nv",
    }[dtype]


def scalar(value: float) -> torch.Tensor:
    """A tensor scale: one F32 word on the device."""
    return torch.tensor([value], dtype=torch.float32, device="cuda")


@pytest.fixture(scope="module", autouse=True)
def exact_reference():
    """FP32 references without TF32 products."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.fixture(scope="module")
def workspace(tmp_path_factory) -> pathlib.Path:
    """The compile jobs' directory: one workspace per source, and the cache
    of pinned sources.
    """  # noqa: D205
    return tmp_path_factory.mktemp("quantized")


# ---------------------------------------------------------------------------
# Programs, compiled as the compile cache compiles them.


def stage(root: pathlib.Path, files: dict[str, str]) -> pathlib.Path:
    """A source's workspace: each file of the package's ``kernels`` directory
    at the path the source names it by (``hlse::kernel_file!``).
    """  # noqa: D205
    root.mkdir(parents=True, exist_ok=True)
    for path, file in files.items():
        shutil.copyfile(KERNELS / file, root / path)
    return root


class TritonProgram:
    """A Triton source compiled with one set of constants for the target."""

    def __init__(self, root, files, module, kernel, constants):
        package = stage(root / module, files)
        if str(package) not in sys.path:
            sys.path.insert(0, str(package))
        compilation = compile_triton.stated(
            importlib.import_module(module), kernel, constants, TARGET, kernel
        )
        self.compiled = triton.compile(
            ASTSource(
                compilation["kernel"],
                compilation["signature"],
                compilation["constexprs"],
                compilation["attributes"],
            ),
            target=GPUTarget(
                TARGET.backend, TARGET.capability, TARGET.warp_size
            ),
            options=compilation["options"],
        )

    def launch(self, grid, *arguments):
        """Launch over ``grid`` with the runtime arguments in order."""
        self.compiled[grid](*arguments)


@functools.cache
def triton_program(root, files, module, kernel, constants) -> TritonProgram:
    return TritonProgram(
        root, dict(files), module, kernel, json.loads(constants)
    )


def program(root, files, module, kernel, constants) -> TritonProgram:
    """The compiled program of ``constants``, compiled once."""
    return triton_program(
        root,
        tuple(files.items()),
        module,
        kernel,
        json.dumps(constants, sort_keys=True),
    )


class NativeModule:
    """A CUDA or CuTe DSL source's module, compiled by a compile job.

    The job is the compile cache's: ``python -m hlse_compile compile`` in
    the source's workspace, the request on its standard input. The module is
    the ``module.so`` it writes, launched through its ``hlse_launch``
    entry with the call structure its ``metadata.json`` states, packed as the
    compile base packs it: field after field with C alignment, then the
    message bytes.
    """

    def __init__(self, root, kind, files, fields, key):
        package = stage(root / key / "package", files)
        output = root / key / "module"
        request = {
            "kind": kind,
            "key": key,
            "module": "build",
            "kernel": None,
            "fields": fields,
            "package": str(package),
            "output": str(output),
            "target": dataclasses.asdict(TARGET),
            "jobs": JOBS,
            "cache": str(root / "pins"),
            "misses": str(root / key / "misses"),
            "toolchain": dataclasses.asdict(toolchain_module.describe()),
        }
        environment = {**os.environ, "MAX_JOBS": str(JOBS)}
        # As the compile cache runs a job: a job only reads the cache of
        # pins, so each pinned file it misses is provisioned and the job run
        # again.
        provisioned: set[str] = set()
        while True:
            pathlib.Path(request["misses"]).write_text("")
            done = subprocess.run(
                [sys.executable, "-m", "hlse_compile", "compile"],
                input=json.dumps(request),
                cwd=package,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            misses = {
                line
                for line in pathlib.Path(request["misses"])
                .read_text()
                .splitlines()
                if line
            } - provisioned
            if done.returncode == 0 or not misses:
                break
            for line in sorted(misses):
                miss = json.loads(line)
                subprocess.run(
                    [sys.executable, "-m", "hlse_compile", "provision"]
                    + [miss["pin"], "--cache", request["cache"]]
                    + [f"--file={name}" for name in miss["files"]],
                    env=environment,
                    check=True,
                )
            provisioned |= misses
        assert done.returncode == 0, done.stderr[-8000:]

        metadata = json.loads((output / "metadata.json").read_text())
        fields_ = [
            (name, field_type(kind_))
            for name, kind_ in metadata["signature"].items()
        ]
        if metadata["error_bytes"]:
            fields_.append(("error", ctypes.c_char * metadata["error_bytes"]))
        self.call = type("Call", (ctypes.Structure,), {"_fields_": fields_})
        # The library is opened as the base opens a native module, its
        # symbols bound lazily and kept local, and its load entry, when it
        # has one, is handed the directory of its files (the cubins a
        # trtllm-gen module reads).
        self.library = ctypes.CDLL(
            str(output / "module.so"), mode=os.RTLD_LAZY | os.RTLD_LOCAL
        )
        if hasattr(self.library, "hlse_load"):
            loaded = LoadCall(str(output).encode())
            status = self.library.hlse_load(ctypes.byref(loaded), None)
            assert status == 0, loaded.error.decode()
        if hasattr(self.library, "hlse_selections"):
            # In-memory selection table kept alive for the loaded module's
            # lifetime (`hlse_selections.h`), as `backends/ops/src/selection.rs`
            # binds one before any launch.
            recorded: dict[bytes, bytes] = {}

            def _find(
                _handle, problem, problem_bytes, choice, choice_bytes, _error
            ):
                key = ctypes.string_at(problem, problem_bytes)
                stored = recorded.get(key)
                if stored is None:
                    return 0
                if len(stored) != choice_bytes:
                    return -1
                ctypes.memmove(choice, stored, choice_bytes)
                return 1

            def _agree(
                _handle, problem, problem_bytes, choice, choice_bytes, _error
            ):
                key = ctypes.string_at(problem, problem_bytes)
                stored = recorded.setdefault(
                    key, ctypes.string_at(choice, choice_bytes)
                )
                if len(stored) != choice_bytes:
                    return -1
                ctypes.memmove(choice, stored, choice_bytes)
                return 0

            self._selection_find = _SELECTION_FN(_find)
            self._selection_agree = _SELECTION_FN(_agree)
            self._selection_table = SelectionTable(
                None, self._selection_find, self._selection_agree
            )
            self.library.hlse_selections.restype = ctypes.c_int32
            self.library.hlse_selections.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            status = self.library.hlse_selections(
                ctypes.byref(self._selection_table), None
            )
            assert status == 0, "hlse_selections refused the selection table"
        self.library.hlse_launch.restype = ctypes.c_int32
        self.library.hlse_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]

    def launch(self, *arguments):
        """Launch with the call's fields in order: a tensor is its address,
        ``None`` a null pointer, and an error buffer inside the signature is
        passed as ``b""``.
        """  # noqa: D205
        self.bind(*arguments)()

    def bind(self, *arguments):
        """The launch of ``arguments`` (as ``launch`` takes them) on the
        current stream, as a function that runs it: the call structure is
        packed once, so a run costs little more than the entry's own work.
        """  # noqa: D205
        words = [
            0
            if argument is None
            else argument.data_ptr()
            if isinstance(argument, torch.Tensor)
            else argument
            for argument in arguments
        ]
        call = self.call(*words)
        stream = torch.cuda.current_stream().cuda_stream
        entry = self.library.hlse_launch

        def run():
            status = entry(ctypes.byref(call), stream)
            assert status == 0, call.error.decode()

        return run


class LoadCall(ctypes.Structure):
    """A native module's load entry's call (``hlse_load.h``)."""

    _fields_ = (("directory", ctypes.c_char_p), ("error", ctypes.c_char * 512))


_SELECTION_FN = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_void_p,
)


class SelectionTable(ctypes.Structure):
    """A native module's kernel-selection table (``hlse_selections.h``)."""

    _fields_ = (
        ("handle", ctypes.c_void_p),
        ("find", _SELECTION_FN),
        ("agree", _SELECTION_FN),
    )


def field_type(kind: str):
    """The ctypes type of a call structure's field, as a signature names it:
    a pointer, an ``i64``, an ``fp32`` or a ``char[N]`` buffer.
    """  # noqa: D205
    if kind.startswith("*"):
        return ctypes.c_uint64
    if kind.startswith("char["):
        return ctypes.c_char * int(kind[len("char[") : -1])
    return {"i64": ctypes.c_int64, "fp32": ctypes.c_float}[kind]


@functools.cache
def native_module(root, kind, files, fields, key) -> NativeModule:
    return NativeModule(root, kind, dict(files), json.loads(fields), key)


def module(root, kind, files, fields, key) -> NativeModule:
    """The compiled module of ``fields``, compiled once."""
    return native_module(
        root, kind, tuple(files.items()), json.dumps(fields), key
    )


# ---------------------------------------------------------------------------
# The launches, as `src/quantized.rs` launches the programs.

DYNAMIC_SCALE = {"dynamic_scale.py": "linear/dynamic_scale/dynamic_scale.py"}
FP8_QUANTIZE = {"fp8_quantize.py": "linear/fp8/fp8_quantize.py"}
NVFP4_QUANTIZE = {"nvfp4_quantize.py": "linear/nvfp4/nvfp4_quantize.py"}
NVFP4_GEMM = {
    "build.py": "linear/nvfp4/build.py",
    "nvfp4_gemm.py": "linear/nvfp4/nvfp4_gemm.py",
    "entry.cpp": "linear/nvfp4/entry.cpp",
    "nvfp4_gemm.h": "linear/nvfp4/nvfp4_gemm.h",
}
GEMM = {
    "build.py": "linear/gemm/build.py",
    "gemm.cpp": "linear/gemm/gemm.cpp",
    "gemm.h": "linear/gemm/gemm.h",
}
MXFP8_GEMM = {
    "build.py": "linear/mxfp8/build.py",
    "mxfp8_gemm.cu": "linear/mxfp8/mxfp8_gemm.cu",
    "mxfp8_gemm.h": "linear/mxfp8/mxfp8_gemm.h",
}
DEQUANT_GEMM = {
    "dequant_gemm.py": "linear/dequant/dequant_gemm.py",
    "dequant_tile.py": "linear/dequant/dequant_tile.py",
}


def dynamic_scale(root, x: torch.Tensor, range_: float) -> torch.Tensor:
    block, partials_cap = 4096, 1024
    elements = x.numel()
    programs = min(max(-(-elements // block), 1), partials_cap)
    partials = torch.empty(programs, dtype=torch.float32, device="cuda")
    scale = torch.empty(1, dtype=torch.float32, device="cuda")

    program(
        root,
        DYNAMIC_SCALE,
        "dynamic_scale",
        "_absmax_kernel",
        {
            "x_ptr": pointer(element(x.dtype)),
            "partials_ptr": pointer("*fp32"),
            "elements": I64,
            "BLOCK": block,
            "num_warps": 8,
        },
    ).launch((programs, 1, 1), x, partials, elements)
    program(
        root,
        DYNAMIC_SCALE,
        "dynamic_scale",
        "_dynamic_scale_kernel",
        {
            "partials_ptr": pointer("*fp32"),
            "scale_ptr": pointer("*fp32"),
            "count": I32,
            "range_": F32,
            "TILE": partials_cap,
            "num_warps": 4,
        },
    ).launch((1, 1, 1), partials, scale, programs, range_)
    return scale


def fp8_quantize(root, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    block = 1024
    rows, columns = x.shape
    out = torch.empty(rows, columns, dtype=torch.float8_e4m3fn, device="cuda")
    program(
        root,
        FP8_QUANTIZE,
        "fp8_quantize",
        "_fp8_quantize_kernel",
        {
            "x_ptr": pointer(element(x.dtype)),
            "scale_ptr": pointer("*fp32"),
            "out_ptr": pointer("*fp8e4nv"),
            "columns": extent(columns),
            "x_row_stride": I64,
            "out_row_stride": I64,
            "BLOCK": block,
            "num_warps": 4,
        },
    ).launch(
        (rows, -(-columns // block), 1),
        x,
        scale,
        out,
        columns,
        x.stride(0),
        out.stride(0),
    )
    return out


def swizzled_extents(rows: int, columns: int) -> tuple[int, int]:
    """``Layout::Swizzled.extents(&[rows, columns])``."""
    return -(-rows // 128) * 128, -(-columns // 4) * 4


def nvfp4_quantize(root, x: torch.Tensor, scale: torch.Tensor, swizzled=True):
    """The encoding of ``x``, its block scales swizzled or row-major."""
    rows, columns = x.shape
    chunk = min(1 << (columns - 1).bit_length(), 1024)
    padded = (
        swizzled_extents(rows, columns // 16)
        if swizzled
        else (rows, columns // 16)
    )
    values = torch.empty(rows, columns // 2, dtype=torch.uint8, device="cuda")
    # The encoder writes every byte, padding included: fill the buffer with
    # bytes it must overwrite.
    scales = torch.full(padded, 0x7F, dtype=torch.uint8, device="cuda")
    program(
        root,
        NVFP4_QUANTIZE,
        "nvfp4_quantize",
        "_nvfp4_quantize_kernel",
        {
            "x_ptr": pointer(element(x.dtype)),
            "scale_ptr": pointer("*fp32"),
            "values_ptr": pointer("*u8"),
            "scales_ptr": pointer("*u8"),
            "rows": I64,
            "x_row_stride": I64,
            "COLUMNS": columns,
            "BLOCK": chunk,
            "SWIZZLED": swizzled,
            "PADDED_COLUMNS": padded[1],
            "PADDED_TILE": 1 << (padded[1] - 1).bit_length(),
            "num_warps": 4,
        },
    ).launch(
        (rows, -(-columns // chunk), 1),
        x,
        scale,
        values,
        scales,
        rows,
        x.stride(0),
    )
    return values, scales


def nvfp4_gemm(root, x, x_scale, values, scales, scale, bias):
    rows, k = x.shape
    n = values.shape[0]
    output = {torch.bfloat16: "bf16", torch.float16: "f16"}[x.dtype]
    product = module(
        root,
        "cute_dsl",
        NVFP4_GEMM,
        {"output": output, "n": n, "k": k, "bias": bias is not None},
        f"nvfp4-gemm-{output}-{n}-{k}-{int(bias is not None)}",
    )
    x_values, x_scales = nvfp4_quantize(root, x, x_scale)
    # The output's rows, followed by a tile of rows the product must leave
    # as they are.
    held = torch.full((rows + 128, n), torch.nan, dtype=x.dtype, device="cuda")
    out = held[:rows]
    product.launch(
        x_values,
        x_scales,
        x_scale,
        values,
        scales,
        scale,
        bias,
        out,
        rows,
        n,
        k,
    )
    torch.cuda.synchronize()
    assert held[rows:].isnan().all()
    return out


def fp8_gemm(root, x, x_scale, weight, scale, bias):
    codes = fp8_quantize(root, x, x_scale)
    out = torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device="cuda")
    fp8_product(root, codes, x_scale, weight, scale, bias, x.dtype)(out)()
    return out


def fp8_product(root, codes, x_scale, weight, scale, bias, dtype):
    """The per-tensor FP8 product of ``codes`` (``[m, k]`` E4M3 under
    ``x_scale``) and ``weight`` (``[n, k]`` E4M3 under ``scale``), as a
    function that binds its launch into an ``[m, n]`` output of ``dtype`` on
    the current stream (``NativeModule.bind``), launched as
    ``src/quantized.rs`` launches it: with the cuBLASLt workspace the
    caller's, allocated here once for every launch.
    """  # noqa: D205
    rows, k = codes.shape
    n = weight.shape[0]
    output = {torch.bfloat16: "CUDA_R_16BF", torch.float16: "CUDA_R_16F"}[dtype]
    product = module(
        root,
        "cuda",
        GEMM,
        {
            "HLSE_INPUT_TYPE": "CUDA_R_8F_E4M3",
            "HLSE_WEIGHT_TYPE": "CUDA_R_8F_E4M3",
            "HLSE_ACCUMULATE_TYPE": "CUBLAS_COMPUTE_32F",
            "HLSE_OUTPUT_TYPE": output,
            "HLSE_KXN": False,
            "HLSE_BIAS": bias is not None,
        },
        f"fp8-gemm-{output}-{int(bias is not None)}",
    )
    # The product's scratch is the caller's: the 32 MiB a forward offers it.
    workspace_bytes = 32 << 20
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="cuda")

    def bind(out: torch.Tensor):
        return product.bind(
            out,
            codes,
            weight,
            bias,
            scale,
            x_scale,
            workspace,
            rows,
            n,
            k,
            k,
            k,
            n,
            workspace_bytes,
            1,  # batch_count
            0,  # input_batch_stride
            0,  # weight_batch_stride
            0,  # out_batch_stride
            1.0,
        )

    return bind


def mxfp8_gemm(root, codes, a_scale, weight, w_scale, groups, dtype):
    out = torch.empty(
        codes.shape[0], weight.shape[0], dtype=dtype, device="cuda"
    )
    mxfp8_product(root, codes, a_scale, weight, w_scale, groups, dtype)(out)()
    return out


def mxfp8_product(root, codes, a_scale, weight, w_scale, groups, dtype):
    """The MXFP8 block-scaled product of ``codes`` (``[m, groups * k]`` E4M3,
    UE8M0 ``a_scale`` per 32 of them) and ``weight`` (``[groups * n, k]``
    E4M3, UE8M0 ``w_scale`` per 32 columns of 1 or 32 rows), as a function
    that binds its launch into an ``[m, groups * n]`` output of ``dtype`` on
    the current stream (``NativeModule.bind``), launched as ``src/core.rs``
    launches it: with the swizzled scales' scratch and the cuBLASLt workspace
    the caller's, allocated here once for every launch.
    """  # noqa: D205
    rows, total_k = codes.shape
    total_n, k = weight.shape
    n = total_n // groups
    block_n = total_n // w_scale.shape[0]
    output, size = {
        torch.bfloat16: ("CUDA_R_16BF", 2),
        torch.float32: ("CUDA_R_32F", 4),
    }[dtype]
    product = module(
        root,
        "cuda",
        MXFP8_GEMM,
        {"HLSE_OUTPUT_TYPE": output, "HLSE_OUTPUT_BYTES": size},
        f"mxfp8-gemm-{output}",
    )

    # Each group's scales in the 128x4 swizzled layout.
    a_extents = swizzled_extents(rows, k // 32)
    w_extents = swizzled_extents(n, k // 32)
    swizzled_a = torch.empty(
        groups * a_extents[0] * a_extents[1], dtype=torch.uint8, device="cuda"
    )
    swizzled_w = torch.empty(
        groups * w_extents[0] * w_extents[1], dtype=torch.uint8, device="cuda"
    )
    workspace_bytes = 32 << 20
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="cuda")

    def bind(out: torch.Tensor):
        return product.bind(
            out,
            codes,
            a_scale,
            weight,
            w_scale,
            swizzled_a,
            swizzled_w,
            workspace,
            rows,
            n,
            k,
            groups,
            total_k,
            a_scale.stride(0),
            block_n,
            total_n,
            workspace_bytes,
        )

    return bind


def ue8m0(exponents: torch.Tensor, block: int, rows: int = 1) -> torch.Tensor:
    """The factors UE8M0 ``exponents`` decode to (``2^(e - 127)``), each
    repeated over the ``rows`` rows and ``block`` columns it scales.
    """  # noqa: D205
    factors = torch.exp2(exponents.float() - 127.0)
    return factors.repeat_interleave(rows, 0).repeat_interleave(block, 1)


def dequant_gemm(root, x, values, scales, scale, blocks, bias):
    rows, k = x.shape
    n = values.shape[0]
    nvfp4 = values.dtype == torch.uint8
    block_m = 16 if rows <= 16 else 32
    block_k, block_rows = (64, 1) if nvfp4 else (blocks[1], blocks[0])
    out = torch.empty(rows, n, dtype=x.dtype, device="cuda")
    program(
        root,
        DEQUANT_GEMM,
        "dequant_gemm",
        "_dequant_gemm_kernel",
        {
            "x_ptr": pointer(element(x.dtype)),
            "values_ptr": pointer(element(values.dtype)),
            "scales_ptr": pointer("*fp8e4nv" if nvfp4 else "*fp32"),
            "scale_ptr": pointer("*fp32", False),
            "bias_ptr": pointer(element(x.dtype), False),
            "out_ptr": pointer(element(x.dtype)),
            "m": I32,
            "n": extent(n),
            "k": extent(k),
            "x_row_stride": extent(x.stride(0)),
            "out_row_stride": extent(out.stride(0)),
            "PACKING": "nvfp4" if nvfp4 else "fp8_blocks",
            "BIAS": bias is not None,
            "BLOCK_M": block_m,
            "BLOCK_N": 64,
            "BLOCK_K": block_k,
            "BLOCK_ROWS": block_rows,
            "num_warps": 4,
            "num_stages": 3,
        },
    ).launch(
        (-(-rows // block_m), -(-n // 64), 1),
        x,
        values,
        scales,
        0 if scale is None else scale,
        0 if bias is None else bias,
        out,
        rows,
        n,
        k,
        x.stride(0),
        out.stride(0),
    )
    return out


# ---------------------------------------------------------------------------
# The operators' formulas in FP32.


def divide(numerator: torch.Tensor, denominator: torch.Tensor):
    """``numerator / denominator`` elementwise, the IEEE quotient: a device
    tensor divisor, never a host scalar (which PyTorch multiplies by its
    reciprocal).
    """  # noqa: D205
    return numerator / denominator.expand_as(numerator)


def e4m3(values: torch.Tensor) -> torch.Tensor:
    """The saturating round-to-nearest-even E4M3 encoding."""
    return values.clamp(-FP8_RANGE, FP8_RANGE).to(torch.float8_e4m3fn)


#: The E2M1 magnitudes, by code.
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e2m1(values: torch.Tensor) -> torch.Tensor:
    """The saturating round-to-nearest-even E2M1 codes of FP32 ``values``,
    sign in bit 3: a midpoint goes to the code of even mantissa, and a
    negative value that rounds to zero is the negative zero.
    """  # noqa: D205
    magnitude = values.abs()
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    # (upper bound of the magnitudes rounding to this code, inclusive).
    bounds = [
        (0.25, True),
        (0.75, False),
        (1.25, True),
        (1.75, False),
        (2.5, True),
        (3.5, False),
        (5.0, True),
    ]
    for bound, inclusive in bounds:
        above = magnitude > bound if inclusive else magnitude >= bound
        code += above.to(torch.uint8)
    sign = torch.signbit(values).to(torch.uint8) << 3
    return code | sign


def e2m1_value(codes: torch.Tensor) -> torch.Tensor:
    """The FP32 value of E2M1 codes."""
    table = torch.tensor(E2M1, dtype=torch.float32, device=codes.device)
    magnitude = table[(codes & 7).long()]
    return torch.where(codes & 8 != 0, -magnitude, magnitude)


@dataclasses.dataclass
class Nvfp4:
    """An NVFP4 encoding: packed codes, linear block scales, tensor scale."""

    values: torch.Tensor
    scales: torch.Tensor
    scale: torch.Tensor

    def decoded(self) -> torch.Tensor:
        """``code · block scale`` in FP32, without the tensor scale."""
        low, high = self.values & 15, self.values >> 4
        codes = torch.stack([low, high], dim=-1).flatten(-2)
        blocks = self.scales.view(torch.float8_e4m3fn).float()
        return e2m1_value(codes) * blocks.repeat_interleave(16, dim=-1)


def nvfp4_encode(x: torch.Tensor, scale: torch.Tensor) -> Nvfp4:
    """``Nvfp4Quantize``'s formula, with linear block scales."""
    rows, columns = x.shape
    blocks = x.float().reshape(rows, columns // 16, 16)
    amax = blocks.abs().amax(dim=-1)
    six = torch.full_like(amax, 6.0)
    block = e4m3(divide(divide(amax, six), scale))
    denominator = block.float() * scale
    quotient = torch.where(
        denominator[..., None] != 0,
        divide(blocks, denominator[..., None]),
        torch.zeros_like(blocks),
    )
    codes = e2m1(quotient).reshape(rows, columns)
    values = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return Nvfp4(values, block.view(torch.uint8), scale)


def swizzle(scales: torch.Tensor) -> torch.Tensor:
    """Block scales ``[rows, columns]`` arranged as ``Layout::Swizzled``
    states: zero-padded to whole 128x4 tiles, entry ``(r, c)`` at
    ``c % 4 + (c // 4) · 512 + (r % 32) · 16 + ((r % 128) // 32) · 4 +
    (r // 128) · 128 · padded columns``.
    """  # noqa: D205
    rows, columns = scales.shape
    padded_rows, padded_columns = swizzled_extents(rows, columns)
    padded = torch.zeros(
        padded_rows, padded_columns, dtype=scales.dtype, device=scales.device
    )
    padded[:rows, :columns] = scales
    r = torch.arange(padded_rows, device=scales.device)[:, None]
    c = torch.arange(padded_columns, device=scales.device)[None, :]
    offset = (
        c % 4
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (r // 128) * 128 * padded_columns
    )
    out = torch.empty_like(padded).flatten()
    out[offset.flatten()] = padded.flatten()
    return out.reshape(padded_rows, padded_columns)


def assert_rounded(out: torch.Tensor, reference: torch.Tensor, spread, terms):
    """``out`` is the FP32 ``reference`` rounded once into ``out``'s type, up
    to the order of the two FP32 sums: half an ulp of the output's type of the
    reference, plus twice the worst-case error of an FP32 sum of ``terms``
    terms (``terms · 2^-24`` of the sum of their magnitudes, ``spread``).
    """  # noqa: D205
    ulp = torch.finfo(out.dtype).eps
    error = (out.float() - reference).abs()
    bound = reference.abs() * ulp / 2 + spread * (2 * terms * 2.0**-24)
    worst = (error / bound).max().item()
    assert worst <= 1.0, f"the largest error is {worst} of its bound"


def normal(*shape, dtype=torch.bfloat16, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


def capture_concurrently(products, outs) -> list[torch.cuda.CUDAGraph]:
    """The launches of each of ``products`` into each of its ``outs`` captured
    into a CUDA graph of its own, each from its own host thread on its own
    stream, every capture open before any thread launches: the engine's
    warm-up capturers capture graphs of one shape at once in the same way.
    ``products[i](out)`` binds a launch on the current stream
    (``NativeModule.bind``); binding before the capture leaves the threads
    little but the entry's own work to run, so their launches overlap.
    Returns the graphs in the order of ``products``; the first failure of a
    thread is raised.
    """  # noqa: D205
    barrier = threading.Barrier(len(products))
    graphs = [torch.cuda.CUDAGraph() for _ in products]
    failures = []

    def capture(graph, product, outs):
        try:
            with torch.cuda.stream(torch.cuda.Stream()):
                runs = [product(out) for out in outs]
                # A thread-local capture forbids unsafe CUDA calls only on
                # the capturing thread, so concurrent captures may coexist.
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    barrier.wait()
                    for run in runs:
                        run()
                finally:
                    graph.capture_end()
        except BaseException as error:  # noqa: BLE001 - reraised below
            barrier.abort()
            failures.append(error)

    threads = [
        threading.Thread(target=capture, args=arguments)
        for arguments in zip(graphs, products, outs, strict=True)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise failures[0]
    return graphs


# ---------------------------------------------------------------------------
# The tests.


def test_dynamic_scale_is_the_largest_magnitude_over_the_range(workspace):
    torch.manual_seed(0)
    # A tensor of one partial with a tail, one of more blocks than partials
    # (every program folding several), and a tensor of zeros.
    cases = [
        (normal(37, 1000, scale=3.0), FP8_RANGE),
        (normal(1100, 4096, dtype=torch.float32), NVFP4_RANGE),
        (normal(3, 64, dtype=torch.float16, scale=0.01), 1.0),
        (torch.zeros(5, 96, dtype=torch.bfloat16, device="cuda"), FP8_RANGE),
    ]
    for x, range_ in cases:
        scale = dynamic_scale(workspace, x, range_)
        amax = x.float().abs().max().clamp_min(1e-12).reshape(1)
        expected = divide(amax, torch.full_like(amax, range_))
        torch.cuda.synchronize()
        assert scale.item() == expected.item(), (x.shape, x.dtype)


def test_fp8_quantize_writes_the_formulas_codes(workspace):
    torch.manual_seed(1)
    for dtype in (torch.bfloat16, torch.float16):
        # Rows of a wider tensor, and a scale under which the largest
        # magnitudes saturate.
        wide = normal(33, 1100, dtype=dtype, scale=2.0)
        x = wide[:, :1040]
        scale = scalar(x.float().abs().max().item() / FP8_RANGE * 0.8)
        out = fp8_quantize(workspace, x, scale)
        expected = e4m3(divide(x.float(), scale))
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("swizzled", [True, False])
def test_nvfp4_quantize_writes_the_formulas_bytes_in_its_layout(
    workspace, swizzled
):
    torch.manual_seed(2)
    # Rows past one 128-row tile, 65 blocks a row (three padding scale
    # columns, a chunk past the row's end), a block of zeros and a block whose
    # scale rounds to zero.
    x = normal(130, 1040, scale=4.0)
    x[3, 32:48] = 0
    x[4, 48:64] = 1e-30
    scale = scalar(x.float().abs().max().item() / NVFP4_RANGE)
    values, scales = nvfp4_quantize(workspace, x, scale, swizzled)
    expected = nvfp4_encode(x, scale)
    torch.cuda.synchronize()
    assert torch.equal(values, expected.values)
    layout = swizzle if swizzled else lambda table: table
    assert torch.equal(scales, layout(expected.scales))


@pytest.mark.parametrize(
    ("dtype", "n", "k", "biased", "row_counts"),
    [
        (torch.bfloat16, 512, 512, True, (1, 130, 300)),
        (torch.float16, 256, 768, False, (77,)),
    ],
)
def test_nvfp4_gemm_is_the_product_of_the_two_encodings(
    workspace, dtype, n, k, biased, row_counts
):
    torch.manual_seed(3)
    weight = normal(n, k, dtype=dtype, scale=0.05)
    scale = scalar(weight.float().abs().max().item() / NVFP4_RANGE)
    encoded = nvfp4_encode(weight, scale)
    bias = normal(n, dtype=dtype) if biased else None

    for rows in row_counts:
        x = normal(rows, k, dtype=dtype)
        x_scale = scalar(x.float().abs().max().item() / NVFP4_RANGE)
        out = nvfp4_gemm(
            workspace,
            x,
            x_scale,
            encoded.values,
            swizzle(encoded.scales),
            scale,
            bias,
        )

        x_decoded = nvfp4_encode(x, x_scale).decoded()
        w_decoded = encoded.decoded()
        alpha = x_scale * scale
        reference = (x_decoded @ w_decoded.T) * alpha
        spread = (x_decoded.abs() @ w_decoded.abs().T) * alpha
        if bias is not None:
            reference = reference + bias.float()
        torch.cuda.synchronize()
        assert_rounded(out, reference, spread, k)


@pytest.mark.parametrize(
    ("dtype", "biased"), [(torch.bfloat16, True), (torch.float16, False)]
)
def test_fp8_gemm_is_the_product_of_the_two_encodings(workspace, dtype, biased):
    torch.manual_seed(4)
    n, k = 384, 1024
    weight = normal(n, k, dtype=dtype, scale=0.05)
    scale = scalar(weight.float().abs().max().item() / FP8_RANGE)
    codes = e4m3(divide(weight.float(), scale))
    bias = normal(n, dtype=dtype) if biased else None

    for rows in (1, 77):
        x = normal(rows, k, dtype=dtype)
        x_scale = scalar(x.float().abs().max().item() / FP8_RANGE)
        out = fp8_gemm(workspace, x, x_scale, codes, scale, bias)

        x_decoded = e4m3(divide(x.float(), x_scale)).float()
        w_decoded = codes.float()
        alpha = x_scale * scale
        reference = (x_decoded @ w_decoded.T) * alpha
        spread = (x_decoded.abs() @ w_decoded.abs().T) * alpha
        if bias is not None:
            reference = reference + bias.float()
        torch.cuda.synchronize()
        assert_rounded(out, reference, spread, k)


@pytest.mark.parametrize(
    ("dtype", "groups", "block_n"),
    [(torch.float32, 1, 1), (torch.bfloat16, 2, 32)],
)
def test_mxfp8_gemm_is_the_product_of_the_block_scaled_encodings(
    workspace, dtype, groups, block_n
):
    torch.manual_seed(5)
    n, k = 256, 256
    weight = e4m3(normal(groups * n, k, dtype=torch.float32, scale=100.0))
    w_exponents = torch.randint(
        120,
        134,
        (groups * n // block_n, k // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    w_decoded = weight.float() * ue8m0(w_exponents, 32, block_n)

    for rows in (1, 77):
        codes = e4m3(normal(rows, groups * k, dtype=torch.float32, scale=100.0))
        a_exponents = torch.randint(
            120, 134, (rows, groups * k // 32), dtype=torch.uint8, device="cuda"
        )
        out = mxfp8_gemm(
            workspace, codes, a_exponents, weight, w_exponents, groups, dtype
        )

        a_decoded = codes.float() * ue8m0(a_exponents, 32)
        for group in range(groups):
            a = a_decoded[:, group * k : (group + 1) * k]
            w = w_decoded[group * n : (group + 1) * n]
            torch.cuda.synchronize()
            assert_rounded(
                out[:, group * n : (group + 1) * n],
                a @ w.T,
                a.abs() @ w.abs().T,
                k,
            )


#: The launches each concurrently captured graph holds, from one thread per
#: graph: as many threads as the engine's warm-up capturers on one device, and
#: enough launches of one shape that a launch reading another capture's
#: per-call operands all but certainly occurs in one of them.
CAPTURERS = 4
CAPTURED_LAUNCHES = 256


def replay_each(graphs, outs):
    """Replays each graph once over outputs filled with NaN, so that every
    value checked afterwards was written by a replay.
    """  # noqa: D205
    for graph, out in zip(graphs, outs, strict=True):
        out.fill_(torch.nan)
        graph.replay()
    torch.cuda.synchronize()


def test_fp8_gemm_graphs_captured_at_once_keep_their_own_scales_and_bias(
    workspace,
):
    torch.manual_seed(8)
    rows, n, k = 77, 384, 1024
    dtype = torch.bfloat16
    # Operand sets of one shape whose magnitudes, and so whose scales and
    # biases, differ tenfold from one set to the next: a product that read
    # another set's scale or bias pointer is off by at least that factor.
    products, outs, references = [], [], []
    for capturer in range(CAPTURERS):
        magnitude = 0.01 * 10.0**capturer
        weight = normal(n, k, dtype=dtype, scale=magnitude)
        scale = scalar(weight.float().abs().max().item() / FP8_RANGE)
        w_codes = e4m3(divide(weight.float(), scale))
        x = normal(rows, k, dtype=dtype, scale=magnitude)
        x_scale = scalar(x.float().abs().max().item() / FP8_RANGE)
        x_codes = fp8_quantize(workspace, x, x_scale)
        bias = normal(n, dtype=dtype, scale=magnitude)

        products.append(
            fp8_product(
                workspace, x_codes, x_scale, w_codes, scale, bias, dtype
            )
        )
        outs.append(
            torch.empty(CAPTURED_LAUNCHES, rows, n, dtype=dtype, device="cuda")
        )
        alpha = x_scale * scale
        references.append(
            (
                (x_codes.float() @ w_codes.float().T) * alpha + bias.float(),
                (x_codes.float().abs() @ w_codes.float().abs().T) * alpha,
            )
        )

    # The shape's first launch runs outside a capture, as the engine's
    # planning makes it.
    for product, out in zip(products, outs, strict=True):
        product(out[0])()
    torch.cuda.synchronize()

    graphs = capture_concurrently(products, outs)
    replay_each(graphs, outs)

    for out, (reference, spread) in zip(outs, references, strict=True):
        assert_rounded(out, reference, spread, k)


@pytest.mark.parametrize("groups", [1, 2])
def test_mxfp8_gemm_graphs_captured_at_once_keep_their_own_scales(
    workspace, groups
):
    torch.manual_seed(7)
    rows, n, k = 77, 256, 256
    dtype = torch.bfloat16
    # Operand sets of one shape whose UE8M0 exponents lie in disjoint ranges
    # of eight, one range apart: a product that read another set's swizzled
    # scales is off by at least a factor of four in every element.
    products, outs, decoded = [], [], []
    for capturer in range(CAPTURERS):
        low = 104 + 9 * capturer
        weight = e4m3(normal(groups * n, k, dtype=torch.float32, scale=100.0))
        w_exponents = torch.randint(
            low,
            low + 8,
            (groups * n, k // 32),
            dtype=torch.uint8,
            device="cuda",
        )
        codes = e4m3(normal(rows, groups * k, dtype=torch.float32, scale=100.0))
        a_exponents = torch.randint(
            low,
            low + 8,
            (rows, groups * k // 32),
            dtype=torch.uint8,
            device="cuda",
        )

        products.append(
            mxfp8_product(
                workspace,
                codes,
                a_exponents,
                weight,
                w_exponents,
                groups,
                dtype,
            )
        )
        outs.append(
            torch.empty(
                CAPTURED_LAUNCHES, rows, groups * n, dtype=dtype, device="cuda"
            )
        )
        decoded.append(
            (
                codes.float() * ue8m0(a_exponents, 32),
                weight.float() * ue8m0(w_exponents, 32),
            )
        )

    # The shape's first launch runs outside a capture, as the engine's
    # planning makes it: it builds the shape's plan and leaves each set's
    # swizzled scales in that set's own scratch.
    for product, out in zip(products, outs, strict=True):
        product(out[0])()
    torch.cuda.synchronize()

    graphs = capture_concurrently(products, outs)
    replay_each(graphs, outs)

    for out, (a_decoded, w_decoded) in zip(outs, decoded, strict=True):
        for group in range(groups):
            a = a_decoded[:, group * k : (group + 1) * k]
            w = w_decoded[group * n : (group + 1) * n]
            assert_rounded(
                out[:, :, group * n : (group + 1) * n],
                a @ w.T,
                a.abs() @ w.abs().T,
                k,
            )


@pytest.mark.parametrize("rows", [5, 40])
def test_dequant_gemm_decodes_nvfp4_weights_in_the_product(workspace, rows):
    torch.manual_seed(5)
    n, k = 200, 320
    weight = normal(n, k, scale=0.05)
    scale = scalar(weight.float().abs().max().item() / NVFP4_RANGE)
    encoded = nvfp4_encode(weight, scale)
    bias = normal(n)
    x = normal(rows, k)

    out = dequant_gemm(
        workspace, x, encoded.values, encoded.scales, scale, (1, 16), bias
    )

    w_decoded = encoded.decoded()
    reference = (x.float() @ w_decoded.T) * scale + bias.float()
    spread = (x.float().abs() @ w_decoded.abs().T) * scale
    torch.cuda.synchronize()
    assert_rounded(out, reference, spread, k)


@pytest.mark.parametrize("rows", [5, 40])
def test_dequant_gemm_decodes_fp8_blocks_in_the_product(workspace, rows):
    torch.manual_seed(6)
    # Blocks of 128 x 128 over extents that end inside a block.
    n, k, block = 200, 320, 128
    codes = e4m3(normal(n, k, dtype=torch.float32, scale=100.0))
    factors = torch.rand(-(-n // block), -(-k // block), device="cuda") * 1e-3
    x = normal(rows, k, dtype=torch.float16)

    out = dequant_gemm(workspace, x, codes, factors, None, (block, block), None)

    expanded = factors.repeat_interleave(block, 0).repeat_interleave(block, 1)
    w_decoded = codes.float() * expanded[:n, :k]
    reference = x.float() @ w_decoded.T
    spread = x.float().abs() @ w_decoded.abs().T
    torch.cuda.synchronize()
    assert_rounded(out, reference, spread, k)


# ---------------------------------------------------------------------------
# The routed experts' sums, as `src/quantized_moe.rs` launches them over the
# routed pipeline of `src/moe.rs`: the sort, the two products and the
# combine.

SORT = {
    "build.py": "moe/sort_build.py",
    "sort.cpp": "moe/sort.cpp",
    "sort_routing.cu": "moe/sort_routing.cu",
    "sort.h": "moe/sort.h",
}
COMBINE = {
    "build.py": "moe/combine_build.py",
    "combine.cpp": "moe/combine.cpp",
    "combine.h": "moe/combine.h",
}
NVFP4_ALPHAS = {"nvfp4_alphas.py": "moe/nvfp4_alphas.py"}
NVFP4_PRODUCTS = {
    product: {
        "build.py": f"moe/nvfp4_{product}_build.py",
        "routed_gemm_build.py": "moe/routed_gemm_build.py",
        "nvfp4_options.py": "moe/nvfp4_options.py",
        f"nvfp4_{product}.cu": f"moe/nvfp4_{product}.cu",
        f"nvfp4_{product}.h": f"moe/nvfp4_{product}.h",
        "routed_gemm.h": "moe/routed_gemm.h",
    }
    for product in ("gate_up", "down")
}
DEQUANT_EXPERTS = {
    "dequant_experts.py": "moe/dequant_experts.py",
    "dequant_tile.py": "linear/dequant/dequant_tile.py",
    "act_and_mul.py": "element/activation/act_and_mul.py",
}

#: The token tiles of the routed NVFP4 products and of the weight-only
#: program, the routed products' tile of weight rows, and their scratch.
TILE_TOKENS = (8, 16, 32, 64, 128)
DEQUANT_TILES = (16, 32)
TILE_COLUMNS = 128
GEMM_WORKSPACE = 65536


def abi_code(dtype: torch.dtype) -> int:
    """An element type's number in a call structure (``hlse_abi.h``)."""
    return {
        torch.uint8: 0,
        torch.float16: 3,
        torch.bfloat16: 4,
        torch.float32: 5,
    }[dtype]


def token_tile(routes: int, held: int, tiles) -> int:
    """``moe::token_tile``: the busiest expert's expected routes."""
    busiest = 1 << (max(routes // held * 13 // 10, 1) - 1).bit_length()
    return next((tile for tile in tiles if tile >= busiest), tiles[-1])


def cluster(tile: int, width: int, hidden: int) -> tuple[int, int]:
    """``moe::cluster``: two along the rows where the extents fill it."""
    clustered = (2 * width) % 256 == 0 and hidden % 256 == 0
    return (2, 1) if tile >= 64 and clustered else (1, 1)


def max_tiles(routes: int, held: int, tile: int) -> int:
    """``moe::max_tiles``: the tiles of the worst routing."""
    if routes <= held:
        return routes
    return (routes + (tile - 1) * held) // tile


@dataclasses.dataclass
class Sorted:
    """The sort's maps (``moe::Sorted``)."""

    rows: int
    tile_to_expert: torch.Tensor
    tile_to_limit: torch.Tensor
    expanded_to_permuted: torch.Tensor
    permuted_to_expanded: torch.Tensor
    permuted_to_token: torch.Tensor
    padded: torch.Tensor
    working: torch.Tensor


def moe_sort(root, ids, weights, live, window, tile) -> Sorted:
    """``moe::sort`` of ``ids`` over the slot window ``(experts, first,
    held)``.
    """  # noqa: D205
    experts, first, held = window
    tokens, top = ids.shape
    tiles = max_tiles(tokens * top, held, tile)
    rows = tiles * tile

    def maps(*shape):
        return torch.empty(*shape, dtype=torch.int32, device="cuda")

    sorted_ = Sorted(
        rows,
        maps(tiles),
        maps(tiles),
        maps(tokens, top),
        maps(rows),
        maps(rows),
        maps(1),
        maps(1),
    )
    module(root, "cuda", SORT, {}, "moe-sort").launch(
        ids,
        weights,
        sorted_.tile_to_expert,
        sorted_.tile_to_limit,
        sorted_.expanded_to_permuted,
        sorted_.permuted_to_expanded,
        sorted_.padded,
        sorted_.working,
        tokens,
        top,
        experts,
        held,
        first,
        tile,
        abi_code(weights.dtype),
        b"",
        live,
        sorted_.permuted_to_token,
    )
    return sorted_


def moe_combine(root, products, expanded_to_permuted, weights, out):
    """``moe::combine``: each token's weighted sum of its routes."""
    tokens, top = weights.shape
    module(root, "cuda", COMBINE, {}, "moe-combine").launch(
        products,
        out,
        expanded_to_permuted,
        weights,
        tokens,
        top,
        out.shape[1],
        products.shape[0],
        abi_code(products.dtype),
        abi_code(weights.dtype),
        abi_code(out.dtype),
        0,
    )


@dataclasses.dataclass
class Routing:
    """A step's routes (``FusedMoe``'s ``ids``, ``weights``, ``live``) over
    the slot window ``experts``, ``first`` and ``held``.
    """  # noqa: D205

    ids: torch.Tensor
    weights: torch.Tensor
    live: torch.Tensor | None
    experts: int
    first: int
    held: int

    @property
    def window(self):
        return self.experts, self.first, self.held

    @property
    def live_rows(self) -> int:
        return self.ids.shape[0] if self.live is None else self.live.item()


def routing(tokens, top, window, live=None) -> Routing:
    """``top`` distinct slots a token with their weights; the first token's
    routes are all other ranks' slots.
    """  # noqa: D205
    experts, first, held = window
    ids = torch.rand(tokens, experts, device="cuda").argsort(dim=1)[:, :top]
    others = [s for s in range(experts) if not first <= s < first + held]
    ids[0] = torch.tensor(others[:top], device="cuda")
    weights = torch.rand(tokens, top, device="cuda").softmax(dim=1)
    count = None
    if live is not None:
        count = torch.tensor([live], dtype=torch.int32, device="cuda")
    return Routing(ids.to(torch.int32), weights, count, *window)


def nvfp4_fused_moe(root, hidden, scales, stacks, route, activation):
    """``nvfp4_fused_moe``'s launches: ``scales`` is ``(hidden_scale,
    gated_scale)``, ``stacks`` the arranged ``(up_gate, up_gate_scales,
    up_gate_scale, down, down_scales, down_scale)``.
    """  # noqa: D205
    hidden_scale, gated_scale = scales
    up_gate, up_gate_scales, up_gate_scale, down, down_scales, down_scale = (
        stacks
    )
    tokens, k = hidden.shape
    held, width = up_gate.shape[0], up_gate.shape[1] // 2
    top = route.ids.shape[1]

    alphas = [
        torch.empty(held, dtype=torch.float32, device="cuda") for _ in range(3)
    ]
    program(
        root,
        NVFP4_ALPHAS,
        "nvfp4_alphas",
        "_nvfp4_alphas_kernel",
        {
            **dict.fromkeys(
                (
                    "hidden_scale_ptr",
                    "gated_scale_ptr",
                    "up_gate_scale_ptr",
                    "down_scale_ptr",
                    "up_ptr",
                    "gate_ptr",
                    "down_ptr",
                ),
                pointer("*fp32"),
            ),
            "held": I32,
            "BLOCK": 256,
            "num_warps": 4,
        },
    ).launch(
        (-(-held // 256), 1, 1),
        hidden_scale,
        gated_scale,
        up_gate_scale,
        down_scale,
        *alphas,
        held,
    )
    up_alpha, gate_alpha, down_alpha = alphas
    x_values, x_scales = nvfp4_quantize(root, hidden, hidden_scale, False)

    tile = token_tile(tokens * top, held, TILE_TOKENS)
    rows_cluster = cluster(tile, width, k)
    sorted_ = moe_sort(
        root, route.ids, route.weights, route.live, route.window, tile
    )
    rows = sorted_.rows

    def product(name, fields):
        fields = {
            "hidden": k,
            "intermediate": width,
            "experts": held,
            "top": top,
            "tile": [tile, TILE_COLUMNS],
            "cluster": list(rows_cluster),
            **fields,
        }
        key = "-".join(
            ["nvfp4", name, str(k), str(width), str(held), str(top)]
            + [str(tile), *map(str, rows_cluster), fields.get("activation", "")]
        )
        return module(root, "cuda", NVFP4_PRODUCTS[name], fields, key)

    tactic = (
        tokens,
        rows,
        k,
        width,
        held,
        top,
        tile,
        TILE_COLUMNS,
        *rows_cluster,
    )
    gated = torch.empty(rows, width // 2, dtype=torch.uint8, device="cuda")
    gated_scales = torch.empty(
        swizzled_extents(rows, width // 16), dtype=torch.uint8, device="cuda"
    )
    workspace = torch.empty(GEMM_WORKSPACE, dtype=torch.uint8, device="cuda")
    product("gate_up", {"activation": activation}).launch(
        x_values,
        x_scales,
        up_gate,
        up_gate_scales,
        up_alpha,
        gate_alpha,
        sorted_.tile_to_expert,
        sorted_.tile_to_limit,
        sorted_.permuted_to_token,
        sorted_.working,
        sorted_.padded,
        gated,
        gated_scales,
        workspace,
        GEMM_WORKSPACE,
        *tactic,
        abi_code(torch.uint8),
    )
    products = torch.empty(rows, k, dtype=torch.bfloat16, device="cuda")
    product("down", {}).launch(
        gated,
        gated_scales,
        down,
        down_scales,
        down_alpha,
        sorted_.tile_to_expert,
        sorted_.tile_to_limit,
        sorted_.working,
        sorted_.padded,
        products,
        workspace,
        GEMM_WORKSPACE,
        *tactic,
        abi_code(torch.bfloat16),
    )
    out = torch.empty(tokens, k, dtype=torch.bfloat16, device="cuda")
    moe_combine(
        root, products, sorted_.expanded_to_permuted, route.weights, out
    )
    return out


def dequant_fused_moe(root, hidden, stacks, blocks, route, activation):
    """``dequant_fused_moe``'s launches: ``stacks`` is ``(up_gate,
    up_gate_scales, up_gate_scale, down, down_scales, down_scale)``, the
    tensor scales ``None`` for FP8 blocks.
    """  # noqa: D205
    up_gate, up_gate_scales, up_gate_scale, down, down_scales, down_scale = (
        stacks
    )
    tokens, k = hidden.shape
    held, width = up_gate.shape[0], up_gate.shape[1] // 2
    top = route.ids.shape[1]
    nvfp4 = up_gate.dtype == torch.uint8

    tile = token_tile(tokens * top, held, DEQUANT_TILES)
    sorted_ = moe_sort(
        root, route.ids, route.weights, route.live, route.window, tile
    )
    rows = sorted_.rows
    block_k, block_rows = (64, 1) if nvfp4 else (blocks[1], blocks[0])

    def launch(x, values, scales, scale, gated, n, depth, out):
        program(
            root,
            DEQUANT_EXPERTS,
            "dequant_experts",
            "_dequant_experts_kernel",
            {
                "x_ptr": pointer(element(x.dtype)),
                "values_ptr": pointer(element(values.dtype)),
                "scales_ptr": pointer("*fp8e4nv" if nvfp4 else "*fp32"),
                "tensor_scales_ptr": pointer("*fp32", False),
                "tile_to_expert_ptr": pointer("*u32"),
                "tile_to_limit_ptr": pointer("*u32"),
                "permuted_to_token_ptr": pointer("*u32"),
                "working_ptr": pointer("*u32"),
                "out_ptr": pointer(element(out.dtype)),
                "width": extent(n),
                "k": extent(depth),
                "held": I32,
                "x_row_stride": extent(x.stride(0)),
                "PACKING": "nvfp4" if nvfp4 else "fp8_blocks",
                "GATED": gated,
                "ACTIVATION": activation,
                "BLOCK_M": tile,
                "BLOCK_N": 64,
                "BLOCK_K": block_k,
                "BLOCK_ROWS": block_rows,
                "num_warps": 4,
                "num_stages": 3,
            },
        ).launch(
            (rows // tile, -(-n // 64), 1),
            x,
            values,
            scales,
            0 if scale is None else scale,
            sorted_.tile_to_expert,
            sorted_.tile_to_limit,
            sorted_.permuted_to_token,
            sorted_.working,
            out,
            n,
            depth,
            held,
            x.stride(0),
        )

    gated = torch.empty(rows, width, dtype=hidden.dtype, device="cuda")
    launch(
        hidden, up_gate, up_gate_scales, up_gate_scale, True, width, k, gated
    )
    products = torch.empty(rows, k, dtype=hidden.dtype, device="cuda")
    launch(gated, down, down_scales, down_scale, False, k, width, products)
    out = torch.empty(tokens, k, dtype=hidden.dtype, device="cuda")
    moe_combine(
        root, products, sorted_.expanded_to_permuted, route.weights, out
    )
    return out


# ---------------------------------------------------------------------------
# The stacks, and the operators' formulas in FP32 with the bound of the
# device's roundings.


def shuffled(rows: int, gated: bool) -> torch.Tensor:
    """Where each row of a matrix of ``rows`` rows lies in
    ``Rows::Shuffled { gated }``: the two halves interleaved when gated, then
    within each block of 32 rows row ``r`` at ``(r mod 4) · 8 + r / 4``.
    """  # noqa: D205
    row = torch.arange(rows, device="cuda")
    half = rows // 2
    if gated:
        row = torch.where(row < half, 2 * row, 2 * (row - half) + 1)
    within = row % 32
    return (row // 32) * 32 + (within % 4) * 8 + within // 4


def arranged(stack: torch.Tensor, gated: bool) -> torch.Tensor:
    """A stack's matrices with their rows in ``Rows::Shuffled { gated }``."""
    out = torch.empty_like(stack)
    out[:, shuffled(stack.shape[1], gated)] = stack
    return out


@dataclasses.dataclass
class Stack:
    """An expert stack: its stored operands and its decoded FP32 matrices
    without the tensor scales, which ``scale`` holds per expert and
    projection (``[projections, held]``, ``None`` for FP8 blocks).
    """  # noqa: D205

    values: torch.Tensor
    scales: torch.Tensor
    scale: torch.Tensor | None
    decoded: torch.Tensor


def nvfp4_stack(weights: torch.Tensor, projections: int) -> Stack:
    """``weights`` ``[held, rows, k]`` encoded as an NVFP4 stack, each of an
    expert's ``projections`` row halves under its own tensor scale, block
    scales row-major.
    """  # noqa: D205
    held, rows, k = weights.shape
    share = rows // projections
    parts = weights.reshape(held, projections, share, k)
    scale = parts.abs().amax(dim=(2, 3)) / NVFP4_RANGE
    encodings = [
        [
            nvfp4_encode(parts[e, p], scale[e, p].reshape(1))
            for p in range(projections)
        ]
        for e in range(held)
    ]

    def stacked(field):
        return torch.stack(
            [torch.cat([field(one) for one in expert]) for expert in encodings]
        )

    return Stack(
        stacked(lambda one: one.values),
        stacked(lambda one: one.scales),
        scale.T.contiguous(),
        stacked(lambda one: one.decoded()),
    )


def fp8_block_stack(held, rows, k, blocks) -> Stack:
    """A stack of E4M3 codes with an F32 factor per block of ``blocks``."""
    codes = e4m3(normal(held, rows, k, dtype=torch.float32, scale=100.0))
    extents = (-(-rows // blocks[0]), -(-k // blocks[1]))
    factors = torch.rand(held, *extents, device="cuda") * 1e-4
    expanded = factors.repeat_interleave(blocks[0], 1).repeat_interleave(
        blocks[1], 2
    )
    return Stack(codes, factors, None, codes.float() * expanded[:, :rows, :k])


def activate(x: torch.Tensor, activation: str) -> torch.Tensor:
    """The gate's activation in FP32."""
    if activation == "silu":
        return torch.nn.functional.silu(x)
    return torch.nn.functional.gelu(x, approximate="tanh")


#: The unit roundoff of FP32, and the relative error the devices' gated rows
#: carry beyond their sums' (the alphas' products, the approximate exponential
#: and reciprocal of the activation, the encoder's reciprocal): sixteen ulps.
UNIT = 2.0**-24
APPROXIMATE = 2.0**-19

#: The largest slope of the gate activations (silu's 1.0998, gelu_tanh's
#: 1.1289).
SLOPE = 1.13


def nvfp4_rounding(y: torch.Tensor, error: torch.Tensor):
    """``y``'s NVFP4 encoding of unit tensor scale, decoded, and the most the
    decoding of any encoding of values within ``error`` of ``y`` differs from
    it: a value at a code's rounding midpoint, or a block whose largest
    magnitude is at a block scale's, may round either way.
    """  # noqa: D205
    rows, width = y.shape
    blocks = y.reshape(rows, width // 16, 16)
    errors = error.reshape(rows, width // 16, 16)
    amax = blocks.abs().amax(dim=-1)
    slack = errors.amax(dim=-1) + amax * 2.0**-22
    six = torch.full_like(amax, 6.0)

    def block_scale(magnitude):
        return e4m3(divide(magnitude, six)).float()[..., None]

    def decoded(values, scale):
        quotient = torch.where(
            scale != 0, divide(values, scale), torch.zeros_like(values)
        )
        return e2m1_value(e2m1(quotient)) * scale

    reference = decoded(blocks, block_scale(amax))
    deviation = torch.zeros_like(reference)
    for magnitude in ((amax - slack).clamp_min(0.0), amax + slack):
        for values in (blocks - errors, blocks + errors):
            candidate = decoded(values, block_scale(magnitude))
            deviation = torch.maximum(deviation, (candidate - reference).abs())
    return reference.reshape(rows, width), deviation.reshape(rows, width)


def routed_reference(x, stacks, alphas, route, activation, dtype, encoded):
    """The routed experts' sum in FP32 and the bound of the device's
    roundings, for the live rows of ``x`` (the rows the first product reads,
    as FP32 values): ``stacks`` is the decoded ``(up_gate, down)`` without
    tensor scales, ``alphas`` the ``(up, gate, down)`` factors of each held
    expert, and the gated rows are NVFP4-encoded (``encoded``) or rounded to
    ``dtype``, the products' and the output's type.

    The bound is half an ulp of ``dtype`` of each rounded value, the FP32
    error of each sum (``2 · terms · 2^-24`` of the sum of its terms'
    magnitudes) and of the gated rows' approximations, carried through the
    second product with the encoding's worst deviation (``nvfp4_rounding``).
    """  # noqa: D205
    up_gate, down = stacks
    tokens, k = x.shape
    held, width = up_gate.shape[0], up_gate.shape[1] // 2
    top = route.ids.shape[1]
    half = torch.finfo(dtype).eps / 2
    out = torch.zeros(tokens, down.shape[1], device="cuda")
    bound = torch.zeros_like(out)
    live = torch.arange(tokens, device="cuda")[:, None] < route.live_rows
    for e in range(held):
        token, k_ = ((route.ids == route.first + e) & live).nonzero(
            as_tuple=True
        )
        if len(token) == 0:
            continue
        rows = x[token]
        up_w, gate_w = up_gate[e, :width], up_gate[e, width:]
        up_alpha, gate_alpha, down_alpha = (alpha[e] for alpha in alphas)
        up = (rows @ up_w.T) * up_alpha
        gate = (rows @ gate_w.T) * gate_alpha
        activated = activate(gate, activation)
        y = activated * up
        error = (
            2
            * k
            * UNIT
            * (
                up_alpha.abs() * (rows.abs() @ up_w.abs().T) * activated.abs()
                + SLOPE
                * gate_alpha.abs()
                * (rows.abs() @ gate_w.abs().T)
                * up.abs()
            )
            + APPROXIMATE * y.abs()
        )
        if encoded:
            y, deviation = nvfp4_rounding(y, error)
        else:
            deviation = y.abs() * half + error

        down_w = down[e]
        product = (y @ down_w.T) * down_alpha
        spread = (y.abs() + deviation) @ down_w.abs().T
        product_bound = (
            down_alpha.abs()
            * (2 * width * UNIT * spread + deviation @ down_w.abs().T)
            + product.abs() * half
        )
        weight = route.weights[token, k_].float()[:, None]
        out.index_add_(0, token, weight * product)
        bound.index_add_(
            0,
            token,
            weight.abs() * product_bound
            + top * UNIT * (weight * product).abs(),
        )
    return out, bound + (out.abs() + bound) * half


def gated_amax(x, up_gate: Stack, hidden_scale, route) -> torch.Tensor:
    """The largest magnitude of the gated rows of the held live routes,
    ``silu(gate · x · s_gate) · (up · x · s_up)``: what a calibration
    measures a gated scale by.
    """  # noqa: D205
    held, width = up_gate.decoded.shape[0], up_gate.decoded.shape[1] // 2
    tokens = x.shape[0]
    live = torch.arange(tokens, device="cuda")[:, None] < route.live_rows
    amax = torch.zeros(1, device="cuda")
    for e in range(held):
        token, _ = ((route.ids == route.first + e) & live).nonzero(
            as_tuple=True
        )
        if len(token) == 0:
            continue
        product = x[token] @ up_gate.decoded[e].T
        up = product[:, :width] * (hidden_scale * up_gate.scale[0, e])
        gate = product[:, width:] * (hidden_scale * up_gate.scale[1, e])
        gated = activate(gate, "silu") * up
        amax = torch.maximum(amax, gated.abs().amax().reshape(1))
    return amax


def assert_within(out, reference, bound, rows):
    """``out``'s first ``rows`` rows lie within ``bound`` of ``reference``."""
    error = (out[:rows].float() - reference[:rows]).abs()
    excess = error - bound[:rows]
    worst = excess.max().item()
    assert worst <= 0, (
        f"{(excess > 0).sum().item()} elements past their bound, the worst "
        f"by {worst} (error {error.max().item()})"
    )


# ---------------------------------------------------------------------------
# The routed experts' tests.

#: A decode step and a prefill step: tokens, routes a token, the live rows
#: (``None`` for every row).
STEPS = {"decode": (6, 4, 4), "prefill": (300, 4, None)}


@pytest.mark.parametrize("step", ["decode", "prefill"])
def test_nvfp4_fused_moe_is_the_routed_sum_of_the_encoded_products(
    workspace, step
):
    torch.manual_seed(7)
    tokens, top, live = STEPS[step]
    # Eight held experts of 128 columns over 256 features, slots 8 .. 16 of
    # 16; the prefill step's tiles of 128 rows run in clusters of two.
    held, width, k, window = 8, 128, 256, (16, 8, 8)
    route = routing(tokens, top, window, live)
    up_gate = nvfp4_stack(normal(held, 2 * width, k, scale=0.05).float(), 2)
    down = nvfp4_stack(normal(held, k, width, scale=0.05).float(), 1)
    hidden = normal(tokens, k)
    hidden_scale = scalar(hidden.float().abs().max().item() / NVFP4_RANGE)
    x = nvfp4_encode(hidden, hidden_scale).decoded()

    # The gated rows' calibrated scale: their largest magnitude over the
    # range.
    gated_scale = gated_amax(x, up_gate, hidden_scale, route) / NVFP4_RANGE
    up_scale, gate_scale = up_gate.scale

    stacks = (
        arranged(up_gate.values, True),
        torch.stack([swizzle(one) for one in arranged(up_gate.scales, True)]),
        up_gate.scale,
        arranged(down.values, False),
        torch.stack([swizzle(one) for one in arranged(down.scales, False)]),
        down.scale[0].contiguous(),
    )
    out = nvfp4_fused_moe(
        workspace, hidden, (hidden_scale, gated_scale), stacks, route, "silu"
    )

    alphas = (
        (hidden_scale * up_scale) / gated_scale,
        hidden_scale * gate_scale,
        gated_scale * down.scale[0],
    )
    reference, bound = routed_reference(
        x,
        (up_gate.decoded, down.decoded),
        alphas,
        route,
        "silu",
        torch.bfloat16,
        True,
    )
    torch.cuda.synchronize()
    assert_within(out, reference, bound, route.live_rows)


#: The multiple the routed products' layouts pad an expert's width to
#: (``Nvfp4FusedMoe::UP_GATE``, ``DOWN``): its gated rows to whole 128-row
#: tiles, its contraction to whole 64-element atoms of block scales.
WIDTH_MULTIPLE = 64


def padded(stack: torch.Tensor, extent: int, axis: int) -> torch.Tensor:
    """``stack`` extended with zeros along ``axis`` to ``extent`` entries:
    ``Padding``'s rows (``axis`` 1) or columns (``axis`` 2) of each matrix.
    """  # noqa: D205
    shape = list(stack.shape)
    shape[axis] = extent
    out = stack.new_zeros(shape)
    out.narrow(axis, 0, stack.shape[axis]).copy_(stack)
    return out


def rank_stacks(up_gate: Stack, down: Stack, columns: range):
    """A tensor-split rank's share ``columns`` of every expert's width, as the
    layer loads it: the arranged ``nvfp4_fused_moe`` stacks, the share's up
    and gate rows ordered and padded to a multiple of 64 rows a half as
    ``Nvfp4FusedMoe::UP_GATE`` and ``DOWN`` arrange them (zero rows after the
    shuffled rows, zero columns after each down row; the block scales' 128x4
    tiles pad them alike), and the share's decoded ``(up_gate, down)``.
    """  # noqa: D205
    width = up_gate.values.shape[1] // 2
    share = slice(columns.start, columns.stop)
    gate = slice(width + columns.start, width + columns.stop)
    whole = -(-len(columns) // WIDTH_MULTIPLE) * WIDTH_MULTIPLE

    def halves(stack):
        return torch.cat((stack[:, share], stack[:, gate]), dim=1)

    codes = slice(columns.start // 2, columns.stop // 2)
    blocks = slice(columns.start // 16, columns.stop // 16)
    stacks = (
        padded(arranged(halves(up_gate.values), True), 2 * whole, 1),
        torch.stack(
            [swizzle(one) for one in arranged(halves(up_gate.scales), True)]
        ),
        up_gate.scale,
        padded(arranged(down.values[:, :, codes], False), whole // 2, 2),
        torch.stack(
            [swizzle(one) for one in arranged(down.scales[:, :, blocks], False)]
        ),
        down.scale[0].contiguous(),
    )
    return stacks, (halves(up_gate.decoded), down.decoded[:, :, share])


@pytest.mark.parametrize("step", ["decode", "prefill"])
def test_nvfp4_fused_moe_of_a_tensor_split_sums_to_the_unsplit_experts(
    workspace, step
):
    torch.manual_seed(9)
    tokens, top, live = STEPS[step]
    # Eight held experts of 640 columns over 256 features split over four
    # ranks of 160 columns (Qwen3.8 Flash Next's experts at a tensor split of
    # four): a share of no multiple of 64, which each rank's layouts pad to
    # 192 columns. Every rank's experts share each expert's tensor scales and
    # the block's two activation scales.
    held, width, k, window, ranks = 8, 640, 256, (16, 8, 8), 4
    route = routing(tokens, top, window, live)
    up_gate = nvfp4_stack(normal(held, 2 * width, k, scale=0.05).float(), 2)
    down = nvfp4_stack(normal(held, k, width, scale=0.05).float(), 1)
    hidden = normal(tokens, k)
    hidden_scale = scalar(hidden.float().abs().max().item() / NVFP4_RANGE)
    x = nvfp4_encode(hidden, hidden_scale).decoded()
    gated_scale = gated_amax(x, up_gate, hidden_scale, route) / NVFP4_RANGE
    up_scale, gate_scale = up_gate.scale
    alphas = (
        (hidden_scale * up_scale) / gated_scale,
        hidden_scale * gate_scale,
        gated_scale * down.scale[0],
    )

    # The ranks' outputs, summed as the tensor group's all-reduce sums them,
    # each within its bound of its share's formula: the sum lies within the
    # bounds' sum of the shares' formulas, which are the unsplit formula's
    # terms up to the order of its FP32 sums, which its own bound covers.
    share = width // ranks
    out = torch.zeros(tokens, k, device="cuda")
    bound = torch.zeros_like(out)
    for rank in range(ranks):
        stacks, decoded = rank_stacks(
            up_gate, down, range(rank * share, (rank + 1) * share)
        )
        scales = (hidden_scale, gated_scale)
        out += nvfp4_fused_moe(
            workspace, hidden, scales, stacks, route, "silu"
        ).float()
        _, rank_bound = routed_reference(
            x, decoded, alphas, route, "silu", torch.bfloat16, True
        )
        bound += rank_bound

    reference, unsplit_bound = routed_reference(
        x,
        (up_gate.decoded, down.decoded),
        alphas,
        route,
        "silu",
        torch.bfloat16,
        True,
    )
    torch.cuda.synchronize()
    assert_within(out, reference, bound + unsplit_bound, route.live_rows)


#: The weight-only stacks: NVFP4 (blocks of 1 x 16) and FP8 scaled by blocks
#: of 128 x 128, the latter in FP16 rows with the tanh GELU.
PACKINGS = {
    "nvfp4": ((1, 16), torch.bfloat16, "silu"),
    "fp8_blocks": ((128, 128), torch.float16, "gelu_tanh"),
}


@pytest.mark.parametrize("step", ["decode", "prefill"])
@pytest.mark.parametrize("packing", ["nvfp4", "fp8_blocks"])
def test_dequant_fused_moe_is_the_routed_sum_of_the_decoded_products(
    workspace, packing, step
):
    torch.manual_seed(8)
    tokens, top, live = STEPS[step]
    blocks, dtype, activation = PACKINGS[packing]
    # Six held experts of 96 columns over 320 features, slots 3 .. 9 of 12:
    # routes to slots on both sides of the window are other ranks'. The FP8
    # blocks straddle the up and the gate rows and end inside the extents.
    held, width, k, window = 6, 96, 320, (12, 3, 6)
    route = routing(tokens, top, window, live)
    if packing == "nvfp4":
        up_gate = nvfp4_stack(normal(held, 2 * width, k, scale=0.05).float(), 2)
        down = nvfp4_stack(normal(held, k, width, scale=0.05).float(), 1)
        tensor_scales = (up_gate.scale, down.scale[0].contiguous())
        alphas = (*up_gate.scale, down.scale[0])
    else:
        up_gate = fp8_block_stack(held, 2 * width, k, blocks)
        down = fp8_block_stack(held, k, width, blocks)
        tensor_scales = (None, None)
        alphas = (torch.ones(held, device="cuda"),) * 3
    hidden = normal(tokens, k, dtype=dtype)

    stacks = (
        up_gate.values,
        up_gate.scales,
        tensor_scales[0],
        down.values,
        down.scales,
        tensor_scales[1],
    )
    out = dequant_fused_moe(
        workspace, hidden, stacks, blocks, route, activation
    )

    reference, bound = routed_reference(
        hidden.float(),
        (up_gate.decoded, down.decoded),
        alphas,
        route,
        activation,
        dtype,
        False,
    )
    torch.cuda.synchronize()
    assert_within(out, reference, bound, route.live_rows)


# ---------------------------------------------------------------------------
# The MXFP4 routed experts (``mxfp4_fused_moe``), as `src/quantized_moe.rs`
# launches them: the tokens' MXFP8 encoding, the sort, trtllm-gen's routed
# first product (MXFP8 activations, MXFP4 weights, the activation and the
# MXFP8 encoding of its rows fused) and second product (BF16 rows), and the
# combine, normalizing each route by its expert's output norm when the block
# states one.

MXFP8_ROWS = {"mxfp8_rows.py": "moe/mxfp8_rows.py"}
COMBINE_NORMED = {"combine_normed.py": "moe/combine_normed.py"}
MXFP4_PRODUCTS = {
    product: {
        "build.py": f"moe/mxfp4_{product}_build.py",
        "routed_gemm_build.py": "moe/routed_gemm_build.py",
        "mxfp4_options.py": "moe/mxfp4_options.py",
        f"mxfp4_{product}.cu": f"moe/mxfp4_{product}.cu",
        f"mxfp4_{product}.h": f"moe/mxfp4_{product}.h",
        "routed_gemm.h": "moe/routed_gemm.h",
    }
    for product in ("up", "down")
}

#: The elements an MX block scale covers, and the blocks one encoding program
#: covers (``MXFP8_BLOCKS``).
MX_BLOCK = 32
MXFP8_BLOCKS = 16


def mxfp8_rows(root, x: torch.Tensor):
    """``encode_mxfp8``: E4M3 codes and row-major UE8M0 scales of ``x``."""
    rows, columns = x.shape
    codes = torch.empty(rows, columns, dtype=torch.uint8, device="cuda")
    scales = torch.empty(
        rows, columns // MX_BLOCK, dtype=torch.uint8, device="cuda"
    )
    program(
        root,
        MXFP8_ROWS,
        "mxfp8_rows",
        "_mxfp8_rows_kernel",
        {
            "x_ptr": pointer(element(x.dtype)),
            "codes_ptr": pointer("*u8"),
            "scales_ptr": pointer("*u8"),
            "rows": I32,
            "columns": I32,
            "x_stride": I32,
            "BLOCKS": MXFP8_BLOCKS,
            "PDL": False,
            "num_warps": 4,
        },
    ).launch(
        (rows, -(-(columns // MX_BLOCK) // MXFP8_BLOCKS), 1),
        x,
        codes,
        scales,
        rows,
        columns,
        x.stride(0),
    )
    return codes, scales


def moe_combine_normed(root, products, maps, norm, eps, tile, out):
    """``combine_normed``: ``maps`` is the sort's ``(expanded_to_permuted,
    weights, tile_to_expert)``, read as the unsigned words the launch states.
    """  # noqa: D205
    expanded, weights, tile_to_expert = maps
    tokens, top = weights.shape
    hidden = out.shape[1]
    block = 1 << (hidden - 1).bit_length()
    program(
        root,
        COMBINE_NORMED,
        "combine_normed",
        "_combine_normed_kernel",
        {
            "products_ptr": pointer("*bf16"),
            "expanded_ptr": pointer("*u32"),
            "weights_ptr": pointer("*fp32"),
            "tile_to_expert_ptr": pointer("*u32"),
            "norm_ptr": pointer("*fp32"),
            "out_ptr": pointer("*bf16"),
            "tokens": I32,
            "eps": F32,
            "TOP": top,
            "HIDDEN": hidden,
            "TILE": tile,
            "BLOCK": block,
            "PDL": False,
            "num_warps": 16 if block >= 4096 else 8,
        },
    ).launch(
        (tokens, 1, 1),
        products,
        expanded,
        weights,
        tile_to_expert,
        norm,
        out,
        tokens,
        eps,
    )


@dataclasses.dataclass
class Mxfp4Pipeline:
    """One ``mxfp4_fused_moe`` launch's output and its intermediates."""

    out: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    tile: int
    sorted_: Sorted
    activated: torch.Tensor
    activated_scales: torch.Tensor
    products: torch.Tensor


def mxfp4_fused_moe(root, hidden, stacks, route, activation, norm=None):
    """``mxfp4_fused_moe``'s launches: ``stacks`` is the arranged ``(up,
    up_scales, down, down_scales)``, ``norm`` ``None`` or ``(weights, eps)``.
    """  # noqa: D205
    up, up_scales, down, down_scales = stacks
    tokens, k = hidden.shape
    held = up.shape[0]
    width = up.shape[1] if activation == "relu2" else up.shape[1] // 2
    top = route.ids.shape[1]

    codes, scales = mxfp8_rows(root, hidden)
    tile = token_tile(tokens * top, held, TILE_TOKENS)
    rows_cluster = cluster(tile, width, k)
    sorted_ = moe_sort(
        root, route.ids, route.weights, route.live, route.window, tile
    )
    rows = sorted_.rows

    def product(name, fields):
        fields = {
            "hidden": k,
            "intermediate": width,
            "experts": held,
            "top": top,
            "tile": [tile, TILE_COLUMNS],
            "cluster": list(rows_cluster),
            **fields,
        }
        key = "-".join(
            ["mxfp4", name, str(k), str(width), str(held), str(top)]
            + [str(tile), *map(str, rows_cluster), fields.get("activation", "")]
        )
        return module(root, "cuda", MXFP4_PRODUCTS[name], fields, key)

    tactic = (
        tokens,
        rows,
        k,
        width,
        held,
        top,
        tile,
        TILE_COLUMNS,
        *rows_cluster,
    )
    # The activated rows' scales in extents that hold either tile layout:
    # the 128x4 tiles' padding covers the 8x4 tiles'.
    activated = torch.empty(rows, width, dtype=torch.uint8, device="cuda")
    activated_scales = torch.zeros(
        swizzled_extents(rows, width // MX_BLOCK),
        dtype=torch.uint8,
        device="cuda",
    )
    workspace = torch.empty(GEMM_WORKSPACE, dtype=torch.uint8, device="cuda")
    product("up", {"activation": activation}).launch(
        codes,
        scales,
        up,
        up_scales,
        sorted_.tile_to_expert,
        sorted_.tile_to_limit,
        sorted_.permuted_to_token,
        sorted_.working,
        sorted_.padded,
        activated,
        activated_scales,
        workspace,
        GEMM_WORKSPACE,
        *tactic,
        abi_code(torch.uint8),
    )
    products = torch.empty(rows, k, dtype=torch.bfloat16, device="cuda")
    product("down", {}).launch(
        activated,
        activated_scales,
        down,
        down_scales,
        sorted_.tile_to_expert,
        sorted_.tile_to_limit,
        sorted_.working,
        sorted_.padded,
        products,
        workspace,
        GEMM_WORKSPACE,
        *tactic,
        abi_code(torch.bfloat16),
    )
    out = torch.empty(tokens, k, dtype=torch.bfloat16, device="cuda")
    if norm is None:
        moe_combine(
            root, products, sorted_.expanded_to_permuted, route.weights, out
        )
    else:
        maps = (
            sorted_.expanded_to_permuted,
            route.weights,
            sorted_.tile_to_expert,
        )
        moe_combine_normed(root, products, maps, *norm, tile, out)
    torch.cuda.synchronize()
    return Mxfp4Pipeline(
        out, codes, scales, tile, sorted_, activated, activated_scales, products
    )


# The MX encodings' formulas.


def ue8m0_round_up(s: torch.Tensor) -> torch.Tensor:
    """The UE8M0 code of ``s`` (nonnegative) rounded up to a power of two:
    ``ceil(log2 s) + 127``, at least 0 (``2^-127``), 0 for zeros.
    """  # noqa: D205
    mantissa, exponent = torch.frexp(s.double())
    power = torch.where(mantissa == 0.5, exponent - 1, exponent)
    code = (power + 127).clamp(min=0, max=254)
    return torch.where(s == 0, torch.zeros_like(code), code)


def mxfp8_encode(x: torch.Tensor):
    """FlashInfer's MXFP8 encoding of the FP32 values of ``x``
    (``cvt_warp_fp16_to_mxfp8``): each block's largest magnitude times ``1 /
    448`` (FP32) rounded up to a power of two is its scale, each element over
    it the nearest E4M3 code; a block of scale code 0 is signed zeros.
    """  # noqa: D205
    rows, columns = x.shape
    blocks = x.float().reshape(rows, columns // MX_BLOCK, MX_BLOCK)
    s = blocks.abs().amax(dim=-1) * torch.tensor(1.0 / FP8_RANGE)
    code = ue8m0_round_up(s)
    scale = torch.pow(2.0, (code - 127).double())[..., None]
    quotient = torch.where(
        code[..., None] > 0, blocks.double() / scale, blocks.double() * 0.0
    )
    codes = e4m3(quotient.float()).view(torch.uint8)
    return codes.reshape(rows, columns), code.to(torch.uint8)


def mx_decoded(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """E4M3 ``codes`` ``[rows, columns]`` under UE8M0 ``scales`` of 32, FP64."""
    factors = torch.pow(2.0, scales.double() - 127.0)
    values = codes.view(torch.float8_e4m3fn).double()
    return values * factors.repeat_interleave(MX_BLOCK, dim=-1)


def mxfp4_decoded(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 ``codes`` (the low nibble first) under UE8M0 ``scales`` of
    32, FP64.
    """  # noqa: D205
    nibbles = torch.stack([codes & 15, codes >> 4], dim=-1).flatten(-2)
    factors = torch.pow(2.0, scales.double() - 127.0)
    return e2m1_value(nibbles).double() * factors.repeat_interleave(
        MX_BLOCK, dim=-1
    )


def tile_scales(stored: torch.Tensor, rows: int, columns: int, tile: int):
    """The ``[rows, columns]`` scales a product reads from ``stored`` in the
    layout of the token tile's cubins: 128x4 tiles for tiles 128 and 256
    (``Tiles::Swizzled``), 8x4 tiles otherwise (``SfLayout::R8c4``: entry
    ``(r, c)`` at ``c % 4 + (c // 4) · 32 + (r % 8) · 4 + (r // 8) · 8 ·
    padded columns``).
    """  # noqa: D205
    padded = -(-columns // 4) * 4
    r = torch.arange(rows, device=stored.device)[:, None]
    c = torch.arange(columns, device=stored.device)[None, :]
    if tile in (128, 256):
        offset = (
            c % 4
            + (c // 4) * 512
            + (r % 32) * 16
            + ((r % 128) // 32) * 4
            + (r // 128) * 128 * padded
        )
    else:
        offset = c % 4 + (c // 4) * 32 + (r % 8) * 4 + (r // 8) * 8 * padded
    return stored.flatten()[offset]


@dataclasses.dataclass
class Mxfp4Stack:
    """An MXFP4 expert stack: its E2M1 codes, UE8M0 scales and FP64 values."""

    codes: torch.Tensor
    scales: torch.Tensor

    @property
    def decoded(self) -> torch.Tensor:
        return mxfp4_decoded(self.codes, self.scales)

    def arranged(self, gated: bool):
        """The codes and scales in ``Mxfp4FusedMoe``'s layouts: rows
        ``Shuffled { gated }``, the scales also ``Swizzled``.
        """  # noqa: D205
        scales = arranged(self.scales, gated)
        return (
            arranged(self.codes, gated),
            torch.stack([swizzle(one) for one in scales]),
        )


def mxfp4_stack(held: int, rows: int, k: int, exponents=(119, 123)):
    """Random E2M1 codes under UE8M0 scales in ``exponents``."""
    codes = torch.randint(0, 256, (held, rows, k // 2), device="cuda")
    scales = torch.randint(
        *exponents, (held, rows, k // MX_BLOCK), device="cuda"
    )
    return Mxfp4Stack(codes.to(torch.uint8), scales.to(torch.uint8))


# The routed sum's reference, stage by stage, each against the formula of
# its stage evaluated in FP64 over the previous stage's device output, and
# end to end against the formulas over exact operands.


def held_routes(route: Routing):
    """Each held expert's live routes: ``(expert, tokens, k)`` per expert."""
    tokens = route.ids.shape[0]
    live = torch.arange(tokens, device="cuda")[:, None] < route.live_rows
    for e in range(route.held):
        token, k = ((route.ids == route.first + e) & live).nonzero(
            as_tuple=True
        )
        yield e, token, k


def first_product(x, up, activation):
    """The activated rows of ``x`` (FP64) through ``up`` and the bound of the
    device's FP32 sums and activation (``2 · terms · 2^-24`` of each sum's
    magnitudes, carried through the activation's slope).
    """  # noqa: D205
    k = x.shape[1]
    pre = x @ up.T
    error = 2 * k * UNIT * (x.abs() @ up.abs().T)
    if activation == "relu2":
        positive = pre.clamp(min=0.0)
        a = positive * positive
        bound = (2 * positive + error) * error + 2 * UNIT * a
        return a, bound
    width = up.shape[0] // 2
    value, gate = pre[:, :width], pre[:, width:]
    value_error, gate_error = error[:, :width], error[:, width:]
    gated = torch.nn.functional.silu(gate)
    a = gated * value
    bound = (
        gated.abs() * value_error
        + SLOPE * gate_error * (value.abs() + value_error)
        + APPROXIMATE * a.abs()
    )
    return a, bound


def mxfp8_bound(a, error, scales):
    """How far the MXFP8 decoding of values within ``error`` of ``a`` under
    block ``scales`` (UE8M0 codes) lies from ``a``: the error, and half an
    E4M3 ulp of the value over its scale (``2^-4`` of it, or ``2^-10`` in
    the subnormal codes).
    """  # noqa: D205
    factor = torch.pow(2.0, scales.double() - 127.0).repeat_interleave(
        MX_BLOCK, dim=-1
    )
    magnitude = a.abs() + error
    return error + torch.maximum(magnitude * 2.0**-4, factor * 2.0**-10)


def check_mxfp4_pipeline(pipeline, hidden, stacks, route, activation, norm):
    """Holds each stage of ``pipeline`` to its formula, and the output to the
    formulas end to end; returns the measured errors and their bounds.

    ``stacks`` are the decoded ``(up, down)`` in the checkpoint's row order.
    """  # noqa: D205
    up, down = stacks
    tokens, k = hidden.shape
    top = route.ids.shape[1]
    width = down.shape[2]
    tile = pipeline.tile
    sorted_ = pipeline.sorted_
    half = 2.0**-8
    report = {}

    # The encoder writes FlashInfer's bytes.
    codes, scales = mxfp8_encode(hidden)
    assert torch.equal(pipeline.codes, codes)
    assert torch.equal(pipeline.scales, scales)
    x = mx_decoded(codes, scales)

    # The activated rows, their scales read in the layout of the tile's
    # cubins.
    stored_scales = tile_scales(
        pipeline.activated_scales, sorted_.rows, width // MX_BLOCK, tile
    )
    activated = mx_decoded(pipeline.activated, stored_scales)
    # Each route's product row: the device's, and the exact one with the
    # bound of its distance from the device's.
    routes = torch.zeros(tokens, top, k, dtype=torch.float64, device="cuda")
    exact_routes = torch.zeros_like(routes)
    exact_route_bound = torch.zeros_like(routes)
    worst = {"activated": 0.0, "products": 0.0}
    mismatched_scales = zero_blocks = 0
    for e, token, k_ in held_routes(route):
        if len(token) == 0:
            continue
        # The sort gave each held live route a row of its token, in a tile of
        # its expert.
        rows = sorted_.expanded_to_permuted[token, k_].long()
        assert (rows >= 0).all()
        assert torch.equal(sorted_.permuted_to_token[rows].long(), token)
        assert (sorted_.tile_to_expert[rows // tile] == e).all()

        # The first product: the activated rows within the encoding's
        # rounding at the scales the device chose, each scale the rule's for
        # some value within the sums' error of the block's largest magnitude.
        # A block the product encodes as zeros (relu2's negative sums) takes
        # the library's scale 1 (code 127) where the rule's is code 0; its
        # values are zeros either way.
        a, a_error = first_product(x[token], up[e], activation)
        device_scales = stored_scales[rows]
        blocks = a.reshape(len(token), -1, MX_BLOCK)
        blocks_error = a_error.reshape(len(token), -1, MX_BLOCK)
        largest = blocks.abs().amax(dim=-1)
        slack = blocks_error.amax(dim=-1)
        low = ue8m0_round_up(
            ((largest - slack).clamp(min=0) / FP8_RANGE).float()
        )
        high = ue8m0_round_up(((largest + slack) / FP8_RANGE).float())
        zeros = (activated[rows].reshape(len(token), -1, MX_BLOCK) == 0).all(
            dim=-1
        )
        zero_scales = torch.where(
            low == 0, torch.full_like(low, 127), torch.zeros_like(low)
        )
        outside = (device_scales < low) | (device_scales > high)
        outside &= ~(zeros & (device_scales == zero_scales))
        mismatched_scales += int(outside.sum().item())
        zero_blocks += int((zeros & (device_scales == 127)).sum().item())
        bound = mxfp8_bound(a, a_error, device_scales)
        error = (activated[rows] - a).abs()
        worst["activated"] = max(
            worst["activated"], (error / bound).max().item()
        )

        # The second product over the device's activated rows: one rounding
        # of an FP32 sum into BF16.
        y = activated[rows]
        product = y @ down[e].T
        spread = y.abs() @ down[e].abs().T
        product_bound = 2 * width * UNIT * spread
        product_bound = product_bound + (product.abs() + product_bound) * half
        error = (pipeline.products[rows].double() - product).abs()
        worst["products"] = max(
            worst["products"], (error / product_bound).max().item()
        )

        # End to end: the same products over exact operands, with the
        # activated rows encoded by the rule (both encodings within their
        # rounding of the exact rows).
        exact_codes, exact_scales = mxfp8_encode(a.float())
        exact_y = mx_decoded(exact_codes, exact_scales)
        deviation = bound + mxfp8_bound(a, a_error, exact_scales)
        routes[token, k_] = pipeline.products[rows].double()
        exact_routes[token, k_] = exact_y @ down[e].T
        exact_route_bound[token, k_] = (
            product_bound + deviation @ down[e].abs().T
        )
    report["activated_error_over_bound"] = worst["activated"]
    report["products_error_over_bound"] = worst["products"]
    report["scales_outside_rule"] = mismatched_scales
    report["zero_blocks_of_scale_1"] = zero_blocks
    assert mismatched_scales == 0, (
        f"{mismatched_scales} scales outside the rule"
    )
    assert worst["activated"] <= 1.0, worst
    assert worst["products"] <= 1.0, worst

    # The combine over the device's products, and end to end over the exact
    # routes.
    weights = route.weights.double()
    held = torch.zeros(tokens, top, dtype=torch.bool, device="cuda")
    for _, token, k_ in held_routes(route):
        held[token, k_] = True
    weights = weights * held
    expert = (route.ids.long() - route.first).clamp(0, route.held - 1)
    for name, xs, deviation in (
        ("combine", routes, torch.zeros_like(routes)),
        ("end_to_end", exact_routes, exact_route_bound),
    ):
        if norm is None:
            terms = weights[..., None] * xs
            spread = (weights[..., None].abs() * (xs.abs() + deviation)).sum(1)
            reference = terms.sum(dim=1)
            bound = (weights[..., None].abs() * deviation).sum(1)
            bound = bound + top * UNIT * spread
        else:
            gains, eps = norm
            g = gains.double()[expert]
            r = torch.sqrt((xs * xs).mean(dim=-1, keepdim=True) + eps)
            normalized = xs / r * g
            # The norm of values within ``deviation``: its root moves by at
            # most the deviation's root mean square.
            moved = torch.sqrt(
                (deviation * deviation).mean(dim=-1, keepdim=True)
            )
            lower = (r - moved).clamp(min=torch.finfo(torch.float64).tiny)
            norm_deviation = g.abs() * (
                deviation / r + (xs.abs() + deviation) * moved / (r * lower)
            )
            relative = k * UNIT / 2 + 2.0**-22 + 2 * UNIT
            route_error = norm_deviation + normalized.abs() * (relative + half)
            route_error = route_error * (1 + 2 * half)
            reference = (weights[..., None] * normalized).sum(dim=1)
            spread = (
                weights[..., None].abs() * (normalized.abs() + route_error)
            ).sum(1)
            bound = (weights[..., None].abs() * route_error).sum(1)
            bound = bound + top * UNIT * spread
        bound = bound + (reference.abs() + bound) * half
        live = route.live_rows
        error = (pipeline.out[:live].double() - reference[:live]).abs()
        ratio = (error / bound[:live]).nan_to_num(0.0).max().item()
        report[f"{name}_error_over_bound"] = ratio
        report[f"{name}_max_error"] = error.max().item()
        report[f"{name}_max_reference"] = reference[:live].abs().max().item()
        assert ratio <= 1.0, (name, report)
    return report


#: The routed blocks: the experts' activation and whether they normalize
#: their outputs (Ergo's relu2 experts with their output norm; relu2 summed
#: as they are; a gated silu block).
MXFP4_BLOCKS = {
    "relu2_normed": ("relu2", True),
    "relu2": ("relu2", False),
    "silu": ("silu", False),
}


@pytest.mark.parametrize("step", ["decode", "prefill"])
@pytest.mark.parametrize("block", list(MXFP4_BLOCKS))
def test_mxfp4_fused_moe_is_the_routed_sum_of_the_mx_products(
    workspace, block, step
):
    torch.manual_seed(9)
    tokens, top, live = STEPS[step]
    activation, normed = MXFP4_BLOCKS[block]
    gated = activation == "silu"
    # Eight held experts of 256 columns over 512 features, slots 8 .. 16 of
    # 16: the decode step's tiles of 8 rows read the activated rows' scales
    # in 8x4 tiles, the prefill step's tiles of 128 rows in 128x4 tiles and
    # run in clusters of two.
    held, width, k, window = 8, 256, 512, (16, 8, 8)
    route = routing(tokens, top, window, live)
    up = mxfp4_stack(held, (2 if gated else 1) * width, k)
    down = mxfp4_stack(held, k, width)
    hidden = normal(tokens, k)
    norm = None
    if normed:
        gains = torch.rand(held, k, device="cuda") + 0.5
        norm = (gains, 1e-12)

    stacks = (*up.arranged(gated), *down.arranged(False))
    pipeline = mxfp4_fused_moe(
        workspace, hidden, stacks, route, activation, norm
    )

    check_mxfp4_pipeline(
        pipeline, hidden, (up.decoded, down.decoded), route, activation, norm
    )
