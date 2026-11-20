"""The quantized products' kernels of ``builtin-kernels`` on a GPU.

The operators are ``layers::ops::quantized``'s: ``dynamic_scale``,
``fp8_quantize``, ``nvfp4_quantize``, ``nvfp4_gemm``, ``fp8_gemm`` and
``dequant_gemm``, each scale the ``[1]`` F32 multiplier that decodes an
encoding (``value = code · block scale · scale``). These tests compile the
programs the package's launches compile (``src/quantized.rs``), with the same
constants and through the compile environment's own drivers, launch them as
the launches do, and compare with the operators' formulas evaluated in FP32:
an encoder's bytes exactly, a measured scale exactly, a product to the one
rounding of its FP32 result into the output's type.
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

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
compile_triton = pytest.importorskip("uniserve_compile.triton")
request_module = pytest.importorskip("uniserve_compile.request")
toolchain_module = pytest.importorskip("uniserve_compile.toolchain")

from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler.compiler import ASTSource  # noqa: E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 0),
        reason="requires a data-center Blackwell GPU (sm_100a)",
    ),
]

#: The package's kernel sources, by their paths in its ``kernels`` directory.
KERNELS = (
    pathlib.Path(__file__).resolve().parents[2]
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

#: The constants' launch types, as ``uniserve::compute::Value::Type`` states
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
    at the path the source names it by (``uniserve::kernel_file!``).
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

    The job is the compile cache's: ``python -m uniserve_compile compile`` in
    the source's workspace, the request on its standard input. The module is
    the ``module.so`` it writes, launched through its ``uniserve_launch``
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
            "toolchain": dataclasses.asdict(toolchain_module.describe()),
        }
        environment = {**os.environ, "MAX_JOBS": str(JOBS)}
        done = subprocess.run(
            [sys.executable, "-m", "uniserve_compile", "compile"],
            input=json.dumps(request),
            cwd=package,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-8000:]

        metadata = json.loads((output / "metadata.json").read_text())
        types = {"i64": ctypes.c_int64, "fp32": ctypes.c_float}
        fields_ = [
            (name, ctypes.c_uint64 if kind_.startswith("*") else types[kind_])
            for name, kind_ in metadata["signature"].items()
        ]
        fields_.append(("error", ctypes.c_char * metadata["error_bytes"]))
        self.call = type("Call", (ctypes.Structure,), {"_fields_": fields_})
        self.library = ctypes.CDLL(str(output / "module.so"))
        self.library.uniserve_launch.restype = ctypes.c_int32
        self.library.uniserve_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]

    def launch(self, *arguments):
        """Launch with the call's fields in order: a tensor is its address,
        ``None`` a null pointer.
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
        status = self.library.uniserve_launch(ctypes.byref(call), stream)
        assert status == 0, call.error.decode()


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
    "nvfp4_gemm.patch": "linear/nvfp4/nvfp4_gemm.patch",
    "entry.cpp": "linear/nvfp4/entry.cpp",
    "nvfp4_gemm.h": "linear/nvfp4/nvfp4_gemm.h",
}
GEMM = {
    "build.py": "linear/gemm/build.py",
    "gemm.cpp": "linear/gemm/gemm.cpp",
    "gemm.h": "linear/gemm/gemm.h",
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


def nvfp4_quantize(root, x: torch.Tensor, scale: torch.Tensor):
    rows, columns = x.shape
    chunk = min(1 << (columns - 1).bit_length(), 1024)
    padded = swizzled_extents(rows, columns // 16)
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
    rows, k = x.shape
    n = weight.shape[0]
    output = {torch.bfloat16: "CUDA_R_16BF", torch.float16: "CUDA_R_16F"}[
        x.dtype
    ]
    product = module(
        root,
        "cuda",
        GEMM,
        {
            "UNISERVE_INPUT_TYPE": "CUDA_R_8F_E4M3",
            "UNISERVE_WEIGHT_TYPE": "CUDA_R_8F_E4M3",
            "UNISERVE_ACCUMULATE_TYPE": "CUBLAS_COMPUTE_32F",
            "UNISERVE_OUTPUT_TYPE": output,
            "UNISERVE_KXN": False,
            "UNISERVE_BIAS": bias is not None,
        },
        f"fp8-gemm-{output}-{int(bias is not None)}",
    )
    codes = fp8_quantize(root, x, x_scale)
    out = torch.empty(rows, n, dtype=x.dtype, device="cuda")
    product.launch(
        out, codes, weight, bias, scale, x_scale, rows, n, k, k, k, n, 1.0
    )
    return out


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


def test_nvfp4_quantize_writes_the_formulas_bytes_and_swizzle(workspace):
    torch.manual_seed(2)
    # Rows past one 128-row tile, 65 blocks a row (three padding scale
    # columns, a chunk past the row's end), a block of zeros and a block whose
    # scale rounds to zero.
    x = normal(130, 1040, scale=4.0)
    x[3, 32:48] = 0
    x[4, 48:64] = 1e-30
    scale = scalar(x.float().abs().max().item() / NVFP4_RANGE)
    values, scales = nvfp4_quantize(workspace, x, scale)
    expected = nvfp4_encode(x, scale)
    torch.cuda.synchronize()
    assert torch.equal(values, expected.values)
    assert torch.equal(scales, swizzle(expected.scales))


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
