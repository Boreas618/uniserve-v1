"""Blackwell trtllm-gen FMHA tests for unit-scale FP8 E4M3 KV caches.

Compiles ``packages/kernels/builtin-kernels/kernels/attention/trtllm`` for
``(Q=BF16, KV=E4M3, O=BF16)`` decode (both causal and sliding-window), writes
keys and values through ``kv_write`` with ``UNIT_FP8=True`` into an
arena-strided paged pool, and checks ``hlse_launch`` against exact FP32
attention over the dequantized FP8 cache for single-token decode and 9-token
speculative verification.
"""

from __future__ import annotations

import ctypes
import dataclasses
import importlib.util
import json
import math
import os
import pathlib
import subprocess
import sys
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 0),
        reason="trtllm-gen FMHA requires a data-center Blackwell GPU (sm_100a)",
    ),
]

REPO = pathlib.Path(__file__).resolve().parents[4]
ATTENTION_DIR = (
    REPO / "packages" / "kernels" / "builtin-kernels" / "kernels" / "attention"
)
TRTLLM_DIR = ATTENTION_DIR / "trtllm"

HLSE_DTYPE_BF16 = 4
HLSE_DTYPE_F8E4M3 = 6
HLSE_PHASE_DECODE = 1
NO_PAGE = 0xFFFFFFFF


class _LoadCall(ctypes.Structure):
    _fields_ = (("directory", ctypes.c_char_p), ("error", ctypes.c_char * 512))


def _field_type(kind: str):
    if kind.startswith("*"):
        return ctypes.c_uint64
    if kind.startswith("char["):
        return ctypes.c_char * int(kind[len("char[") : -1])
    return {
        "i64": ctypes.c_int64,
        "fp32": ctypes.c_float,
        "fp64": ctypes.c_double,
    }[kind]


def _compile_trtllm_module(
    root: pathlib.Path,
    cache: pathlib.Path,
    fields: dict[str, object],
    key: str,
):
    from hlse_compile import request as request_module
    from hlse_compile import toolchain as toolchain_module

    package = root / key / "package"
    output = root / key / "module"
    package.mkdir(parents=True, exist_ok=True)
    for name in ("build.py", "entry.cu", "paged_attention.h"):
        (package / name).write_bytes((TRTLLM_DIR / name).read_bytes())

    major, minor = torch.cuda.get_device_capability(0)
    target = request_module.Target.named(f"sm_{major}{minor}a")
    request = {
        "kind": "cuda",
        "key": key,
        "module": "build",
        "kernel": None,
        "fields": fields,
        "package": str(package),
        "output": str(output),
        "target": dataclasses.asdict(target),
        "jobs": 8,
        "cache": str(cache),
        "misses": str(root / key / "misses"),
        "toolchain": dataclasses.asdict(toolchain_module.describe()),
    }
    env = {**os.environ, "MAX_JOBS": "8"}
    provisioned: set[str] = set()
    while True:
        pathlib.Path(request["misses"]).write_text("")
        done = subprocess.run(
            [sys.executable, "-m", "hlse_compile", "compile"],
            input=json.dumps(request),
            cwd=package,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        misses = {
            line
            for line in pathlib.Path(request["misses"]).read_text().splitlines()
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
                env=env,
                check=True,
            )
        provisioned |= misses
    assert done.returncode == 0, done.stderr[-8000:]

    metadata = json.loads((output / "metadata.json").read_text())
    call_fields = [
        (name, _field_type(kind))
        for name, kind in metadata["signature"].items()
    ]
    if metadata["error_bytes"]:
        call_fields.append(("error", ctypes.c_char * metadata["error_bytes"]))
    call_type = type(
        "PagedAttentionCall", (ctypes.Structure,), {"_fields_": call_fields}
    )

    lib = ctypes.CDLL(
        str(output / "module.so"), mode=os.RTLD_LAZY | os.RTLD_LOCAL
    )
    loaded = _LoadCall(str(output).encode())
    status = lib.hlse_load(ctypes.byref(loaded), None)
    assert status == 0, loaded.error.decode()
    lib.hlse_launch.restype = ctypes.c_int32
    lib.hlse_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return lib, call_type


@pytest.fixture(scope="module")
def kv_write_mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "kv_write", ATTENTION_DIR / "kv_write.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def trtllm_modules(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("trtllm_fp8")
    cache = pathlib.Path(
        os.environ.get("HLSE_TEST_PIN_CACHE", "/root/.cache/hlse/sources")
    )
    cache.mkdir(parents=True, exist_ok=True)
    causal = _compile_trtllm_module(
        root,
        cache,
        {
            "phase": "decode",
            "dtype": "bf16",
            "kv_dtype": "f8e4m3",
            "head_dim": 128,
            "page": 64,
            "causal": True,
            "windowed": False,
        },
        "bf16q_fp8kv_h128_p64_causal",
    )
    windowed = _compile_trtllm_module(
        root,
        cache,
        {
            "phase": "decode",
            "dtype": "bf16",
            "kv_dtype": "f8e4m3",
            "head_dim": 128,
            "page": 64,
            "causal": True,
            "windowed": True,
        },
        "bf16q_fp8kv_h128_p64_windowed",
    )
    return {"causal": causal, "windowed": windowed}


def _reference_attention(
    query: torch.Tensor,
    keys_fp8: list[torch.Tensor],
    values_fp8: list[torch.Tensor],
    span: int,
    scale: float,
    window: int,
) -> torch.Tensor:
    batch = len(keys_fp8)
    q_heads = query.shape[1]
    kv_heads = keys_fp8[0].shape[1]
    group = q_heads // kv_heads
    out = torch.zeros_like(query, dtype=torch.float32)
    for b in range(batch):
        k = keys_fp8[b].float()
        v = values_fp8[b].float()
        kv_len = k.shape[0]
        for qi in range(span):
            q_pos = kv_len - span + qi
            lo = 0 if window == 0 else max(0, q_pos - window + 1)
            hi = q_pos + 1
            for h in range(q_heads):
                kvh = h // group
                scores = (
                    query[b * span + qi, h].float() @ k[lo:hi, kvh].T
                ) * scale
                probs = torch.softmax(scores, dim=-1)
                out[b * span + qi, h] = probs @ v[lo:hi, kvh]
    return out.to(torch.bfloat16)


@pytest.mark.parametrize(
    ("batch", "span", "q_heads", "kv_heads", "window", "seq_lens"),
    [
        # Ergo TEP8 global causal single-token decode across multiple pages.
        (4, 1, 8, 1, 0, [65, 193, 512, 1089]),
        # Ergo TEP8 global causal 9-token speculative verification.
        (4, 9, 8, 1, 0, [73, 256, 600, 1100]),
        # Ergo TEP8 sliding-window (512) 9-token speculative verification.
        (4, 9, 8, 1, 512, [64, 512, 700, 1200]),
        # Ergo TEP8 BS=16 9-token verification (both global and windowed).
        (16, 9, 8, 1, 0, [128 + 37 * i for i in range(16)]),
        (16, 9, 8, 1, 512, [128 + 73 * i for i in range(16)]),
        # Ergo TP1 head layout (64 Q heads, 8 KV heads) 9-token verification.
        (2, 9, 64, 8, 512, [100, 650]),
    ],
)
def test_trtllm_bf16q_unit_fp8kv_matches_reference(
    kv_write_mod: ModuleType,
    trtllm_modules,
    batch: int,
    span: int,
    q_heads: int,
    kv_heads: int,
    window: int,
    seq_lens: list[int],
) -> None:
    page = 64
    head_dim = 128
    scale = 1.0 / math.sqrt(head_dim)
    gen = torch.Generator(device="cuda").manual_seed(
        101 + batch + span + window
    )

    # Arena-strided layout: each physical page holds K then V contiguously.
    max_seq = max(seq_lens)
    max_pages = math.ceil(max_seq / page) + 1  # extra NO_PAGE padding slot
    total_pages = sum(math.ceil(s / page) for s in seq_lens) + 4
    part = page * kv_heads * head_dim
    arena = torch.zeros(
        total_pages * 2 * part, dtype=torch.uint8, device="cuda"
    )
    typed = arena.view(torch.float8_e4m3fn)
    keys_cache = typed.as_strided(
        (total_pages, page, kv_heads, head_dim),
        (2 * part, kv_heads * head_dim, head_dim, 1),
        0,
    )
    vals_cache = typed.as_strided(
        (total_pages, page, kv_heads, head_dim),
        (2 * part, kv_heads * head_dim, head_dim, 1),
        part,
    )
    key_flags = torch.zeros(total_pages, dtype=torch.uint8, device="cuda")
    val_flags = torch.zeros(total_pages, dtype=torch.uint8, device="cuda")
    key_scales = torch.zeros(total_pages, dtype=torch.float32, device="cuda")
    val_scales = torch.zeros(total_pages, dtype=torch.float32, device="cuda")

    perm = torch.randperm(
        total_pages, generator=torch.Generator().manual_seed(7)
    ).tolist()
    cursor = 0
    table_rows = []
    all_k_list, all_v_list, all_slots = [], [], []
    keys_fp8_ref, vals_fp8_ref = [], []
    for s in seq_lens:
        n_pages = math.ceil(s / page)
        assigned = perm[cursor : cursor + n_pages]
        cursor += n_pages
        table_rows.append(assigned + [NO_PAGE] * (max_pages - n_pages))
        k_seq = (
            torch.randn(s, kv_heads, head_dim, device="cuda", generator=gen)
            * 1.5
        ).to(torch.bfloat16)
        v_seq = (
            torch.randn(s, kv_heads, head_dim, device="cuda", generator=gen)
            * 1.5
        ).to(torch.bfloat16)
        all_k_list.append(k_seq)
        all_v_list.append(v_seq)
        keys_fp8_ref.append(
            k_seq.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        )
        vals_fp8_ref.append(
            v_seq.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        )
        for pos in range(s):
            all_slots.append(assigned[pos // page] * page + (pos % page))

    all_k = torch.cat(all_k_list, dim=0)
    all_v = torch.cat(all_v_list, dim=0)
    slots_t = torch.tensor(all_slots, dtype=torch.int64, device="cuda")
    tile = 128
    kv_write_mod._kv_write_kernel[
        (all_k.shape[0], math.ceil(kv_heads * head_dim / tile), 1)
    ](
        all_k,
        all_v,
        keys_cache,
        vals_cache,
        slots_t,
        key_flags,
        val_flags,
        key_scales,
        val_scales,
        all_k.shape[0],
        all_k.stride(0),
        all_v.stride(0),
        page,
        total_pages,
        keys_cache.stride(0),
        kv_heads,
        head_dim,
        TILE=tile,
        PDL=True,
        UNIT_FP8=True,
    )

    tokens = batch * span
    query = (
        torch.randn(tokens, q_heads, head_dim, device="cuda", generator=gen)
        * 0.5
    ).to(torch.bfloat16)
    out = torch.empty_like(query)
    workspace = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    state = torch.zeros(1024 * 1024, dtype=torch.uint8, device="cuda")
    page_table = (
        torch.tensor(table_rows, dtype=torch.int64, device="cuda")
        .to(torch.uint32)
        .view(torch.int32)
    )
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")

    lib, call_type = trtllm_modules["windowed" if window > 0 else "causal"]
    call = call_type(
        out.data_ptr(),
        query.data_ptr(),
        keys_cache.data_ptr(),
        vals_cache.data_ptr(),
        0,
        0,
        workspace.data_ptr(),
        state.data_ptr(),
        page_table.data_ptr(),
        seq_lens_t.data_ptr(),
        0,
        batch,
        tokens,
        span,
        max_pages * page,
        total_pages,
        page,
        q_heads,
        kv_heads,
        head_dim,
        query.stride(0),
        query.stride(1),
        keys_cache.stride(0),
        keys_cache.stride(1),
        keys_cache.stride(2),
        out.stride(0),
        out.stride(1),
        scale,
        window - 1 if window > 0 else -1,
        1,
        workspace.numel(),
        state.numel(),
        HLSE_DTYPE_BF16,
        HLSE_DTYPE_F8E4M3,
        HLSE_DTYPE_BF16,
        HLSE_PHASE_DECODE,
    )
    stream = torch.cuda.current_stream().cuda_stream
    status = lib.hlse_launch(ctypes.byref(call), stream)
    assert status == 0, call.error.decode()
    torch.cuda.synchronize()

    ref = _reference_attention(
        query, keys_fp8_ref, vals_fp8_ref, span, scale, window
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=2.5e-2, rtol=2.5e-2)
