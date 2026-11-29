"""Fused cluster MoE routing (``topk_sort.cu``) and overlapped shared expert.

Tests bit-exact equivalence of the 8-CTA cluster ``topk_sort`` kernels across
Qwen3.6's real decode/verify shapes (``E=256, top=8, M in {32, 64, 128, 256}``,
plus unaligned strides, partial live rows, EP local slices, expert load
counters, and tied/NaN scores) against the reference ``topk_softmax`` +
``sort_routing`` pipeline, and verifies ``shared_overlap.cu``'s 8-warp 64x64
coalesced-epilogue kernel against its 32x32 counterpart and FP32 reference.
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

ROOT = Path(__file__).resolve().parents[2]
MOE_DIR = ROOT / "packages" / "kernels" / "builtin-kernels" / "kernels" / "moe"
ABI_INC = (
    ROOT
    / "backends"
    / "compile"
    / "python"
    / "kernels"
    / "src"
    / "evoserve_kernels"
    / "include"
)

EXPERTS = 256
TOP = 8
HIDDEN = 2048
SHARED_K = 128
FUSED_STRIDE = 520


def _checked(result):
    from cuda.bindings import driver

    err = result[0] if isinstance(result, tuple) else result
    assert err == driver.CUresult.CUDA_SUCCESS, f"CUDA driver error {err}"
    return (
        result[1]
        if isinstance(result, tuple) and len(result) == 2
        else result[1:]
    )


class _SortCall(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.c_void_p),
        ("scales", ctypes.c_void_p),
        ("tile_to_expert", ctypes.c_void_p),
        ("tile_to_limit", ctypes.c_void_p),
        ("expanded_to_permuted", ctypes.c_void_p),
        ("permuted_to_expanded", ctypes.c_void_p),
        ("total_padded_tokens", ctypes.c_void_p),
        ("num_non_exiting_tiles", ctypes.c_void_p),
        ("tokens", ctypes.c_int64),
        ("top", ctypes.c_int64),
        ("experts", ctypes.c_int64),
        ("local_experts", ctypes.c_int64),
        ("local_offset", ctypes.c_int64),
        ("tile_tokens", ctypes.c_int64),
        ("scales_dtype", ctypes.c_int64),
        ("error", ctypes.c_char * 512),
        ("live_tokens", ctypes.c_void_p),
        ("permuted_to_token", ctypes.c_void_p),
    ]


@pytest.fixture(scope="module")
def moe_modules(tmp_path_factory):
    """Compile and load topk_sort, topk_softmax, sort, and shared_overlap."""
    from cuda.bindings import driver
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, "CUDA toolkit required"
    major, minor = torch.cuda.get_device_capability()
    if major < 9:
        pytest.skip("8-CTA cluster topk_sort requires sm_90+")
    arch = f"sm_{major}{minor}a"
    nvcc = str(Path(CUDA_HOME) / "bin" / "nvcc")
    work = tmp_path_factory.mktemp("moe_routing")

    def build_cubin(src: Path, tag: str, defs: dict[str, int] | None = None):
        out = work / f"{tag}.cubin"
        cmd = [nvcc, "-cubin", f"-arch={arch}", "-O3", "-std=c++20"]
        for k, v in (defs or {}).items():
            cmd.append(f"-D{k}={v}")
        cmd += [str(src), "-o", str(out)]
        subprocess.run(cmd, check=True)
        return _checked(driver.cuModuleLoadData(out.read_bytes()))

    torch.zeros(1, device="cuda")
    mod_ts = build_cubin(MOE_DIR / "topk_sort.cu", "topk_sort")
    mod_tk = build_cubin(
        MOE_DIR / "topk_softmax.cu",
        "topk_softmax",
        {"EVOSERVE_EXPERTS": EXPERTS, "EVOSERVE_TOP": TOP, "EVOSERVE_WARPS": 4},
    )
    mod_sh = build_cubin(MOE_DIR / "shared_overlap.cu", "shared_overlap")

    so_sort = work / "sort.so"
    subprocess.run(
        [
            nvcc,
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-O3",
            "-std=c++20",
            f"-arch={arch}",
            f"-I{MOE_DIR}",
            f"-I{ABI_INC}",
            str(MOE_DIR / "sort.cpp"),
            str(MOE_DIR / "sort_routing.cu"),
            "-o",
            str(so_sort),
        ],
        check=True,
    )
    lib_sort = ctypes.CDLL(str(so_sort))
    lib_sort.evoserve_launch.argtypes = [
        ctypes.POINTER(_SortCall),
        ctypes.c_void_p,
    ]
    lib_sort.evoserve_launch.restype = ctypes.c_int32

    yield {
        "topk_sort": mod_ts,
        "topk_softmax": mod_tk,
        "shared": mod_sh,
        "sort_lib": lib_sort,
    }
    for key in ("topk_sort", "topk_softmax", "shared"):
        _checked(
            driver.cuModuleUnload(
                mod_ts
                if key == "topk_sort"
                else (mod_tk if key == "topk_softmax" else mod_sh)
            )
        )


def _launch(fn, grid, block, args, cluster: int = 1, pdl: bool = True) -> None:
    from cuda.bindings import driver

    values, types = zip(*args, strict=True)
    cfg = driver.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block
    cfg.sharedMemBytes = 0
    cfg.hStream = torch.cuda.current_stream().cuda_stream
    attrs = []
    if pdl:
        a_pdl = driver.CUlaunchAttribute()
        pdl_attr = (
            driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION  # noqa: E501
        )
        a_pdl.id = pdl_attr
        a_pdl.value.programmaticStreamSerializationAllowed = 1
        attrs.append(a_pdl)
    if cluster > 1:
        a_cl = driver.CUlaunchAttribute()
        a_cl.id = (
            driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        )
        a_cl.value.clusterDim.x = cluster
        a_cl.value.clusterDim.y = 1
        a_cl.value.clusterDim.z = 1
        attrs.append(a_cl)
    cfg.attrs = attrs
    cfg.numAttrs = len(attrs)
    _checked(driver.cuLaunchKernelEx(cfg, fn, (values, types), 0))


@pytest.mark.parametrize(
    ("tokens", "kernel_name", "warps", "live_count", "local_offset", "held"),
    [
        (32, "evoserve_topk_sort_32_bf16", 8, 32, 0, 256),
        (64, "evoserve_topk_sort_64_bf16", 8, 61, 0, 256),
        (128, "evoserve_topk_sort_128_bf16", 16, 128, 0, 256),
        (256, "evoserve_topk_sort_256_bf16", 32, 256, 0, 256),
        # Partial batch, non-zero EP slice, and partial live count
        (250, "evoserve_topk_sort_256_bf16", 32, 241, 64, 64),
    ],
)
def test_cluster_topk_sort_matches_topk_softmax_plus_sort_bit_exact(
    moe_modules,
    tokens: int,
    kernel_name: str,
    warps: int,
    live_count: int,
    local_offset: int,
    held: int,
) -> None:
    """Fused 8-CTA cluster routing matches reference bit-for-bit on Qwen3.6."""
    from cuda.bindings import driver

    tile = 16 if (tokens * TOP // held) >= 4 else 8
    max_tiles = (
        tokens * TOP
        if tokens * TOP <= held
        else (tokens * TOP + (tile - 1) * held) // tile
    )
    rows_perm = max_tiles * tile

    gen = torch.Generator(device="cuda").manual_seed(77 + tokens + local_offset)
    buf = torch.randn(
        tokens, FUSED_STRIDE, dtype=torch.bfloat16, device="cuda", generator=gen
    )
    # Inject exact score ties, -0.0, and a NaN to exercise tie-breaking rules.
    buf[0, 5] = buf[0, 17]
    buf[1, 3] = -0.0
    buf[2, 9] = float("nan")
    scores = buf[:, :EXPERTS]

    slots = torch.randperm(
        EXPERTS, dtype=torch.int32, device="cuda", generator=gen
    )
    live = torch.tensor([live_count], dtype=torch.int32, device="cuda")

    def alloc():
        return (
            torch.full(
                (tokens, TOP), -99.0, dtype=torch.float32, device="cuda"
            ),
            torch.full((max_tiles,), -99, dtype=torch.int32, device="cuda"),
            torch.full((max_tiles,), -99, dtype=torch.int32, device="cuda"),
            torch.full((tokens, TOP), -99, dtype=torch.int32, device="cuda"),
            torch.full((rows_perm,), -99, dtype=torch.int32, device="cuda"),
            torch.full((rows_perm,), -99, dtype=torch.int32, device="cuda"),
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            torch.zeros(EXPERTS, dtype=torch.int64, device="cuda"),
        )

    # Reference: topk_softmax -> sort_routing
    ids_ref = torch.empty(tokens, TOP, dtype=torch.int32, device="cuda")
    w_r, t2e_r, t2l_r, e2p_r, p2e_r, p2t_r, pad_r, wrk_r, load_r = alloc()
    fn_tk = _checked(
        driver.cuModuleGetFunction(
            moe_modules["topk_softmax"], b"evoserve_topk_softmax"
        )
    )
    tk_args = [
        (scores.data_ptr(), ctypes.c_void_p),
        (1, ctypes.c_int32),
        (FUSED_STRIDE, ctypes.c_int64),
        (tokens, ctypes.c_int32),
        (EXPERTS, ctypes.c_int32),
        (TOP, ctypes.c_int32),
        (1, ctypes.c_int32),
        (ids_ref.data_ptr(), ctypes.c_void_p),
        (w_r.data_ptr(), ctypes.c_void_p),
        (slots.data_ptr(), ctypes.c_void_p),
        (live.data_ptr(), ctypes.c_void_p),
        (load_r.data_ptr(), ctypes.c_void_p),
    ]
    _launch(fn_tk, ((tokens + 3) // 4, 1, 1), (128, 1, 1), tk_args)
    sc = _SortCall(
        ids=ids_ref.data_ptr(),
        scales=w_r.data_ptr(),
        tile_to_expert=t2e_r.data_ptr(),
        tile_to_limit=t2l_r.data_ptr(),
        expanded_to_permuted=e2p_r.data_ptr(),
        permuted_to_expanded=p2e_r.data_ptr(),
        total_padded_tokens=pad_r.data_ptr(),
        num_non_exiting_tiles=wrk_r.data_ptr(),
        tokens=tokens,
        top=TOP,
        experts=EXPERTS,
        local_experts=held,
        local_offset=local_offset,
        tile_tokens=tile,
        scales_dtype=5,
        live_tokens=live.data_ptr(),
        permuted_to_token=p2t_r.data_ptr(),
    )
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc = moe_modules["sort_lib"].evoserve_launch(ctypes.byref(sc), stream_ptr)
    assert rc == 0, sc.error.decode()

    # Fused 8-CTA cluster candidate
    w_c, t2e_c, t2l_c, e2p_c, p2e_c, p2t_c, pad_c, wrk_c, load_c = alloc()
    fn_cl = _checked(
        driver.cuModuleGetFunction(
            moe_modules["topk_sort"], kernel_name.encode()
        )
    )
    cl_args = [
        (scores.data_ptr(), ctypes.c_void_p),
        (slots.data_ptr(), ctypes.c_void_p),
        (live.data_ptr(), ctypes.c_void_p),
        (load_c.data_ptr(), ctypes.c_void_p),
        (w_c.data_ptr(), ctypes.c_void_p),
        (t2e_c.data_ptr(), ctypes.c_void_p),
        (t2l_c.data_ptr(), ctypes.c_void_p),
        (e2p_c.data_ptr(), ctypes.c_void_p),
        (p2e_c.data_ptr(), ctypes.c_void_p),
        (p2t_c.data_ptr(), ctypes.c_void_p),
        (pad_c.data_ptr(), ctypes.c_void_p),
        (wrk_c.data_ptr(), ctypes.c_void_p),
        (FUSED_STRIDE, ctypes.c_int64),
        (tokens, ctypes.c_int32),
        (held, ctypes.c_int32),
        (local_offset, ctypes.c_int32),
        (tile, ctypes.c_int32),
    ]
    _launch(fn_cl, (8, 1, 1), (warps * 32, 1, 1), cl_args, cluster=8)
    torch.cuda.synchronize()

    nt = int(wrk_r.item())
    np_rows = int(pad_r.item())
    assert torch.equal(w_c, w_r)
    assert torch.equal(load_c, load_r)
    assert torch.equal(wrk_c, wrk_r)
    assert torch.equal(pad_c, pad_r)
    assert torch.equal(t2e_c[:nt], t2e_r[:nt])
    assert torch.equal(t2l_c[:nt], t2l_r[:nt])
    assert torch.equal(e2p_c, e2p_r)
    assert torch.equal(p2e_c[:np_rows], p2e_r[:np_rows])
    assert torch.equal(p2t_c[:np_rows], p2t_r[:np_rows])


@pytest.mark.parametrize("tokens", [128, 256, 260])
def test_shared_expert_write_f32_64_matches_32_bit_exact(
    moe_modules, tokens: int
) -> None:
    """8-warp coalesced-epilogue 64x64 shared expert matches 32x32 bit-exact."""
    from cuda.bindings import driver

    gen = torch.Generator(device="cuda").manual_seed(99 + tokens)
    buf = torch.randn(
        tokens, FUSED_STRIDE, dtype=torch.bfloat16, device="cuda", generator=gen
    )
    rg = buf[:, 256:257]
    sg = buf[:, 264 : 264 + SHARED_K]
    su = buf[:, 264 + SHARED_K : 264 + 2 * SHARED_K]
    weight = torch.randn(
        HIDDEN, SHARED_K, dtype=torch.bfloat16, device="cuda", generator=gen
    )

    out32 = torch.empty(tokens, HIDDEN, dtype=torch.float32, device="cuda")
    out64 = torch.empty(tokens, HIDDEN, dtype=torch.float32, device="cuda")

    fn32 = _checked(
        driver.cuModuleGetFunction(
            moe_modules["shared"], b"evoserve_shared_expert_write_f32_32"
        )
    )
    fn64 = _checked(
        driver.cuModuleGetFunction(
            moe_modules["shared"], b"evoserve_shared_expert_write_f32_64"
        )
    )

    def make_args(dst):
        return [
            (sg.data_ptr(), ctypes.c_void_p),
            (su.data_ptr(), ctypes.c_void_p),
            (rg.data_ptr(), ctypes.c_void_p),
            (weight.data_ptr(), ctypes.c_void_p),
            (dst.data_ptr(), ctypes.c_void_p),
            (tokens, ctypes.c_int32),
            (SHARED_K, ctypes.c_int32),
            (HIDDEN, ctypes.c_int32),
            (FUSED_STRIDE, ctypes.c_int64),
            (FUSED_STRIDE, ctypes.c_int64),
            (FUSED_STRIDE, ctypes.c_int64),
        ]

    _launch(
        fn32,
        ((HIDDEN + 31) // 32, (tokens + 31) // 32, 1),
        (128, 1, 1),
        make_args(out32),
        pdl=False,
    )
    _launch(
        fn64,
        ((HIDDEN + 63) // 64, (tokens + 63) // 64, 1),
        (256, 1, 1),
        make_args(out64),
        pdl=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(out64, out32)
