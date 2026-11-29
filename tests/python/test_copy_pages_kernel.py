"""The ``copy_pages`` kernel on a GPU (``builtin-kernels``).

A verification keeps the state after each token in a page of its own, and the
base copies the state after each row's last standing token into the row's
live pages, every layer field in one launch (``evoserve::context::CopyPages``).
The pages lie at byte offsets of one arena, each field's of its own size.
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

#: The kernel's CUDA source, as the package compiles it.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "sequence"
    / "rows"
    / "copy_pages.cu"
)

#: A page column's value that names no page, as an int64.
NO_PAGE = -1


def _checked(result):
    from cuda.bindings import driver

    err = result[0] if isinstance(result, tuple) else result
    assert err == driver.CUresult.CUDA_SUCCESS, f"CUDA driver error {err}"
    return (
        result[1]
        if isinstance(result, tuple) and len(result) == 2
        else result[1:]
    )


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    """The compiled ``copy_pages`` CUDA function loaded onto the active GPU."""
    from cuda.bindings import driver
    from torch.utils.cpp_extension import CUDA_HOME

    assert CUDA_HOME is not None, (
        "CUDA toolkit is required to compile copy_pages.cu"
    )
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
    cubin = tmp_path_factory.mktemp("copy_pages") / "copy_pages.cubin"
    subprocess.run(
        [
            str(Path(CUDA_HOME) / "bin" / "nvcc"),
            "-cubin",
            f"-arch={arch}",
            "-O3",
            "-std=c++20",
            str(SOURCE),
            "-o",
            str(cubin),
        ],
        check=True,
    )
    torch.zeros(1, device="cuda")
    module = _checked(driver.cuModuleLoadData(cubin.read_bytes()))
    function = _checked(driver.cuModuleGetFunction(module, b"copy_pages"))
    yield function
    _checked(driver.cuModuleUnload(module))


def i64(values: list[int]) -> torch.Tensor:
    """An I64 device tensor of ``values``."""
    return torch.tensor(values, dtype=torch.int64).cuda()


def reference(
    arena: torch.Tensor,
    into: list[list[int]],
    source: list[list[int]],
    pick: list[int],
    sizes: list[int],
) -> torch.Tensor:
    """The arena after the copies the contract states."""
    copied = arena.clone()
    for row, column in enumerate(pick):
        if column < 0:
            continue
        for field, size in enumerate(sizes):
            target, origin = into[field][row], source[field][column]
            if target < 0 or origin < 0 or target == origin:
                continue
            copied[target : target + size] = arena[origin : origin + size]
    return copied


def launch(
    kernel,
    arena: torch.Tensor,
    into: torch.Tensor | list[list[int]],
    source: torch.Tensor | list[list[int]],
    pick: torch.Tensor | list[int],
    sizes: torch.Tensor | list[int],
    lanes: int,
) -> None:
    """One launch of ``lanes`` CTAs a (row, field)."""
    from cuda.bindings import driver

    into_t = (
        into
        if isinstance(into, torch.Tensor)
        else i64(sum(into, [])).reshape(len(sizes), len(pick))
    )
    source_t = (
        source
        if isinstance(source, torch.Tensor)
        else i64(sum(source, [])).reshape(len(sizes), len(source[0]))
    )
    pick_t = (
        pick
        if isinstance(pick, torch.Tensor)
        else torch.tensor(pick, dtype=torch.int32).cuda()
    )
    sizes_t = sizes if isinstance(sizes, torch.Tensor) else i64(sizes)
    fields, rows = into_t.shape
    sources = source_t.shape[1]

    arguments = [
        (arena.data_ptr(), ctypes.c_void_p),
        (into_t.data_ptr(), ctypes.c_void_p),
        (source_t.data_ptr(), ctypes.c_void_p),
        (pick_t.data_ptr(), ctypes.c_void_p),
        (sizes_t.data_ptr(), ctypes.c_void_p),
        (rows, ctypes.c_int64),
        (sources, ctypes.c_int64),
    ]
    values, types = zip(*arguments, strict=True)
    config = driver.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = rows, fields, lanes
    config.blockDimX, config.blockDimY, config.blockDimZ = 256, 1, 1
    config.sharedMemBytes = 0
    config.hStream = torch.cuda.current_stream().cuda_stream
    _checked(driver.cuLaunchKernelEx(config, kernel, (values, types), 0))


@pytest.mark.parametrize("lanes", [1, 3])
def test_each_row_takes_its_picked_pages_of_every_field_and_nothing_else(
    kernel, lanes: int
) -> None:
    # Two fields of 1000 and 258 bytes (a tail of two bytes past the last
    # vector); pages at multiples of 256 bytes of an arena of 16 KiB, apart by
    # at least their size, written with each byte's own place. Row 0 takes
    # the state after token 2, row 1 after token 0, row 2 none, row 3 a token
    # whose page of field 1 is none (field 0 copies, field 1 does not), row 4
    # a token whose page is its own live page (nothing to copy).
    arena = (
        (torch.arange(16384, dtype=torch.int64) % 251).to(torch.uint8).cuda()
    )
    sizes = [1000, 258]
    into = [
        [0, 1024, 2048, 3072, 4096],
        [8192, 8704, 9216, 9728, 10240],
    ]
    source = [
        [5120, 6144, 7168, 4096],
        [10752, 11264, 11776, NO_PAGE],
    ]
    pick = [2, 0, -1, 3, 3]
    # Row 3 and row 4 pick token 3, whose field-0 page is row 4's live page:
    # row 4 copies nothing, row 3 copies field 0 alone.
    into[0][3] = 3072
    expected = reference(arena, into, source, pick, sizes)
    launch(kernel, arena, into, source, pick, sizes, lanes)
    torch.cuda.synchronize()

    assert torch.equal(arena, expected)
    # The copies the contract names happened, and the bytes past each page's
    # size kept their values.
    original = (torch.arange(16384, dtype=torch.int64) % 251).to(torch.uint8)
    held = arena.cpu()
    assert torch.equal(held[0:1000], original[7168:8168])
    assert torch.equal(held[1000:1024], original[1000:1024])
    assert torch.equal(held[8192:8450], original[11776:12034])
    assert torch.equal(held[8450:8704], original[8450:8704])
    assert torch.equal(held[2048:3072], original[2048:3072])
    assert torch.equal(held[3072:4072], original[4096:5096])
    assert torch.equal(held[9728:9986], original[9728:9986])


@pytest.mark.parametrize("rows", [1, 8, 64])
def test_qwen36_real_shapes_60_fields_bit_exact(kernel, rows: int) -> None:
    """Qwen3.6 TP4 GDN arena: 30 x 12 KiB windows + 30 x 256 KiB states."""
    fields = 60
    sources = rows * 4
    sizes_list = [12288] * 30 + [262144] * 30
    page_stride = [sz + 256 for sz in sizes_list]  # 256-byte guard gap per page
    total_bytes = sum(st * (rows + sources) for st in page_stride)

    gen = torch.Generator(device="cuda").manual_seed(1234 + rows)
    arena = torch.randint(
        0, 256, (total_bytes,), dtype=torch.uint8, device="cuda", generator=gen
    )
    expected = arena.clone()

    into = torch.empty((fields, rows), dtype=torch.int64)
    source = torch.empty((fields, sources), dtype=torch.int64)
    offset = 0
    for f, st in enumerate(page_stride):
        for r in range(rows):
            into[f, r] = offset
            offset += st
        for s in range(sources):
            source[f, s] = offset
            offset += st

    # Exercise valid picks, skipped rows (-1), self-aliasing, and NO_PAGE.
    pick_list = [r * 4 + (r % 4) for r in range(rows)]
    if rows >= 8:
        pick_list[2] = -1
        source[0, pick_list[3]] = into[0, 3]
        source[35, pick_list[4]] = NO_PAGE
        into[40, 5] = NO_PAGE

    for r, col in enumerate(pick_list):
        if col < 0 or col >= sources:
            continue
        for f, sz in enumerate(sizes_list):
            t_off = int(into[f, r])
            o_off = int(source[f, col])
            if t_off >= 0 and o_off >= 0 and t_off != o_off:
                expected[t_off : t_off + sz] = arena[o_off : o_off + sz]

    lanes = max(1, min(32, (608 + rows * fields - 1) // (rows * fields)))
    launch(
        kernel,
        arena,
        into.cuda(),
        source.cuda(),
        torch.tensor(pick_list, dtype=torch.int32, device="cuda"),
        torch.tensor(sizes_list, dtype=torch.int64, device="cuda"),
        lanes,
    )
    torch.cuda.synchronize()
    assert torch.equal(arena, expected)
