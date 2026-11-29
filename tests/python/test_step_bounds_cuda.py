"""A step's kernels over an arena whose tail was given back.

The arena is one reservation of device addresses, as the base lays it out
(``backends/engine/src/memory/pool/arena.rs``): the region's units, then the
step pages, then a spare segment that is reserved and never mapped. A give-back
unmaps the region's last unit. A step then runs the kernels that turn a table
entry or a token page into an address: ``prepare_inputs`` states each token's
cache slot and step page, ``kv_write`` writes the token's keys and values at
its slot, and ``copy_pages`` copies the state after the row's standing token
from its step page into the row's live page.

An entry that still names a page of the given-back unit, or a token page that
lies past the mapped step pages in the spare segment, is refused by
``prepare_inputs`` against the bounds the step is staged with: it takes no slot
and no page, so the writers skip it, the row is refused by name, and the device
never touches an address the arena does not map.
"""

from __future__ import annotations

import ctypes
import importlib.util
import subprocess
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires a CUDA device"
    ),
]

#: The package's kernel sources.
KERNELS = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
)

NONE = 0xFFFFFFFF
#: A page column's value that names no page, as an int64.
NO_PAGE = -1
#: The bits of a row's refusals: a token of the row writes no entry it holds;
#: a page past the step's bounds.
DENIED, BEYOND = 1, 2

#: One layer of one KV head of 64 BF16 elements, pages of 4 positions: a
#: page holds 512 bytes of keys and then 512 of values, at 1 KiB alignment.
PAGE, HEAD_DIM = 4, 64
ROW_BYTES = HEAD_DIM * 2
KV_PART = PAGE * ROW_BYTES
KV_PAGE = 2 * KV_PART
#: One recurrent layer field of 512-byte pages.
STATE_PAGE = 512


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def kernels(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[dict[str, Any]]:
    """The step's kernels, loaded from their files."""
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
            str(KERNELS / "sequence" / "rows" / "copy_pages.cu"),
            "-o",
            str(cubin),
        ],
        check=True,
    )
    torch.zeros(1, device="cuda")
    module = _checked(driver.cuModuleLoadData(cubin.read_bytes()))
    copy_fn = _checked(driver.cuModuleGetFunction(module, b"copy_pages"))
    try:
        yield {
            "prepare": _load(
                "prepare_inputs",
                KERNELS / "sequence" / "progress" / "prepare_inputs.py",
            ),
            "write": _load("kv_write", KERNELS / "attention" / "kv_write.py"),
            "copy": copy_fn,
        }
    finally:
        _checked(driver.cuModuleUnload(module))


def _checked(result: tuple) -> object:
    from cuda.bindings import driver

    error, *values = result
    assert error == driver.CUresult.CUDA_SUCCESS, error
    return values[0] if len(values) == 1 else values


class Pointer:
    """A device address a Triton launch reads as a pointer to ``dtype``."""

    def __init__(self, address: int, dtype: torch.dtype) -> None:
        self.address, self.dtype = address, dtype

    def data_ptr(self) -> int:
        return self.address


class Arena:
    """One reservation: ``units`` region units, a unit of step pages and a
    spare segment of one unit, each unit one granule of the device's
    allocation granularity. Every unit but the spare is mapped at first.
    """  # noqa: D205

    def __init__(self, units: int) -> None:
        from cuda.bindings import driver

        torch.zeros(1, device="cuda")
        device = torch.cuda.current_device()
        prop = driver.CUmemAllocationProp()
        prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = (
            driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        )
        prop.location.id = device
        self.unit = int(
            _checked(
                driver.cuMemGetAllocationGranularity(
                    prop,
                    driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
            )
        )
        self.units = units
        self.reserved = (units + 2) * self.unit
        self.base = int(
            _checked(driver.cuMemAddressReserve(self.reserved, self.unit, 0, 0))
        )
        access = driver.CUmemAccessDesc()
        access.location = prop.location
        access.flags = (
            driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        )
        self.mapped: dict[int, object] = {}
        for unit in range(units + 1):
            handle = _checked(driver.cuMemCreate(self.unit, prop, 0))
            address = self.base + unit * self.unit
            _checked(driver.cuMemMap(address, self.unit, 0, handle, 0))
            _checked(driver.cuMemSetAccess(address, self.unit, [access], 1))
            _checked(driver.cuMemsetD8(address, 0, self.unit))
            self.mapped[unit] = handle

    @property
    def region(self) -> int:
        """The bytes of the region's units."""
        return self.units * self.unit

    @property
    def steps(self) -> tuple[int, int]:
        """The first byte and the end of the mapped step pages."""
        return self.region, self.region + self.unit

    def give_back(self) -> int:
        """Unmaps the region's last unit; returns the held extent."""
        from cuda.bindings import driver

        torch.cuda.synchronize()
        unit = self.units - 1
        _checked(driver.cuMemUnmap(self.base + unit * self.unit, self.unit))
        _checked(driver.cuMemRelease(self.mapped.pop(unit)))
        return unit * self.unit

    def close(self) -> None:
        from cuda.bindings import driver

        torch.cuda.synchronize()
        for unit, handle in self.mapped.items():
            _checked(driver.cuMemUnmap(self.base + unit * self.unit, self.unit))
            _checked(driver.cuMemRelease(handle))
        _checked(driver.cuMemAddressFree(self.base, self.reserved))


@pytest.fixture
def arena():
    held = Arena(units=4)
    yield held
    held.close()


def u32(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64).to(torch.uint32).cuda()


def i64(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64).cuda()


def as_int(tensor: torch.Tensor) -> list[int]:
    return [int(value) for value in tensor.to(torch.int64).cpu().flatten()]


def prepare(
    prepare_inputs: ModuleType,
    *,
    table: list[int],
    live: int,
    bound: list[int],
    token_pages: list[int],
) -> dict[str, torch.Tensor]:
    """One verification row of two tokens on slot 0 at length 5, its
    positions in its table's page 1, its live state page ``live``.
    """  # noqa: D205
    tokens, width = 2, 2
    out = {
        "ids": u32([0] * tokens),
        "parents": torch.zeros(tokens, dtype=torch.int32).cuda(),
        "positions": torch.zeros(tokens, dtype=torch.int32).cuda(),
        "slots": u32([0] * tokens).reshape(1, tokens),
        "draws": torch.zeros((2, tokens), dtype=torch.float32).cuda(),
        "seq_lens": u32([0]),
        "checkpoints": u32([0]),
        "state_pages": torch.zeros((1, 1), dtype=torch.int64).cuda(),
        "checkpoint_pages": torch.zeros((1, 1), dtype=torch.int64).cuda(),
        "refused": u32([0]),
        "following": u32([0] * tokens),
        "drawn": torch.zeros(tokens, dtype=torch.int32).cuda(),
        "draft_rows": torch.zeros(tokens, dtype=torch.int32).cuda(),
    }
    pages = i64(token_pages).reshape(1, tokens)
    step_pages = torch.zeros_like(pages)
    lengths = torch.tensor([5, 0], dtype=torch.int32).cuda()
    prepare_inputs.prepare_inputs[(1,)](
        lengths,
        u32([7, 8, 0, 0]).reshape(2, width),
        torch.tensor([-1, 0, -1, -1], dtype=torch.int32).cuda().reshape(2, 2),
        lengths.clone(),
        lengths.clone(),
        u32([0, 0, 2, 2, 0, NONE]).reshape(1, 6),
        u32([NONE] * tokens),
        torch.zeros(tokens, dtype=torch.int32).cuda(),
        u32(table).reshape(1, 1, len(table)),
        u32([1] * len(table)).reshape(1, len(table)),
        u32([1, 0]).reshape(1, 2),
        u32([live, NONE]).reshape(1, 1, 2),
        u32([STATE_PAGE]),
        u32([NONE]),
        *out.values(),
        i64(bound),
        i64([STATE_PAGE]),
        pages,
        step_pages,
        tokens,
        pages.stride(0),
        KV_PAGE,
        KV_PAGE,
        tokens,
        1,
        len(table),
        1,
        2,
        width=width,
        page_tokens=PAGE,
        block=4,
        FIELD_BLOCK=4,
        DRAFT_DRAWS=0,
    )
    out["step_pages"] = step_pages
    return out


def write_keys(write: ModuleType, arena: Arena, slots: torch.Tensor) -> None:
    """``kv_write`` of the row's two tokens at ``slots`` into the arena's view
    of the region and the step pages, as a forward's cache view spans them.
    """  # noqa: D205
    tokens = slots.numel()
    key = torch.ones(tokens, 1, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    pages = (arena.region + arena.unit - KV_PAGE) // KV_PAGE + 1
    flags = torch.zeros(pages, dtype=torch.uint8, device="cuda")
    keys = Pointer(arena.base, torch.bfloat16)
    values = Pointer(arena.base + KV_PART, torch.bfloat16)
    write._kv_write_kernel[(tokens, 1, 1)](
        key,
        key,
        keys,
        values,
        slots.view(torch.int32),
        flags,
        flags,
        tokens,
        key.stride(0),
        key.stride(0),
        PAGE,
        pages,
        KV_PAGE // 2,
        1,
        HEAD_DIM,
        TILE=64,
        PDL=False,
    )


def copy_state(
    copy: Any, arena: Arena, live: torch.Tensor, steps: torch.Tensor
) -> None:
    """``copy_pages`` of the state after the row's token 1 from its step page
    into its live page, as the commit of a verification copies it.
    """  # noqa: D205
    from cuda.bindings import driver

    pick = torch.tensor([1], dtype=torch.int32).cuda()
    sizes = i64([STATE_PAGE])
    arguments = [
        (arena.base, ctypes.c_void_p),
        (live.data_ptr(), ctypes.c_void_p),
        (steps.data_ptr(), ctypes.c_void_p),
        (pick.data_ptr(), ctypes.c_void_p),
        (sizes.data_ptr(), ctypes.c_void_p),
        (1, ctypes.c_int64),
        (steps.shape[1], ctypes.c_int64),
    ]
    values, types = zip(*arguments, strict=True)
    config = driver.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = 1, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = 256, 1, 1
    config.sharedMemBytes = 0
    config.hStream = torch.cuda.current_stream().cuda_stream
    _checked(driver.cuLaunchKernelEx(config, copy, (values, types), 0))


def test_a_kv_entry_of_a_given_back_unit_writes_nothing_and_refuses_its_row(
    kernels: dict[str, ModuleType], arena: Arena
) -> None:
    # The row's page 1 lies in the region's last unit, which the arena gives
    # back with the entry still in the row's table.
    released = (arena.region - arena.unit) // KV_PAGE + 3
    held = arena.give_back()
    first, end = arena.steps

    out = prepare(
        kernels["prepare"],
        table=[0, released],
        live=2,
        bound=[held, first, end],
        token_pages=[first, first + STATE_PAGE],
    )
    write_keys(kernels["write"], arena, out["slots"][0])
    torch.cuda.synchronize()

    assert as_int(out["slots"]) == [NONE, NONE]
    # The row's tokens write no entry they hold (a denial) because the entry
    # lies past the extent.
    assert as_int(out["refused"]) == [DENIED | BEYOND]


def test_a_token_page_in_the_spare_segment_copies_nothing_and_refuses_its_row(
    kernels: dict[str, ModuleType], arena: Arena
) -> None:
    # Token 1 keeps its state in a page past the mapped step pages, inside
    # the spare segment the arena reserves and never mapped.
    first, end = arena.steps
    wild = end + arena.unit // 2

    out = prepare(
        kernels["prepare"],
        table=[0, 1],
        live=2,
        bound=[arena.region, first, end],
        token_pages=[first, wild],
    )
    copy_state(kernels["copy"], arena, out["state_pages"], out["step_pages"])
    torch.cuda.synchronize()

    assert as_int(out["state_pages"]) == [2 * STATE_PAGE]
    assert as_int(out["step_pages"]) == [first, NO_PAGE]
    assert as_int(out["refused"]) == [BEYOND]
