"""Operands and statistics that the CUDA kernel tests share.

The kernel tests launch the kernels' cubins through the CUDA driver and
compare what the kernels write with values the tests derive from the kernels'
contracts. The helpers here build device operands of the kernels' integer
types and judge sampled counts against expected distributions.
"""

from __future__ import annotations

import ctypes
import functools
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@functools.lru_cache(maxsize=1)
def cuda_driver() -> ctypes.CDLL:
    """Process-cached handle to ``libcuda.so.1`` for direct driver launches."""
    return ctypes.CDLL("libcuda.so.1")


def i32(values: list[int]) -> torch.Tensor:
    """An I32 device tensor of ``values``."""
    import torch

    return torch.tensor(values, dtype=torch.int32, device="cuda")


def i64(values: list[int]) -> torch.Tensor:
    """An I64 device tensor of ``values``."""
    import torch

    return torch.tensor(values, dtype=torch.int64, device="cuda")


def u32(values: list[int]) -> torch.Tensor:
    """A U32 device tensor of ``values``.

    The values pass through int64 so that integers of 2**31 and above, which
    int32 cannot hold, keep their bits.
    """
    import torch

    return torch.tensor(values, dtype=torch.int64).to(torch.uint32).cuda()


def chi_square_z(observed: torch.Tensor, expected: torch.Tensor) -> float:
    """The chi-square statistic of ``observed`` against ``expected`` counts.

    Over the cells that expect at least five, as a standard normal deviate by
    the Wilson-Hilferty transformation, so a caller bounds it by a fixed
    number of standard deviations whatever the number of cells.
    """
    cells = expected >= 5
    statistic = float((((observed - expected) ** 2) / expected)[cells].sum())
    freedom = int(cells.sum()) - 1
    scaled = (statistic / freedom) ** (1 / 3)
    mean, spread = 1 - 2 / (9 * freedom), math.sqrt(2 / (9 * freedom))

    return (scaled - mean) / spread
