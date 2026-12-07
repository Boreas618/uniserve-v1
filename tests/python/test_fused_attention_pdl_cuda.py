"""The fused rope/KV stage under programmatic dependent launch (PDL).

A grid launched with PDL may start as soon as its predecessor releases its
dependents, while that predecessor still runs; what the predecessor writes is
visible only after the dependent's ``griddepcontrol.wait``. Qwen3.6's MTP hands
the stage cache slots that a kernel of the same step writes a few launches
earlier, so the stage must read them only after its wait.

The check runs ``hlse_rope_kv_stage_256_bf16`` at Qwen3.6-35B-A3B's
tensor-parallel-4 shape (4 query heads and 1 KV head of 256 dims a rank, 32
rotary pairs, pages of 64 positions) behind a predecessor that releases its
dependents first and writes the slots only after a delay, over a slot buffer
that still holds other in-range slots. Launched with PDL, the stage must write
exactly what it writes when launched only after the predecessor completed:
the same staged queries, the same cache pages and written flags, nothing at
the stale slots.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.skipif(shutil.which("nvcc") is None, reason="requires nvcc"),
    pytest.mark.skipif(
        shutil.which("nvidia-smi") is None, reason="requires a CUDA device"
    ),
]

#: The stage's source.
SOURCE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "attention"
    / "fused_attention.cu"
)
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

#: The host program: the predecessor, the stage behind it with and without PDL,
#: and the comparison of what the two launches wrote.
HARNESS = Path(__file__).with_name("fused_attention_pdl_harness.cu")


def _harness(tmp_path: Path, source: Path) -> Path:
    """Builds the host program over `source` for the device's architecture."""
    program = tmp_path / "harness.cu"
    program.write_text(HARNESS.read_text())
    binary = tmp_path / "harness"
    subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-arch=sm_100a",
            "-I",
            str(source.parent),
            "-I",
            str(INCLUDE),
            "-o",
            str(binary),
            str(program),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return binary


def test_the_stage_reads_its_predecessors_slots_only_after_the_wait(tmp_path):
    binary = _harness(tmp_path, SOURCE)

    result = subprocess.run(
        [str(binary)], capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stdout + result.stderr
