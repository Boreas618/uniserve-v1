"""The softmax router's CUDA kernel builds for every routing width it serves.

The built-in ``topk_softmax`` kernel (``moe/topk_softmax.cu``) is compiled
for the expert count and top-k width of the scores it routes and for the
block of 1 or 4 warps its launch chooses (``src/moe.rs``), whatever the
model. Its vectorized paths serve 256 and 512 experts; every other count
takes the lane-by-lane path and must still compile. These tests build the
kernel through its build module, as a compile job of an empty compile cache
runs it, with the host's CUDA toolkit, for the routing widths of the models
the release serves; no GPU is needed.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest
from evoserve_compile import request as request_module
from evoserve_compile import toolchain as toolchain_module

#: The toolchain description a compile job is given.
TOOLCHAIN = toolchain_module.describe()

pytestmark = pytest.mark.skipif(
    "available" not in TOOLCHAIN.cuda,
    reason="requires nvcc (the CUDA toolkit)",
)

#: The built-in MoE kernels' sources and build modules.
MOE = (
    pathlib.Path(__file__).resolve().parents[4]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "moe"
)

#: The target a GB200 is built for.
TARGET = request_module.Target.named("sm_100a")

#: Routing widths, as (experts, top-k), of the models the release serves:
#: Qwen3-30B-A3B's 128 experts, top 8; Qwen3.6-35B-A3B's and Ergo's 256, top
#: 8; Qwen3.8 Flash Next's 512, top 10; and DeepSeek V4.1 Flash's 384, top 6,
#: and its DSpark drafter's 128, top 3, which its own router serves today but
#: whose widths the kernel builds for as it does for any other.
WIDTHS = [(128, 8), (256, 8), (512, 10), (384, 6), (128, 3)]


def compile_router(
    directory: pathlib.Path, experts: int, top: int, warps: int
) -> pathlib.Path:
    """Compile ``topk_softmax`` for BF16 scores of ``experts`` columns, a
    top-k of ``top`` and a block of ``warps`` warps into an empty module
    directory, as a compile job runs the build module; the directory.
    """  # noqa: D205
    spec = importlib.util.spec_from_file_location(
        "build", MOE / "topk_softmax_build.py"
    )
    assert spec is not None and spec.loader is not None
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)

    output = directory / "module"
    output.mkdir()
    build.compile(
        request_module.Request(
            kind="cuda",
            key=f"topk_softmax_{experts}_{top}_{warps}",
            module="build",
            kernel=None,
            fields={
                "experts": experts,
                "top": top,
                "warps": warps,
                "scores": "*bf16",
            },
            package=MOE,
            output=output,
            target=TARGET,
            jobs=2,
            cache=directory / "pins",
            misses=directory / "misses",
            toolchain=TOOLCHAIN,
        )
    )
    return output


@pytest.mark.parametrize("warps", [1, 4])
@pytest.mark.parametrize(("experts", "top"), WIDTHS)
def test_the_softmax_router_builds_for_every_models_routing_width(
    tmp_path, experts, top, warps
):
    output = compile_router(tmp_path, experts, top, warps)

    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["name"] == "evoserve_topk_softmax"
    assert (output / "module.cubin").stat().st_size > 0
