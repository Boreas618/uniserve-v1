"""The compile driver's dependency-wait check of programmatic dependent launch.

A cubin module whose kernel launches with programmatic dependent launch is
also compiled to PTX and refused when the kernel reads step data before its
``griddepcontrol.wait``, writes global memory before it, or reads step data
through the read-only path after it (:mod:`evoserve_compile.pdl`). These tests
compile the built-in kernels' fused rope/KV stage through its build module, as
a compile job runs it, with the host's CUDA toolkit; no GPU is needed.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import shutil

import pytest
from evoserve_compile import request as request_module
from evoserve_compile import toolchain as toolchain_module

#: The toolchain description a compile job is given.
TOOLCHAIN = toolchain_module.describe()

pytestmark = pytest.mark.skipif(
    "available" not in TOOLCHAIN.cuda,
    reason="requires nvcc (the CUDA toolkit)",
)

#: The fused rope/KV stage's sources and build module.
ATTENTION = (
    pathlib.Path(__file__).resolve().parents[4]
    / "packages"
    / "kernels"
    / "builtin-kernels"
    / "kernels"
    / "attention"
)

#: A stage of the same kernel and signature that reads `queries`, `slots` and
#: the RoPE factors before its wait.
EARLY_READS = pathlib.Path(__file__).with_name("rope_kv_stage_early_reads.cu")

#: The target a GB200 is built for, which launches dependent grids.
TARGET = request_module.Target.named("sm_100a")


def compile_stage(
    directory: pathlib.Path, package: pathlib.Path, kernel: str
) -> pathlib.Path:
    """Compile ``kernel`` of the stage's build module from the sources in
    ``package``, as a compile job runs the module; the module's directory.
    """  # noqa: D205
    spec = importlib.util.spec_from_file_location(
        "build", ATTENTION / "fused_attention_build.py"
    )
    assert spec is not None and spec.loader is not None
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)

    output = directory / "module"
    output.mkdir()
    build.compile(
        request_module.Request(
            kind="cuda",
            key=kernel,
            module="build",
            kernel=None,
            fields={"KERNEL": kernel},
            package=package,
            output=output,
            target=TARGET,
            jobs=2,
            cache=directory / "pins",
            misses=directory / "misses",
            toolchain=TOOLCHAIN,
        )
    )
    return output


def test_a_stage_reading_its_slots_before_the_wait_is_refused(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    shutil.copy(EARLY_READS, package / "fused_attention.cu")

    with pytest.raises(SystemExit) as refusal:
        compile_stage(tmp_path, package, "evoserve_rope_kv_stage_256_bf16")

    # The refusal names the kernel, then each offending instruction with its
    # PTX line and the parameter its address points into.
    message = str(refusal.value)
    assert message.startswith("evoserve_rope_kv_stage_256_bf16 ")
    for parameter in ("slots", "queries"):
        early = (
            rf"line \d+: `ld\.global[^`]*` reads step data before "
            rf"griddepcontrol\.wait \({parameter}\)"
        )
        assert re.search(early, message), message
    assert not (tmp_path / "module" / "metadata.json").exists()


@pytest.mark.parametrize(
    "kernel",
    [
        "evoserve_rope_kv_stage_bf16",
        "evoserve_rope_kv_stage_256_bf16",
        "evoserve_rope_kv_stage_256_w4_bf16",
    ],
)
def test_the_stage_reading_only_its_gains_before_the_wait_is_built(
    tmp_path, kernel
):
    output = compile_stage(tmp_path, ATTENTION, kernel)

    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["name"] == kernel
    assert metadata["launch_pdl"] is True
