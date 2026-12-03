"""Triton's own caches stay in the job's workspace.

A Triton compile job runs :func:`evoserve_compile.triton.build`, which calls
``triton.compile``. Triton keeps every compilation in its cache directory and,
on a later compilation of the same source and options, returns the files it
finds there without checking them. A job's caches lie in its workspace, which
the compile cache removes with the job, so no job reads what another left and
none writes outside its workspace (the toolchain confinement assumption).

The test needs Triton (the locked 3.7.1) and no GPU.
"""

from __future__ import annotations

import pathlib

KERNEL = """
import triton
import triton.language as tl


@triton.jit
def scale_kernel(x_ptr, y_ptr, n, factor, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(y_ptr + offsets, x * factor, mask=mask)
"""

FIELDS = {
    "x_ptr": {"type": "*fp32", "aligned": True},
    "y_ptr": {"type": "*fp32", "aligned": True},
    "n": {"type": "i32", "aligned": False},
    "factor": {"type": "fp32", "aligned": False},
    "BLOCK": 128,
    "num_warps": 4,
}


def test_a_jobs_triton_cache_is_its_own(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    # The directories a process of the user would share with every other one.
    shared = tmp_path / "shared-cache"
    monkeypatch.setenv("TRITON_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(shared))

    from evoserve_compile import triton as driver
    from evoserve_compile.request import Request, Target
    from evoserve_compile.toolchain import Toolchain

    toolchain = Toolchain(
        interpreter="",
        driver="",
        kernels={"missing": ""},
        distributions={},
        triton={"available": "3.7.1"},
        cute_dsl={"missing": ""},
        cuda={"missing": ""},
        cudnn={"missing": ""},
        host_compiler={"missing": ""},
    )

    def build(name: str) -> tuple[pathlib.Path, bytes]:
        workspace = tmp_path / name / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "scale.py").write_text(KERNEL)
        output = tmp_path / name / "output"
        output.mkdir()
        monkeypatch.syspath_prepend(str(workspace))
        driver.build(
            Request(
                kind="triton",
                key="probe",
                module="scale",
                kernel="scale_kernel",
                fields=FIELDS,
                package=workspace,
                output=output,
                target=Target.named("sm_100a"),
                jobs=1,
                cache=tmp_path / "pins",
                misses=tmp_path / "misses",
                toolchain=toolchain,
            )
        )
        return workspace, (output / "module.cubin").read_bytes()

    first, compiled = build("first")
    assert compiled.startswith(b"\x7fELF")
    assert not shared.exists(), "the job wrote Triton's cache outside it"
    assert not (tmp_path / "home").exists(), "the job wrote Triton's home"

    # Every cubin the first job cached, rewritten as any process of the user
    # could.
    cached = list((first / ".triton" / "cache").glob("*/*.cubin"))
    assert cached, "the first job cached its compilation in its workspace"
    for entry in cached:
        entry.write_bytes(b"rewritten by another process of the user")

    _, recompiled = build("second")
    assert recompiled == compiled
