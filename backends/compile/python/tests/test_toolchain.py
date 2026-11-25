"""The toolchain description the compile cache reads once per process.

The compile cache runs ``evoserve-compile toolchain --json`` and parses
the object it prints (``Toolchain`` in ``backends/compile/src/environment.rs``),
then hands the same object back to every compilation in its request; these
tests state that behaviour from the program's side.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

from evoserve_compile.toolchain import Toolchain

#: The fields the compile cache's `Toolchain` reads, each exactly once.
FIELDS = {
    "interpreter",
    "driver",
    "kernels",
    "distributions",
    "triton",
    "cute_dsl",
    "cuda",
    "cudnn",
    "host_compiler",
    "installed",
}


def described() -> dict:
    """The description the program prints, as the compile cache runs it."""
    printed = subprocess.run(
        [sys.executable, "-m", "evoserve_compile", "toolchain", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(printed.stdout)


def test_the_description_names_this_environment_and_its_compilers():
    description = described()
    assert set(description) == FIELDS
    assert description["interpreter"] == sys.executable
    assert re.fullmatch(r"[0-9a-f]{64}", description["driver"])
    # The kernel packages' shared sources are a library this environment
    # installs, digested like the driver, whose generated C ABI headers are
    # the include directory of a native compilation.
    kernels = description["kernels"]["available"]
    assert re.fullmatch(r"[0-9a-f]{64}", kernels["digest"])
    assert pathlib.Path(kernels["include"], "evoserve_abi.h").is_file()
    # The two Python compilers are distributions this environment locks.
    assert description["triton"] == {
        "available": description["distributions"]["triton"]
    }
    assert description["cute_dsl"] == {
        "available": description["distributions"]["nvidia-cutlass-dsl"]
    }
    # A toolchain is available with what a build needs, or missing with why.
    for name in ("cuda", "cudnn", "host_compiler"):
        entry = description[name]
        assert list(entry) in (["available"], ["missing"]), entry
    if "available" in description["cuda"]:
        cuda = description["cuda"]["available"]
        assert re.fullmatch(r"\d+\.\d+\.\d+", cuda["version"])
        assert set(cuda) == {
            "version",
            "root",
            "nvcc",
            "include",
            "lib",
            "stubs",
        }
    if "available" in description["cudnn"]:
        # The release the lock fixes, found on the host's default search paths.
        cudnn = description["cudnn"]["available"]
        assert re.fullmatch(r"\d+\.\d+\.\d+", cudnn["version"])
        assert (
            cudnn["version"].split(".")[0]
            == (description["distributions"]["nvidia-cudnn-cu13"].split(".")[0])
        )
        assert set(cudnn) == {"version", "include", "lib"}


def test_the_description_reads_back_as_a_compilation_is_given_it():
    description = described()
    toolchain = Toolchain.from_json(description)
    assert json.loads(toolchain.to_json()) == description


def test_the_driver_digest_is_stable_for_unchanged_files():
    assert described()["driver"] == described()["driver"]


def test_what_the_environment_installs_is_part_of_its_description(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    """A site directory's ``.pth`` file changes what the environment installs.

    Every interpreter of the environment runs such a file at its start.
    """
    import sysconfig

    from evoserve_compile import toolchain

    before = toolchain.installed()
    assert re.fullmatch(r"[0-9a-f]{64}", before)
    assert toolchain.installed() == before

    site = tmp_path / "site-packages"
    site.mkdir()
    paths = dict(sysconfig.get_paths())
    paths["purelib"] = str(site)
    monkeypatch.setattr(sysconfig, "get_paths", lambda: paths)
    empty = toolchain.installed()
    (site / "hook.pth").write_text("import os\n")
    assert toolchain.installed() != empty
