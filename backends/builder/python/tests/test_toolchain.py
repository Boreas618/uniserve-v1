"""The toolchain description the compile cache reads once per process.

The compile cache runs ``python -m hlse_compile toolchain --json`` and parses
the object it prints (``Toolchain`` in ``backends/builder/src/environment.rs``),
then hands the same object back to every compilation in its request; these
tests state that behaviour from the program's side.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

from hlse_compile.toolchain import Toolchain

#: The fields the compile cache's `Toolchain` reads, each exactly once.
FIELDS = {
    "interpreter",
    "driver",
    "drivers",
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
        [sys.executable, "-m", "hlse_compile", "toolchain", "--json"],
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
    # The kernel packages' shared sources are a library the environment
    # imports from the sysroot, digested like the driver, whose generated C ABI
    # headers are the include directory of a native compilation.
    kernels = description["kernels"]["available"]
    assert re.fullmatch(r"[0-9a-f]{64}", kernels["digest"])
    assert pathlib.Path(kernels["include"], "hlse_abi.h").is_file()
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
    if "available" in description["host_compiler"]:
        host = description["host_compiler"]["available"]
        assert set(host) == {"path", "version"}
        assert pathlib.Path(host["path"]).is_absolute()
        assert host["version"]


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

    from hlse_compile import toolchain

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


def test_installed_is_independent_of_the_environments_path(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    """An environment installed at another path keeps ``installed()`` stable.

    Environments of one lock are kept under whichever root a host configures,
    so the console scripts' interpreter lines differ by path alone. Any real
    code, script-body or ``.pth`` hook change must still alter the digest.
    """
    import base64
    import hashlib
    import importlib.metadata
    import sysconfig

    from hlse_compile import toolchain

    host_bin = tmp_path / "host-bin"
    host_bin.mkdir()
    host_python = host_bin / "python3.12"
    host_python.write_bytes(b"")

    def digest_b64(data: bytes) -> str:
        return (
            "sha256="
            + base64.urlsafe_b64encode(hashlib.sha256(data).digest())
            .rstrip(b"=")
            .decode()
        )

    def make_env(
        name: str,
        *,
        long_shebang: bool = False,
        script_body: bytes = b"import sys\nsys.exit(0)\n",
        pth: str = "",
    ) -> pathlib.Path:
        venv = tmp_path / name
        scripts = venv / "bin"
        site = venv / "lib" / "python3.12" / "site-packages"
        scripts.mkdir(parents=True)
        site.mkdir(parents=True)
        # Real venvs symlink `<venv>/bin/python*` to the host interpreter.
        python_exe = scripts / "python3"
        python_exe.symlink_to(host_python)

        # A wheel with a console script whose shebang embeds the venv.
        if long_shebang:
            shebang = (
                b"#!/bin/sh\n"
                + f"'''exec' '{python_exe}' \"$0\" \"$@\"\n' '''\n".encode()
            )
        else:
            shebang = f"#!{python_exe}\n".encode()
        tool_bytes = shebang + script_body
        (scripts / "tool").write_bytes(tool_bytes)
        wheel_dist = site / "sample_pkg-1.0.0.dist-info"
        wheel_dist.mkdir()
        (wheel_dist / "METADATA").write_text(
            "Name: sample-pkg\nVersion: 1.0.0\n"
        )
        (wheel_dist / "RECORD").write_text(
            f"../../../bin/tool,{digest_b64(tool_bytes)},{len(tool_bytes)}\n"
            f"sample_pkg/__init__.py,sha256=abc,10\n"
            f"sample_pkg-1.0.0.dist-info/RECORD,,\n"
        )
        if pth:
            (site / "sample_pkg.pth").write_text(pth)
        return venv

    orig_get_paths = sysconfig.get_paths
    orig_distributions = importlib.metadata.distributions

    def measure(venv: pathlib.Path) -> str:
        site = venv / "lib" / "python3.12" / "site-packages"
        paths = dict(orig_get_paths())
        paths["purelib"] = str(site)
        paths["platlib"] = str(site)
        paths["scripts"] = str(venv / "bin")
        monkeypatch.setattr(sysconfig, "get_paths", lambda: paths)
        monkeypatch.setattr(sys, "prefix", str(venv))
        monkeypatch.setattr(sys, "executable", str(venv / "bin" / "python3"))
        monkeypatch.setattr(
            importlib.metadata,
            "distributions",
            lambda: list(orig_distributions(path=[str(site)])),
        )
        return toolchain.installed()

    digest_a = measure(make_env("root-a/0123"))
    digest_b = measure(
        make_env("root-b-with-a-different-longer-path/0123", long_shebang=True)
    )
    assert digest_a == digest_b

    # Any real change to a script's body or a `.pth` hook alters the digest.
    changed_script = make_env(
        "changed-script", script_body=b"import sys\nsys.exit(1)\n"
    )
    changed_pth = make_env("changed-pth", pth="import os\n")
    assert measure(changed_script) != digest_a
    assert measure(changed_pth) != digest_a


def test_toolchain_cli_does_not_import_heavy_compilers() -> None:
    """``toolchain --json`` must not eagerly import Triton or CuTe DSL."""
    probe = "\n".join(
        [
            "import contextlib, io, sys",
            "from hlse_compile.__main__ import main",
            "buf = io.StringIO()",
            "with contextlib.redirect_stdout(buf):",
            "    rc = main(['toolchain', '--json'])",
            "assert rc == 0",
            "heavy = ('triton', 'cutlass', 'torch')",
            "loaded = [m for m in heavy if m in sys.modules]",
            "assert not loaded, f'eagerly imported heavy modules: {loaded}'",
        ]
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_per_kind_driver_and_kernel_digests_are_scoped() -> None:
    """Driver and kernel library digests expose per-kind scopes."""
    description = described()
    drivers = description["drivers"]
    assert set(drivers) == {"triton", "cute_dsl", "cuda"}
    for digest_hex in drivers.values():
        assert re.fullmatch(r"[0-9a-f]{64}", digest_hex)
    assert drivers["triton"] != drivers["cuda"]
    kernels = description["kernels"]["available"]
    assert re.fullmatch(r"[0-9a-f]{64}", kernels["python_digest"])
    assert kernels["python_digest"] != kernels["digest"]


def test_cudnn_resolves_distribution_from_cuda_runtime_major(
    monkeypatch,
) -> None:
    """The cuDNN distribution follows the locked CUDA runtime major release."""
    import importlib.metadata

    from hlse_compile import toolchain

    queried: list[str] = []

    def fake_version(name: str) -> str:
        queried.append(name)
        if name == toolchain.CUDA_RUNTIME:
            return "14.2.0"
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    result = toolchain.cudnn(toolchain.missing("no compiler"))
    assert "missing" in result
    assert "nvidia-cudnn-cu14" in result["missing"]
    assert "nvidia-cudnn-cu14" in queried


def test_cuda_compile_command_passes_explicit_ccbin(
    tmp_path: pathlib.Path,
) -> None:
    """``cuda.compile_command`` pins nvcc to the probed host C++ compiler."""
    from hlse_compile import cuda, request

    tc = Toolchain(
        interpreter="/bin/python",
        driver="0" * 64,
        kernels={
            "available": {
                "digest": "1" * 64,
                "include": str(tmp_path / "include"),
                "python_digest": "2" * 64,
            }
        },
        distributions={},
        triton={"missing": "unused"},
        cute_dsl={"missing": "unused"},
        cuda={
            "available": {
                "version": "13.0.48",
                "root": "/cuda",
                "nvcc": "/cuda/bin/nvcc",
                "include": "/cuda/include",
                "lib": "/cuda/lib",
                "stubs": "/cuda/lib/stubs",
            }
        },
        cudnn={"missing": "unused"},
        host_compiler={
            "available": {
                "path": "/opt/toolchain/bin/g++-13",
                "version": "gcc 13.3.0",
            }
        },
    )
    req = request.Request(
        kind="cuda",
        key="0" * 64,
        module="build",
        kernel=None,
        fields={},
        package=tmp_path,
        output=tmp_path / "out",
        target=request.Target.named("sm_100a"),
        jobs=1,
        cache=tmp_path / "pins",
        misses=tmp_path / "misses",
        toolchain=tc,
    )
    unit = cuda.Unit(source=tmp_path / "kernel.cu", standard="c++20")
    cmd = cuda.compile_command(req, unit, tmp_path / "kernel.o")
    assert cmd[0] == "/cuda/bin/nvcc"
    assert "-ccbin=/opt/toolchain/bin/g++-13" in cmd
