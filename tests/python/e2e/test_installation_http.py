"""An installation serves the README's chat quickstart without the checkout.

This test unpacks the source release of the checkout's ``HEAD`` (its
``git archive``) into a fresh environment as the README installs it, removes
the unpacked source, and serves the README's chat quickstart package on a GPU.
An executable that read the checkout it was built from fails here, since that
source was removed.

The installation builds the executables in release mode, in the caller's
``CARGO_TARGET_DIR`` when it names one, and its compile environment is
created inside it on the first kernel compile: run the module with
``--basetemp`` on a host-local disk.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from hlse_testing.assets import CHECKPOINTS
from hlse_testing.deployments import HOST_CACHE_GIB, runtime_directory
from hlse_testing.devices import Lease
from hlse_testing.servers import environment, launch

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(scope="module")
def prefix(repository: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Install the checkout's ``HEAD`` source archive into a fresh virtual
    environment, remove the unpacked source, and prefetch sysroot crates.
    """  # noqa: D205
    work = tmp_path_factory.mktemp("installation")
    source = work / "source"
    source.mkdir()
    archive = subprocess.run(
        ["git", "-C", str(repository), "archive", "--format=tar", "HEAD"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["tar", "-xf", "-", "-C", str(source)],
        input=archive.stdout,
        check=True,
    )
    installed = work / "env"
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(installed)],
        check=True,
    )
    # The README's command: the build runs isolated, in an environment of
    # the backend `pyproject.toml` declares (`[build-system]`), since the
    # fresh environment holds no build backend of its own.
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(installed / "bin" / "python"),
            str(source),
        ],
        env=dict(os.environ),
        check=True,
    )
    shutil.rmtree(source)
    sysroot = subprocess.run(
        [str(installed / "bin" / "hlse"), "sysroot"],
        env=environment(),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    subprocess.run(
        ["cargo", "fetch", "--manifest-path", f"{sysroot}/Cargo.toml"],
        check=True,
    )
    return installed


@pytest.fixture
def quickstart() -> Iterator[Path]:
    """A directory outside every Cargo workspace, where the quickstart's
    ``cargo new`` makes a package of its own: the test's directory lies in
    the checkout, whose workspace ``cargo new`` would add the package to.
    """  # noqa: D205
    directory = Path(tempfile.mkdtemp(prefix="hlse-quickstart-"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_the_chat_quickstart_serves(
    prefix: Path,
    quickstart: Path,
    cache: Path,
    lease: Lease,
    tmp_path: Path,
) -> None:
    """The README's chat package, served by the installation on a GPU,
    answers a chat completion with the tokens it generated.
    """  # noqa: D205
    # The README's package, with the text cases' checkpoint, its client API
    # on a free port and its host tier sized as every case's, so that cases
    # share the host.
    subprocess.run(
        ["cargo", "new", "--quiet", "--vcs", "none", "qwen3"],
        cwd=quickstart,
        check=True,
    )
    package = quickstart / "qwen3"
    manifest = package / "Cargo.toml"
    manifest.write_text(
        manifest.read_text()
        + "\n[package.metadata.hlse]\n"
        + f'model = "{CHECKPOINTS["qwen3"].model}"\n'
        + "mem_fraction_static = 0.7\n"
        + 'admin_config = { host = "127.0.0.1", port = 0 }\n'
        + f"kv_cache_config = {{ host_gib = {HOST_CACHE_GIB} }}\n"
    )

    with runtime_directory(tmp_path / "storage") as runtime:
        server = launch(
            [str(prefix / "bin" / "hlse"), "serve", str(package)],
            tmp_path / "server.log",
            environment(
                XDG_RUNTIME_DIR=str(runtime),
                XDG_STATE_HOME=str(tmp_path / "state"),
                XDG_CACHE_HOME=str(cache),
                CUDA_VISIBLE_DEVICES=lease.visible,
            ),
        )
        try:
            server.wait("serving")
            # The name the deployment serves its model by, as a client
            # finds it.
            served = httpx.get(f"{server.base_url}/v1/models", timeout=30)
            served.raise_for_status()
            response = httpx.post(
                f"{server.base_url}/v1/chat/completions",
                json={
                    "model": served.json()["data"][0]["id"],
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 16,
                },
                timeout=300,
            )
        finally:
            server.stop()

    # A reasoning model's first tokens may all be reasoning, which the
    # message states apart from its content: the completion is judged by the
    # tokens its usage counts.
    assert response.status_code == 200, response.text
    completion = response.json()
    assert completion["choices"], completion
    assert completion["usage"]["completion_tokens"] > 0, completion
