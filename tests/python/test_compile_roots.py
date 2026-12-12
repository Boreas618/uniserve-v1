"""The compile roots the sessions of a run share (``--compile-cache``)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from hlse_testing.deployments import Deployments, Settings

pytestmark = pytest.mark.unit


def _deployments(directory: Path, cache: Path | None) -> Deployments:
    """The deployments of a case under `directory`, in a run whose shared
    compile cache is `cache`.
    """  # noqa: D205
    settings = Settings(time_scale=1.0, config={}, compile_cache=cache)
    return Deployments(Path("hlse"), None, settings, None, directory)


def test_the_sessions_of_a_host_publish_into_one_root_and_read_the_others(
    tmp_path: Path,
):
    cache = tmp_path / "modules"
    other = cache / "another-host"
    other.mkdir(parents=True)

    config = _deployments(tmp_path, cache).config("server", {"model": "m"})
    roots = config["builder_config"]

    # The writable root is a directory of the cache, and every other root
    # there is read alone.
    own = Path(roots["writable_root"])
    assert own.parent == cache
    assert own.is_dir()
    assert own != other
    assert roots["read_only_roots"] == [str(other)]

    # Another session of this host, a worker process of the run, publishes
    # into the same root, so a module one session compiled is one the other
    # finds.
    sibling = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys, pathlib\n"
            "from hlse_testing.deployments import compile_roots\n"
            "print(json.dumps(compile_roots(pathlib.Path(sys.argv[1]))))",
            str(cache),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(sibling.stdout)["writable_root"] == str(own)


def test_a_deployment_stated_again_states_the_same_roots(tmp_path: Path):
    cache = tmp_path / "modules"
    cache.mkdir()
    deployments = _deployments(tmp_path, cache)
    first = deployments.config("server", {"model": "m"})

    # Another session of the run creates its root after this session's
    # first deployment: the same deployment stated again (a restart of the
    # same package) states the same package.
    (cache / "another-host-2").mkdir()
    again = deployments.config("server", {"model": "m"})

    assert again == first


def test_compile_roots_a_case_states_are_its_own(tmp_path: Path):
    stated = {"builder_config": {"writable_root": str(tmp_path / "shipped")}}

    deployments = _deployments(tmp_path, tmp_path / "modules")
    config = deployments.config("server", stated)

    assert config["builder_config"] == stated["builder_config"]


def test_a_run_without_a_shared_cache_leaves_each_deployment_its_own(
    tmp_path: Path,
):
    config = _deployments(tmp_path, None).config("server", {"model": "m"})

    assert "builder_config" not in config
