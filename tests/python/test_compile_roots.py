"""The compile roots the sessions of a run share (``--compile-cache``)."""

from __future__ import annotations

from pathlib import Path

import pytest
from evoserve_testing.deployments import Deployments, Settings

pytestmark = pytest.mark.unit


def _deployments(directory: Path, cache: Path | None) -> Deployments:
    """The deployments of a case under `directory`, in a run whose shared
    compile cache is `cache`.
    """  # noqa: D205
    settings = Settings(time_scale=1.0, config={}, compile_cache=cache)
    return Deployments(Path("evoserve"), None, settings, None, directory)


def test_a_session_publishes_into_its_own_root_and_reads_the_others(
    tmp_path: Path,
):
    cache = tmp_path / "modules"
    other = cache / "another-host-1"
    other.mkdir(parents=True)

    config = _deployments(tmp_path, cache).config("server", {"model": "m"})
    roots = config["compile_config"]

    # The session's root is a directory of the cache that no other session
    # publishes into, and every other session's root is read alone.
    own = Path(roots["writable_root"])
    assert own.parent == cache
    assert own.is_dir()
    assert own != other
    assert roots["read_only_roots"] == [str(other)]

    # A later deployment of the session publishes into the same root.
    again = _deployments(tmp_path, cache).config("other", {})
    assert again["compile_config"]["writable_root"] == str(own)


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
    stated = {"compile_config": {"writable_root": str(tmp_path / "shipped")}}

    deployments = _deployments(tmp_path, tmp_path / "modules")
    config = deployments.config("server", stated)

    assert config["compile_config"] == stated["compile_config"]


def test_a_run_without_a_shared_cache_leaves_each_deployment_its_own(
    tmp_path: Path,
):
    config = _deployments(tmp_path, None).config("server", {"model": "m"})

    assert "compile_config" not in config
