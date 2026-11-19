"""The pytest plugin of UniServe's Python tests.

pytest loads this module in every session of an environment that installs
``uniserve-testing`` (its ``pytest11`` entry point). It declares the options
the test directories read and the session fixtures every directory shares; a
directory's own fixtures stay in its ``conftest.py``. Which cases a run
selects is pytest's marker expression alone (``pyproject.toml``'s
``addopts`` deselects the GPU end-to-end cases unless a run names its own).

Options:

- ``--e2e-devices``: the GPUs an end-to-end run may lease, as device indices;
  every GPU the driver reports by default (:mod:`uniserve_testing.devices`).
- ``--uniserve``: the executable every UniServe process of the run starts
  from; the environment's ``uniserve`` by default, or a wrapper that runs it
  under a tool, such as the sanitizer suite's.
- ``--serve-config``: a TOML file of options every test deployment's
  package states over its own, such as a run under compute-sanitizer
  states.
- ``--time-scale``: the factor every wait of an end-to-end case is stretched
  by, for a run whose processes run under a tool.
- ``--peer-host``: the second host of a two-host case, an ssh destination
  that has ``uniserve`` installed and whose host name this host resolves.

With pytest-xdist, ``-n auto`` starts one worker per GPU the run may lease
(:func:`pytest_xdist_auto_num_workers`).
"""

from __future__ import annotations

import shutil
import sysconfig
import tomllib
from pathlib import Path

import pytest

from uniserve_testing.deployments import Settings
from uniserve_testing.devices import host_devices
from uniserve_testing.remote import RemoteHost


def pytest_addoption(parser: pytest.Parser) -> None:
    """Declare the options of UniServe's tests (module documentation)."""
    e2e = parser.getgroup("uniserve end-to-end")
    e2e.addoption(
        "--e2e-devices",
        type=_device_indices,
        default=None,
        help="the GPUs the end-to-end cases may lease, as comma-separated "
        "device indices; every GPU the driver reports when unset",
    )
    e2e.addoption(
        "--uniserve",
        type=Path,
        default=None,
        metavar="PATH",
        help="the executable every UniServe process of the run starts from, "
        "the environment's `uniserve` when unset: a wrapper that runs it "
        "under a tool",
    )
    e2e.addoption(
        "--serve-config",
        type=Path,
        default=None,
        metavar="FILE",
        help="a TOML file of options every test deployment's package "
        "states over its own",
    )
    e2e.addoption(
        "--time-scale",
        type=float,
        default=1.0,
        help="the factor every wait of an end-to-end case is stretched by",
    )
    e2e.addoption(
        "--peer-host",
        default=None,
        help="the second host of a two-host case: an ssh destination whose "
        "login has `uniserve` installed, and whose host name this host "
        "resolves as it resolves this host's",
    )
    e2e.addoption(
        "--mooncake-master",
        default=None,
        metavar="HOST:PORT",
        help="a running Mooncake master, the remote store of the cases that "
        "keep host blocks in one",
    )


def _device_indices(text: str) -> tuple[int, ...]:
    """The device indices of ``--e2e-devices``."""
    return tuple(int(index) for index in text.split(",") if index.strip())


#: The program the root project installs into its environment's scripts
#: directory: every UniServe process's executable.
EXECUTABLE = "uniserve"


def environment_program(name: str) -> Path:
    """The console program ``name`` of the environment that runs pytest.

    The repository's environment installs the ``uniserve`` executable into its
    scripts directory as the root project's binary; the tests run what that
    environment installed, never a build found elsewhere.

    Raises:
        pytest.UsageError: When the environment has no such program.
    """
    scripts = sysconfig.get_path("scripts")
    found = shutil.which(name, path=scripts)
    if found is None:
        raise pytest.UsageError(
            f"this environment has no `{name}` in {scripts}: install the "
            "root project into it (`uv sync --locked`)"
        )
    return Path(found)


@pytest.fixture(scope="session")
def uniserve(pytestconfig: pytest.Config) -> Path:
    """The ``uniserve`` executable the run starts its processes from:
    ``--uniserve``, else the environment's. A daemon starts its engines from
    its own image, so they run what the daemon runs.
    """  # noqa: D205
    stated = pytestconfig.getoption("uniserve")
    return (
        stated.resolve()
        if stated is not None
        else environment_program(EXECUTABLE)
    )


@pytest.fixture(scope="session")
def repository(pytestconfig: pytest.Config) -> Path:
    """The repository's root: pytest's root directory, which the root
    project's ``pyproject.toml`` declares.
    """  # noqa: D205
    return pytestconfig.rootpath


@pytest.fixture(scope="session")
def e2e_settings(pytestconfig: pytest.Config) -> Settings:
    """What the run's options state for every deployment of the run."""
    path = pytestconfig.getoption("serve_config")
    return Settings(
        time_scale=pytestconfig.getoption("time_scale"),
        config=tomllib.loads(path.read_text()) if path is not None else {},
    )


def _run_devices(config: pytest.Config) -> tuple[int, ...]:
    """The GPUs the run's cases may lease: ``--e2e-devices``, else every GPU
    NVML reports on this host.
    """  # noqa: D205
    stated = config.getoption("e2e_devices")
    return stated if stated is not None else host_devices()


@pytest.fixture(scope="session")
def run_devices(pytestconfig: pytest.Config) -> tuple[int, ...]:
    """The GPUs the run's cases may lease (:func:`_run_devices`)."""
    return _run_devices(pytestconfig)


# pytest-xdist calls this hook for `-n auto` and takes the first response, so
# this one runs before xdist's own (the host's CPU count); it is optional so
# that a session of an environment without pytest-xdist still loads the
# plugin.
@pytest.hookimpl(optionalhook=True, tryfirst=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int:
    """The worker count of ``pytest -n auto``: one per GPU the run may lease.

    Each end-to-end case serves on the GPUs it leases and blocks until they
    are free (:mod:`uniserve_testing.devices`), so one worker per leasable
    GPU lets the one-GPU cases fill every GPU, and a further worker could
    only wait for a lease while it holds a session of its own (a Build
    Server and the session's imports).
    """
    return len(_run_devices(config))


@pytest.fixture(scope="session")
def peer_host(pytestconfig: pytest.Config) -> RemoteHost:
    """The second host of a two-host case; the case is skipped when the run
    names none (``--peer-host``).
    """  # noqa: D205
    destination = pytestconfig.getoption("peer_host")
    if not destination:
        pytest.skip("a two-host case needs --peer-host")
    return RemoteHost.of(destination)


@pytest.fixture(scope="session")
def mooncake_master(pytestconfig: pytest.Config) -> str:
    """The Mooncake master a remote store case keeps its objects at
    (``kv_cache_config.mooncake.master``, ``host:port``): a service of the
    host the run names with ``--mooncake-master``; the case is skipped
    without one. The Storage Server's connector opens Mooncake Store's C API
    from the loader's default search path, where the Mooncake package
    installs it.
    """  # noqa: D205
    master = pytestconfig.getoption("mooncake_master")
    if master is None:
        pytest.skip("a remote store case needs --mooncake-master")
    return master
