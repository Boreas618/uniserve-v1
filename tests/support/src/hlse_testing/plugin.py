"""The pytest plugin of HLSE's Python tests.

pytest loads this module in every session of an environment that installs
``hlse-testing`` (its ``pytest11`` entry point). It declares the options
the test directories read and the session fixtures every directory shares; a
directory's own fixtures stay in its ``conftest.py``. Which cases a run
selects is pytest's marker expression alone (``pyproject.toml``'s
``addopts`` deselects the GPU end-to-end cases unless a run names its own).

Options:

- ``--e2e-devices``: the GPUs an end-to-end run may lease, as device indices;
  every GPU the driver reports by default (:mod:`hlse_testing.devices`).
- ``--hlse``: the executable every HLSE process of the run starts
  from; the environment's ``hlse`` by default, or a wrapper that runs it
  under a tool, such as the sanitizer suite's.
- ``--serve-config``: a TOML file of options every test deployment's
  package states over its own, such as a run under compute-sanitizer
  states.
- ``--time-scale``: the factor every wait of an end-to-end case is stretched
  by, for a run whose processes run under a tool.
- ``--cache-dir``: the run's cache directory (``XDG_CACHE_HOME`` of every
  daemon of the run), which a runner keeps across runs of one build so their
  deployments' package modules are built once; a directory of this run's
  temporary files when unset.
- ``--compile-cache``: a directory of compile roots the run's sessions share
  (:func:`hlse_testing.deployments.compile_roots`): the sessions of a host
  publish into one root there and read every other root read-only.
- ``--peer-devices``: the GPUs of the second host its daemon runs on, as
  device indices; every GPU of that host by default.
- ``--peer-host``: the second host of a two-host case, an ssh destination
  whose host name this host resolves and which runs the run's executable at
  the path it lies at here.
- ``--etcd`` and ``--dynamo-python``: a running etcd's client endpoint and
  the Python interpreter of an environment that installs NVIDIA Dynamo
  (``ai-dynamo``), which the Dynamo cases register their worker with and run
  Dynamo's frontend and planner connector by.

With pytest-xdist, ``-n auto`` starts one worker per GPU the run may lease
(:func:`pytest_xdist_auto_num_workers`).
"""

from __future__ import annotations

import shutil
import signal
import sysconfig
import tomllib
from pathlib import Path

import pytest

from hlse_testing.deployments import Settings
from hlse_testing.devices import host_devices
from hlse_testing.remote import RemoteHost


def pytest_addoption(parser: pytest.Parser) -> None:
    """Declare the options of HLSE's tests (module documentation)."""
    e2e = parser.getgroup("hlse end-to-end")
    e2e.addoption(
        "--e2e-devices",
        type=_device_indices,
        default=None,
        help="the GPUs the end-to-end cases may lease, as comma-separated "
        "device indices; every GPU the driver reports when unset",
    )
    e2e.addoption(
        "--hlse",
        type=Path,
        default=None,
        metavar="PATH",
        help="the executable every HLSE process of the run starts from, "
        "the environment's `hlse` when unset: a wrapper that runs it "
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
        "--cache-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="the run's cache directory (XDG_CACHE_HOME of every daemon of "
        "the run) on this host's own storage, kept across runs of one build "
        "so their package modules are built once; a directory of this run's "
        "temporary files when unset",
    )
    e2e.addoption(
        "--compile-cache",
        type=Path,
        default=None,
        metavar="DIR",
        help="a directory on this host's own storage whose compile roots the "
        "run's sessions share: the sessions of this host publish the kernels "
        "their deployments compile into one root there and read every other "
        "root there read-only; each deployment's own when unset",
    )
    e2e.addoption(
        "--peer-host",
        default=None,
        help="the second host of a two-host case: an ssh destination that "
        "mounts the run's executable and this repository at the paths they "
        "lie at here, and whose host name this host resolves as it resolves "
        "this host's",
    )
    e2e.addoption(
        "--peer-devices",
        type=_device_indices,
        default=None,
        help="the GPUs of the second host a two-host case's daemon there runs "
        "on, as comma-separated device indices, which it sees as cuda:0 "
        "onwards; every GPU of that host when unset",
    )
    e2e.addoption(
        "--mooncake-master",
        default=None,
        metavar="HOST:PORT",
        help="a running Mooncake master, the remote store of the cases that "
        "keep host blocks in one",
    )
    e2e.addoption(
        "--etcd",
        default=None,
        metavar="HOST:PORT",
        help="a running etcd's client endpoint, which serves its JSON gateway: "
        "the discovery store of the Dynamo cases",
    )
    e2e.addoption(
        "--dynamo-python",
        type=Path,
        default=None,
        metavar="PATH",
        help="the Python interpreter of an environment that installs NVIDIA "
        "Dynamo (`ai-dynamo`), which runs the Dynamo cases' frontend and "
        "planner connector",
    )


def _device_indices(text: str) -> tuple[int, ...]:
    """The device indices of ``--e2e-devices``."""
    return tuple(int(index) for index in text.split(",") if index.strip())


#: The program the root project installs into its environment's scripts
#: directory: every HLSE process's executable.
EXECUTABLE = "hlse"


def environment_program(name: str) -> Path:
    """The console program ``name`` of the environment that runs pytest.

    The repository's environment installs the ``hlse`` executable into its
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
def hlse(pytestconfig: pytest.Config) -> Path:
    """The ``hlse`` executable the run starts its processes from:
    ``--hlse``, else the environment's. A daemon starts its engines from
    its own image, so they run what the daemon runs.
    """  # noqa: D205
    stated = pytestconfig.getoption("hlse")
    return (
        stated.resolve()
        if stated is not None
        else environment_program(EXECUTABLE)
    )


def pytest_configure(config: pytest.Config) -> None:
    """Refuses a session that pytest rooted outside the tests it runs.

    pytest chooses the session's root directory before it loads this plugin,
    so it reads the value of an option it does not know yet, such as
    ``--hlse PATH`` or ``--serve-config PATH``, as a path, and the first
    configuration file above that path roots the session. A program built in
    another checkout's ``target`` would root a run of this checkout's tests
    in that checkout, whose configuration the session would read and whose
    packages its cases would serve (:func:`repository`).

    Raises:
        pytest.UsageError: A test path the run names lies outside the root
            directory; the message states the remedy.
    """
    root = config.rootpath.resolve()
    invoked = config.invocation_params.dir
    for arg in config.args:
        tested = (invoked / arg.split("::")[0]).resolve()
        if tested.exists() and not tested.is_relative_to(root):
            raise pytest.UsageError(
                f"pytest rooted this session at {root}, which does not hold "
                f"{tested}: pass --rootdir=<the checkout of the tests>, or "
                "state each path option as --option=PATH"
            )


class Terminated(KeyboardInterrupt):
    """The session was asked to end (``SIGTERM``, ``SIGHUP``)."""


def _terminate(number: int, _frame: object) -> None:
    """End the session as an interruption does, once: the case in progress
    unwinds, so each deployment it started stops and is retired on every
    host (:mod:`hlse_testing.deployments`), and a second request while
    it does so is ignored rather than cutting the retirement short.
    """  # noqa: D205
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    raise Terminated(f"the session received {signal.Signals(number).name}")


@pytest.hookimpl(tryfirst=True)
def pytest_sessionstart(session: pytest.Session) -> None:
    """Ends the session on ``SIGTERM`` or ``SIGHUP`` as on an interruption.

    Python's default for both ends the process at once, which leaves every
    server the case started running, on this host and on a second host,
    with its GPUs claimed; a runner that holds GPU locks for the session
    (a ``timeout`` around it, a ``kill`` of it) then releases them over GPUs
    still in use. Ended this way, the session returns only once its cases'
    deployments are retired, so whoever waits for it may release the GPUs.
    """
    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGHUP, _terminate)


@pytest.fixture(scope="session")
def repository(pytestconfig: pytest.Config) -> Path:
    """The repository's root: pytest's root directory, which the root
    project's ``pyproject.toml`` declares and which holds the tests the run
    names (:func:`pytest_configure`).
    """  # noqa: D205
    return pytestconfig.rootpath


@pytest.fixture(scope="session")
def e2e_settings(pytestconfig: pytest.Config) -> Settings:
    """What the run's options state for every deployment of the run."""
    path = pytestconfig.getoption("serve_config")
    return Settings(
        time_scale=pytestconfig.getoption("time_scale"),
        config=tomllib.loads(path.read_text()) if path is not None else {},
        compile_cache=pytestconfig.getoption("compile_cache"),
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
    are free (:mod:`hlse_testing.devices`), so one worker per leasable
    GPU lets the one-GPU cases fill every GPU, and a further worker could
    only wait for a lease while it holds a session of its own (a Build
    Server and the session's imports).
    """
    return len(_run_devices(config))


@pytest.fixture(scope="session")
def peer_host(pytestconfig: pytest.Config, hlse: Path) -> RemoteHost:
    """The second host of a two-host case, which runs the run's executable
    `hlse` at the same path; the case is skipped when the run names none
    (``--peer-host``).
    """  # noqa: D205
    destination = pytestconfig.getoption("peer_host")
    if not destination:
        pytest.skip("a two-host case needs --peer-host")
    return RemoteHost.of(
        destination, hlse, pytestconfig.getoption("peer_devices")
    )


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


@pytest.fixture(scope="session")
def etcd(pytestconfig: pytest.Config) -> str:
    """The etcd a Dynamo case registers its worker in, ``host:port`` of its
    client endpoint, where its JSON gateway serves too: a service of the host
    the run names with ``--etcd``; the case is skipped without one.
    """  # noqa: D205
    endpoint = pytestconfig.getoption("etcd")
    if endpoint is None:
        pytest.skip("a Dynamo case needs --etcd")
    return endpoint


@pytest.fixture(scope="session")
def dynamo_python(pytestconfig: pytest.Config) -> Path:
    """The interpreter a Dynamo case runs Dynamo's frontend
    (``python -m dynamo.frontend``) and planner connector with
    (``--dynamo-python``); the case is skipped without one.
    """  # noqa: D205
    interpreter = pytestconfig.getoption("dynamo_python")
    if interpreter is None:
        pytest.skip("a Dynamo case needs --dynamo-python")
    return interpreter
