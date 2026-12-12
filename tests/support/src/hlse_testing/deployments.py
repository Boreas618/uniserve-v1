"""The deployments an end-to-end case starts.

A case asks the ``deployments`` fixture (``tests/python/e2e/conftest.py``)
for a :class:`Deployments`, which writes each deployment's package
(:mod:`hlse_testing.packages`) into the case's directory, starts it with
``hlse serve <package>`` and stops it with the case:

- on the GPUs the case leases, which the daemon sees as ``cuda:0`` onwards
  (CUDA's device visibility, stated in its environment);
- with the run's cache directory (``XDG_CACHE_HOME``), where the base builds
  each deployment's module and the compile cache keeps its kernels, so the
  cases of a run build each crate and compile each kernel once;
- under a runtime directory of its own (``XDG_RUNTIME_DIR``, which the
  caller of an HLSE server creates and names), where its daemon serves
  the deployment's storage, for this deployment alone;
- with the persistent state of its deployments (``XDG_STATE_HOME``, which
  holds each deployment's revisions under the package directory's name) in
  the case's directory, so that no case starts from a revision another case
  left;
- with the run's options (``--serve-config``), and the waits stretched by
  its time scale;
- and retired with the case on every host it ran on, whether the case
  passed, failed or was interrupted: no process the case started there is
  left running and no GPU claim of its daemon is left held
  (:mod:`hlse_testing.retire`), so the GPUs are free once the case ends.

The daemon binds port 0 and reports what it bound in its readiness record
(:class:`hlse_testing.servers.Server`).
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from hlse_testing import packages, retire
from hlse_testing.devices import Lease
from hlse_testing.packages import Config, merged
from hlse_testing.remote import RemoteHost
from hlse_testing.servers import (
    Server,
    environment,
    launch,
)

#: The host memory a deployment's KV may take on each host unless its case
#: states it, in GiB (``kv_cache_config.host_gib``): its host tier's size,
#: or without a host tier the most its updates offload to the host. A case
#: shares its host with the cases that run beside it, and every case runs
#: its own Storage Server, which budgets the host's available storage as if
#: it were the host's only one, so a case cannot take the host's memory less
#: a measured reserve as a deployment that owns its hosts does: each takes a
#: bounded part, which concurrent cases together leave within the host.
HOST_CACHE_GIB = 16

#: How long a deployment's second host waits for its leader to end before
#: the case fails it, in seconds: it ends once the leader's connection
#: closes.
FOLLOWER_EXIT_S = 120.0

#: How long a process a stopped deployment left may take to end on SIGTERM
#: before it is killed, in seconds (:func:`hlse_testing.retire.retire`).
RETIRE_S = 60.0


@dataclasses.dataclass(frozen=True)
class Follower:
    """A deployment's second-host daemon: its runtime directory there, where
    its Storage Server's socket lies (``storage-server`` commands run there
    with ``XDG_RUNTIME_DIR`` set to it).
    """  # noqa: D205

    runtime: str


@dataclasses.dataclass(frozen=True)
class Settings:
    """What the run's options state for every deployment of the run: the
    wait scale (``--time-scale``), the options every package states over
    its own (``--serve-config``), and the compile roots the run's sessions
    share (``--compile-cache``, :func:`compile_roots`).
    """  # noqa: D205

    time_scale: float
    config: Mapping[str, Any]
    compile_cache: Path | None = None


# The compile roots this session states, by shared cache
# (:func:`compile_roots`).
_COMPILE_ROOTS: dict[Path, dict[str, Any]] = {}


def compile_roots(cache: Path) -> dict[str, Any]:
    """The ``builder_config`` of a deployment of this session under the
    run's shared compile cache `cache` (``--compile-cache``): one writable
    root there that every session of this host publishes into, named by the
    host, and every other root there read-only.

    The sessions of a run start their deployments at the same time, each in a
    worker of its own, and their deployments load mostly the same kernels.
    The builder serializes the compilation of one key across every process
    that publishes into one root (the root's ``.locks``) and seals the root's
    modules under the key the root itself holds (``.keys``,
    ``docs/configuration.md``, ``builder_config``), whichever process's cache
    directory it runs with. So the sessions that share one writable root
    compile each module once and each finds what another compiled, where
    roots of their own would have them compile every shared module once
    each. The other roots there, such as a root the runner links in from
    earlier runs, are read by their modules' content.

    The roots are read once per session and cache: a deployment the session
    states again (a restart of the same package, a rollback to it) states the
    same ``builder_config``, so its package is the one its revision records
    and the daemon serves that revision again instead of a new one. A root
    another session creates later is therefore not read by this session. A
    two-host case's second host serves the same paths on its own storage,
    which is why `cache` lies on this host's own storage.
    """  # noqa: D205
    roots = _COMPILE_ROOTS.get(cache)
    if roots is None:
        own = cache / os.uname().nodename
        own.mkdir(parents=True, exist_ok=True)
        others = sorted(
            str(root)
            for root in cache.iterdir()
            if root.is_dir() and root != own
        )
        roots = {"writable_root": str(own), "read_only_roots": others}
        _COMPILE_ROOTS[cache] = roots

    return {
        "writable_root": roots["writable_root"],
        "read_only_roots": list(roots["read_only_roots"]),
    }


def free_port() -> int:
    """A TCP port no listener of this host holds now, which the kernel picks."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("", 0))
        return int(probe.getsockname()[1])


def two_hosts(host: RemoteHost) -> dict[str, Any]:
    """The options of a deployment over this host, its leader, and `host`:
    both by the addresses each reaches the other at (``hosts``), and a join
    port of its own (``admin_config.join``), so that concurrent cases'
    leaders bind no port one another holds.
    """  # noqa: D205
    return {
        "hosts": [host.here, host.name],
        "admin_config": {"join": free_port()},
    }


@contextmanager
def runtime_directory(kept: Path | None = None) -> Iterator[Path]:
    """A runtime directory (``XDG_RUNTIME_DIR``) of the caller's own, whose
    deployments' logs are kept when the block ends.

    A daemon started under it serves its deployment's storage there, which
    ends with the daemon; the block's end keeps the logs the deployment's
    processes wrote beside their sockets in the directory `kept` when one is
    named (:func:`keep_server_logs`), and removes the runtime directory. A
    Unix socket's path holds at most 107 bytes, so the directory lies in the
    system's temporary directory.
    """  # noqa: D205
    runtime = Path(tempfile.mkdtemp(prefix="hlse-"))
    try:
        yield runtime
    finally:
        keep_server_logs(runtime, kept)
        shutil.rmtree(runtime, ignore_errors=True)


def deployments_under(runtime: Path) -> list[str]:
    """The deployments whose servers keep their sockets under the runtime
    directory `runtime`, by name.
    """  # noqa: D205
    directory = runtime / "hlse" / "deployments"
    if not directory.is_dir():
        return []
    return sorted(entry.name for entry in directory.iterdir() if entry.is_dir())


def storage_socket(runtime: Path, deployment: str | None = None) -> Path:
    """The socket of the Storage Server of `deployment` under the runtime
    directory `runtime`, or of its one deployment when unnamed.
    """  # noqa: D205
    if deployment is None:
        (deployment,) = deployments_under(runtime)
    return runtime / "hlse" / "deployments" / deployment / "storage-server.sock"


def storage_status(
    hlse: Path, runtime: Path, deployment: str | None = None
) -> dict | None:
    """The readiness record of the Storage Server of `deployment` (the one
    deployment under `runtime` when unnamed) serving under the runtime
    directory `runtime` (``storage-server status``), or ``None`` when none
    serves there.
    """  # noqa: D205
    if deployment is None and len(deployments_under(runtime)) != 1:
        return None
    responded = subprocess.run(
        [
            str(hlse),
            "storage-server",
            "status",
            "--socket",
            str(storage_socket(runtime, deployment)),
        ],
        env=environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    if responded.returncode != 0:
        return None
    return json.loads(responded.stdout)


def keep_server_logs(runtime: Path, kept: Path | None) -> None:
    """Copy the logs every deployment under `runtime` wrote beside its
    sockets into `kept`, when one is named.
    """  # noqa: D205
    if kept is None:
        return
    for deployment in deployments_under(runtime):
        kept.mkdir(parents=True, exist_ok=True)
        for log in storage_socket(runtime, deployment).parent.glob("*.log"):
            shutil.copy(log, kept / log.name)


class Deployments:
    """Starts a case's deployments (module documentation)."""

    def __init__(
        self,
        hlse: Path,
        cache: Path | None,
        settings: Settings,
        lease: Lease | None,
        directory: Path,
    ) -> None:
        """Deployments of the executable `hlse` with the run's cache
        directory `cache`, on the GPUs of `lease`, with their packages,
        state and logs under `directory`.
        """  # noqa: D205
        self.hlse = hlse
        self.cache = cache
        self.settings = settings
        self.lease = lease
        self.directory = directory
        #: The case's directory on this host's own storage, which holds its
        #: transfer calibration (:meth:`calibration`); made once one is
        #: measured.
        self.local: Path | None = None

    def run_config(self) -> dict[str, Any]:
        """The options every deployment of the run states over its own: the
        run's ``--serve-config``.
        """  # noqa: D205
        return dict(self.settings.config)

    def config(self, name: str, config: Config) -> dict[str, Any]:
        """The options of the deployment `name` of the run whose own
        options are `config`: the run's :meth:`run_config` over `config`,
        with the session's compile roots under the run's shared compile
        cache (:func:`compile_roots`) unless they state compile roots of
        their own.
        """  # noqa: D205
        del name
        stated = merged(config, self.run_config())
        if "mem_fraction_static" not in stated:
            stated["mem_fraction_static"] = 0.7
        cache = self.settings.compile_cache
        if cache is not None and "builder_config" not in stated:
            stated["builder_config"] = compile_roots(cache)
        return stated

    def package(
        self,
        name: str,
        config: Config,
        *,
        dependencies: Mapping[str, Any] | None = None,
        main: str | None = None,
        lock: Path | None = None,
    ) -> Path:
        """Write the package of the deployment `name` whose own options are
        `config` (:meth:`config`) into the case's directory, with
        `dependencies`, `main` and `lock` as
        :func:`hlse_testing.packages.write` takes them; its directory,
        whose name is the deployment's.
        """  # noqa: D205
        return packages.write(
            self.directory / name,
            self.config(name, config),
            dependencies=dependencies,
            main=main,
            lock=lock,
        )

    def environment(self, runtime: Path) -> dict[str, str]:
        """The environment of a daemon under the runtime directory
        `runtime`: on the leased GPUs, with the case's own state directory,
        and with the run's cache directory, where the base builds the
        deployments' modules and compiles their kernels.
        """  # noqa: D205
        declared = {
            "XDG_RUNTIME_DIR": str(runtime),
            "XDG_STATE_HOME": str(self.directory / "state"),
        }
        if self.cache is not None:
            declared["XDG_CACHE_HOME"] = str(self.cache)
        if self.lease is not None:
            declared["CUDA_VISIBLE_DEVICES"] = self.lease.visible
        return environment(**declared)

    @contextmanager
    def serve(
        self,
        config: Config,
        *,
        timeout_s: float | None = None,
        name: str = "server",
        log: str | None = None,
        serving: bool = True,
        host_gib: int | None = HOST_CACHE_GIB,
        runtime: Path | None = None,
        calibration: Path | None = None,
        dependencies: Mapping[str, Any] | None = None,
        main: str | None = None,
        lock: Path | None = None,
        variables: Mapping[str, str] | None = None,
    ) -> Iterator[Server]:
        """Serve the deployment `name` of the options `config` until the
        block ends, once its readiness record states it serves (with
        `serving` unset, once it states its listeners, for a leader whose
        members join it next: :meth:`follower`).

        Args:
            config: The deployment's own options, its ``model`` among them.
            timeout_s: A bound on its start, in seconds (scaled); none by
                default: the server states its record or ends.
            name: The deployment's name: its package's directory in the
                case's directory, and its log's (``<name>.log``) unless
                `log` names it. A case that starts the same deployment
                again under one runtime directory names it alike each
                time, so that the start finds the revisions its earlier
                start recorded under that name.
            log: The name of this start's log in the case's directory
                (``<log>.log``), for a case that starts one deployment more
                than once and keeps each start's log.
            serving: Whether to wait for its serving record.
            host_gib: The host memory its KV may take on each host, in GiB
                (:data:`HOST_CACHE_GIB`); ``None`` for a case whose
                `config` states ``kv_cache_config.host_gib`` or sizes its
                host tier by ``host_ratio``.
            runtime: A runtime directory the caller owns
                (:func:`runtime_directory`), for a case that reads a
                deployment's Storage Server or starts the deployment again
                beside the one it left; a fresh one by default.
            calibration: The transfer calibration its Storage Server copies
                by (:meth:`calibration`), for a deployment that transfers;
                without one its Storage Server's Transfer Server creates
                device storage but copies over no path.
            dependencies: The package's ``[dependencies]``, for a deployment
                composed of packages (its model, its kernels).
            main: The package's ``src/main.rs``, which registers what its
                dependencies implement.
            lock: The lock file its dependencies resolve by, for a
                deployment whose dependencies pull registry crates.
            variables: Environment variables its processes run with
                beside :meth:`environment`'s, for a case that states one
                the server reads (``HLSE_MEDIA_BIN``).

        The yielded server's ``package`` is the package's directory.
        """  # noqa: D205
        sized: dict[str, Any] = (
            {"kv_cache_config": {"host_gib": host_gib}}
            if host_gib is not None
            else {}
        )
        if calibration is not None:
            sized = merged(
                sized,
                {"storage_config": {"transfer_calibration": str(calibration)}},
            )
        package = self.package(
            name,
            merged(config, sized),
            dependencies=dependencies,
            main=main,
            lock=lock,
        )
        with ExitStack() as owned:
            # A runtime directory the case made for this start holds nothing
            # but what this start runs, all of which ends with it; one the
            # caller owns may keep a process the caller reads after the stop
            # (its Storage Server), which the caller retires.
            owns_runtime = runtime is None
            if runtime is None:
                runtime = owned.enter_context(
                    runtime_directory(self.directory / f"{name}.storage")
                )
            server = launch(
                [str(self.hlse), "serve", str(package)],
                self.directory / f"{log or name}.log",
                {**self.environment(runtime), **(variables or {})},
                scale=self.settings.time_scale,
                package=package,
                runtime=runtime,
            )
            # The callbacks run in reverse: the server stops, then what it
            # left is retired, before its runtime directory is removed.
            owned.callback(
                retire.retire,
                str(runtime) if owns_runtime else None,
                daemons=(server.process.pid,),
                bound_s=server.scaled(RETIRE_S),
            )
            owned.callback(server.stop)
            if serving:
                server.wait("serving", timeout_s)
            else:
                # A leader serves once the deployment's other nodes joined
                # it (:meth:`follower`).
                server.wait("listening", timeout_s)
            yield server

    def calibration(self) -> Path:
        """The transfer calibration of the case's GPUs and this host's
        storage, which ``hlse storage-server calibrate`` measures on the
        leased GPUs, once per case, for a deployment of this host that names
        it.

        It lies in a directory of the case's own in the system's temporary
        directory, which is the host's own, rather than in the case's
        directory, which may lie on storage other hosts mount. A deployment
        over two hosts names none: each host's Storage Server measures its
        own, with the READs from the other host
        (``storage_config.transfer_calibration``). :meth:`close` removes it.
        """  # noqa: D205
        if self.local is None:
            self.local = Path(tempfile.mkdtemp(prefix="hlse-calibration-"))
        calibration = self.local / "transfer-calibration.json"
        if not calibration.exists():
            declared = {}
            if self.lease is not None:
                declared["CUDA_VISIBLE_DEVICES"] = self.lease.visible
            subprocess.run(
                [
                    str(self.hlse),
                    "storage-server",
                    "calibrate",
                    "--output",
                    str(calibration),
                ],
                env=environment(**declared),
                check=True,
            )
        return calibration

    def close(self) -> None:
        """Remove what the case's deployments keep on this host outside the
        case's directory: the transfer calibration (:meth:`calibration`).
        """  # noqa: D205
        if self.local is not None:
            shutil.rmtree(self.local, ignore_errors=True)
            self.local = None

    @contextmanager
    def follower(
        self,
        host: RemoteHost,
        leader: Server,
        *,
        timeout_s: float | None = None,
        devices: Sequence[int] | None = None,
        killed: bool = False,
        name: str = "follower",
    ) -> Iterator[Follower]:
        """The daemon of a deployment's second host, serving the package of
        `leader` there until the block ends.

        `leader` is a leader started with ``serving=False`` whose package
        lists this host and `host` (:func:`two_hosts`): the second host's
        daemon finds itself in the package's ``hosts`` by its host name and
        joins the leader at the first host's ``admin_config.join``, and the
        leader serves once it joined (within `timeout_s` seconds, scaled,
        when stated), which this waits for before the block begins. Each
        host resolves the other's name (:func:`two_hosts`).

        The second host serves a copy of the leader's package, in a package
        directory of the same name, whose options it reads (its ``hosts``,
        join port and storage settings); its engines build the deployment's
        module from the copy of the module's source the leader sends it.
        Its daemon runs on `devices` of the host (the run's ``--peer-devices``
        without them, every GPU of the host without those) under a runtime
        directory of its own there, which also holds its state directory,
        where its Storage Server keeps the host's own transfer calibration,
        READs from the leader's host included. On exit the leader stops first;
        the daemon ends when the leader's connection closes, which this
        waits for, and a daemon that outlives its leader fails the case, as
        does a process of it that did not exit with status 0, such as a main
        process that ended by a signal in its close; a case that kills a
        process of the second host itself states it (`killed`), and the kills
        (``SIGKILL``) are not counted then. However the block ends, the
        second host is retired before it returns: every process under the
        daemon's runtime directory there has ended and no GPU claim of them
        is held (:meth:`RemoteHost.retire`), the daemon's own among them when
        it outlived its leader.
        Its log is ``<name>.log`` in the case's directory.
        """  # noqa: D205
        assert leader.package is not None, "the leader serves no package"
        with ExitStack() as owned:
            runtime = owned.enter_context(host.runtime_directory())
            # The second host serves a copy of the leader's package, a crate
            # its daemon reads its own options from.
            package = f"{runtime}/{leader.package.name}"
            for relative, path in leader.package_files():
                host.run("mkdir", "-p", f"{package}/{relative.parent}")
                host.write(f"{package}/{relative}", path.read_text())
            declared = {
                "XDG_RUNTIME_DIR": runtime,
                "XDG_STATE_HOME": f"{runtime}/state",
            }
            devices = host.devices if devices is None else devices
            if devices is not None:
                declared["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, devices))
            log = self.directory / f"{name}.log"
            member = host.start(
                host.hlse("serve", package),
                log,
                environment=declared,
            )
            owned.callback(
                stop_remote_servers, host, runtime, leader.package.name
            )
            try:
                leader.wait("serving", timeout_s)
                yield Follower(runtime=runtime)
            finally:
                leader.stop()
                try:
                    member.wait(timeout=leader.scaled(FOLLOWER_EXIT_S))
                except subprocess.TimeoutExpired:
                    outlived = True
                else:
                    outlived = False
                # The ssh connection's end is not the daemon's: the daemon,
                # and whatever it started there, is retired on the host
                # itself, and only then does the connection end.
                left = host.retire(runtime, bound_s=leader.scaled(RETIRE_S))
                member.kill()
                member.wait()
                if outlived:
                    raise AssertionError(
                        "the second host's daemon outlived its leader; "
                        f"retired its processes {left}"
                    )
            failed = [
                status
                for status in failed_exits(log)
                if not (killed and status.startswith(KILLED_STATUS))
            ]
            assert not failed, (
                f"a process of the second host's daemon failed: {failed}"
            )


# A daemon's report of a supervised process that ended, whatever its status
# (`backends/daemon/src/supervision/supervisor/mod.rs`): one line of its log,
# whose fields follow the message, the status (Rust's `ExitStatus` display,
# which holds spaces) before the reason, which is the line's last field and
# may be empty.
# Structured tracing fields follow `status=` as ` <name>=...` (currently
# `retire_reason=... reason=...`, previously `reason=...`). Rust's
# `ExitStatus` display never contains `=`, so stop at the next structured
# field or end of line.
PROCESS_ENDED = re.compile(
    r"a process ended .*\bstatus=(?P<status>[^=]+?)(?= [a-z_]+=|$)"
)

# The status of a process that exited normally.
NORMAL_STATUS = "exit status: 0"

# How the daemon states the status of a process a kill ended (Rust's
# `ExitStatus` display).
KILLED_STATUS = "signal: 9 (SIGKILL)"

# The terminal colours of a log line, which the pattern reads past.
COLOURS = re.compile(r"\x1b\[[0-9;]*m")


def failed_exits(log: Path) -> list[str]:
    """The statuses the daemon whose log is `log` reported for processes
    it supervised that did not exit with status 0, in the log's order.
    """  # noqa: D205
    text = log.read_text(encoding="utf-8", errors="replace")
    ended = (
        PROCESS_ENDED.search(COLOURS.sub("", line))
        for line in text.splitlines()
    )
    return [
        found["status"]
        for found in ended
        if found is not None and found["status"] != NORMAL_STATUS
    ]


def stop_remote_servers(
    host: RemoteHost, runtime: str, deployment: str
) -> None:
    """Stop the servers of the deployment `deployment` under the runtime
    directory `runtime` of `host`: its Storage Server with its ``stop``
    request.
    """  # noqa: D205
    under = (
        "env",
        f"XDG_RUNTIME_DIR={runtime}",
        *host.hlse("storage-server"),
    )
    try:
        host.run(*under, "status", "--deployment", deployment)
    except subprocess.CalledProcessError:
        pass
    else:
        host.run(*under, "stop", "--deployment", deployment)
