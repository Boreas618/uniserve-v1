"""Retiring what a deployment's daemon leaves on its host.

A case owns the processes it starts and the GPUs their daemon claims: it is
done with a host only once every process it started there has ended and no
GPU of the host is claimed by them any more, so that whatever runs next on
those GPUs (the next case, or a runner's next step once it releases its GPU
locks) finds them free.

A daemon's processes are found by its runtime directory: the daemon runs with
``XDG_RUNTIME_DIR`` naming the runtime directory a case made for it, and
every process it starts (its engines, its Storage Server, the compilers they
run) inherits that variable. A daemon's GPU claims are the open file
description locks on its GPUs' slots in the node's registration file
(``backends/daemon/src/supervision/gpus.rs``), each slot naming its holder's
daemon process; the kernel releases them when the processes holding them end.

The module is also a program, which a case runs on the second host of a
two-host deployment, where the daemon it started lies (:func:`main`): it is
plain Python with no dependency, run by that host's ``python3`` from the
repository both hosts mount at one path.
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import signal
import sys
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path

#: The node's GPU registration file, in the system's temporary directory.
CLAIMS = Path(tempfile.gettempdir(), "hlse-gpus")

#: The bytes of one GPU's slot in :data:`CLAIMS`.
SLOT = 256

#: How long the processes may take to end after SIGKILL, and the claims to be
#: released after the processes ended, in seconds: the kernel's own work.
KILLED_S = 30.0

#: The interval at which the processes and claims are looked at again.
POLL_S = 0.2


class Flock(ctypes.Structure):
    """Linux's ``struct flock``, which ``F_GETLK`` fills in."""

    _fields_ = [
        ("l_type", ctypes.c_short),
        ("l_whence", ctypes.c_short),
        ("l_start", ctypes.c_int64),
        ("l_len", ctypes.c_int64),
        ("l_pid", ctypes.c_int32),
    ]


def processes(runtime: str) -> list[int]:
    """The processes of this host that run under the runtime directory
    `runtime`: those whose environment names it as ``XDG_RUNTIME_DIR``.

    A process whose environment cannot be read (one of another user, or one
    that ended meanwhile) is none of them: a case's processes are its user's.
    """  # noqa: D205
    entry = f"XDG_RUNTIME_DIR={runtime}".encode()
    found = []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit() or int(directory.name) == os.getpid():
            continue
        try:
            environment = (directory / "environ").read_bytes()
        except OSError:
            continue
        if entry in environment.split(b"\0"):
            found.append(int(directory.name))
    return found


def engine_processes(runtime: str) -> list[int]:
    """Engine main processes (`engine --launch`) running under `runtime`,
    ordered oldest-first by kernel process start time (`/proc/<pid>/stat`
    field 22).
    """  # noqa: D205
    dated: list[tuple[int, int]] = []
    for pid in processes(runtime):
        try:
            cmdline = (Path("/proc") / str(pid) / "cmdline").read_bytes()
            stat = (Path("/proc") / str(pid) / "stat").read_text()
        except OSError:
            continue
        args = cmdline.split(b"\0")
        if b"engine" not in args or b"--launch" not in args:
            continue
        # Field 22 (`starttime`) is index 19 after the closing `)` of comm.
        after_comm = stat.rsplit(")", 1)[-1].split()
        if len(after_comm) <= 19:
            continue
        dated.append((int(after_comm[19]), pid))
    dated.sort()
    return [pid for _, pid in dated]


def kill_oldest_engine(runtime: str) -> int:
    """Send SIGKILL to the oldest serving engine main process under `runtime`
    and return its PID.

    Raises:
        RuntimeError: When no engine main process runs under `runtime`.
    """  # noqa: D205
    engines = engine_processes(runtime)
    if not engines:
        raise RuntimeError(f"no engine main process runs under {runtime}")
    target = engines[0]
    os.kill(target, signal.SIGKILL)
    return target


def _probe_claim_slot(fd: int, start: int) -> tuple[int, str]:
    """Query one daemon GPU-claim slot via non-blocking ``F_GETLK`` and read
    its holder text.
    """  # noqa: D205
    query = Flock(fcntl.F_WRLCK, os.SEEK_SET, start, SLOT, 0)
    answer = Flock.from_buffer_copy(
        fcntl.fcntl(fd, fcntl.F_GETLK, bytes(query))
    )
    if answer.l_type == fcntl.F_UNLCK:
        return answer.l_type, ""
    name = os.pread(fd, SLOT, start).rstrip(b"\0").decode(errors="replace")
    return answer.l_type, name


def claims(daemons: Iterable[int]) -> list[str]:
    """The GPU claims of this host that the daemon processes `daemons` still
    hold, as their slots name them: each slot of :data:`CLAIMS` that is locked
    and names one of them.

    The query (``F_GETLK``) takes no lock, so it never refuses another
    deployment's claim.
    """  # noqa: D205
    holders = {f"daemon process {pid}" for pid in daemons}
    if not holders:
        return []
    try:
        file = CLAIMS.open("rb")
    except FileNotFoundError:
        return []
    held = []
    with file:
        size = os.fstat(file.fileno()).st_size
        for start in range(0, size, SLOT):
            lock_type, name = _probe_claim_slot(file.fileno(), start)
            if lock_type == fcntl.F_UNLCK:
                continue
            if any(name.endswith(holder) for holder in holders):
                held.append(f"GPU {start // SLOT}: {name}")
    return held


def _until(condition, bound_s: float) -> bool:
    """Whether `condition` holds within `bound_s` seconds."""
    deadline = time.monotonic() + bound_s
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_S)
    return True


def _signal(pids: Iterable[int], number: signal.Signals) -> None:
    for pid in pids:
        try:
            os.kill(pid, number)
        except ProcessLookupError:
            pass


def retire(
    runtime: str | None, *, daemons: Iterable[int] = (), bound_s: float
) -> list[int]:
    """End every process of this host under the runtime directory `runtime`
    (none for a runtime directory its caller owns, whose processes it ends
    itself) and wait until neither they nor the daemon processes `daemons`
    hold a GPU claim, and return the processes that were still running.

    The processes are sent SIGTERM, and those still running after `bound_s`
    seconds SIGKILL. A case whose daemon stopped cleanly finds none.

    Raises:
        RuntimeError: When a process outlives SIGKILL, or a claim its
            process's end did not release (:data:`KILLED_S`).
    """  # noqa: D205
    running = processes(runtime) if runtime is not None else []
    daemons = {*daemons, *running}
    if running:
        _signal(running, signal.SIGTERM)
        if not _until(lambda: not processes(runtime), bound_s):
            _signal(processes(runtime), signal.SIGKILL)
        if not _until(lambda: not processes(runtime), KILLED_S):
            left = processes(runtime)
            raise RuntimeError(
                f"processes under {runtime} outlived SIGKILL: {left}"
            )
    if not _until(lambda: not claims(daemons), KILLED_S):
        raise RuntimeError(
            f"GPU claims outlived their daemon's processes: {claims(daemons)}"
        )
    return running


def main(argv: list[str]) -> int:
    """CLI entry point for remote host process control:
    - ``retire.py RUNTIME BOUND_S``: :func:`retire` on this host, printing
      the processes that were still running;
    - ``retire.py --kill-oldest-engine RUNTIME``: :func:`kill_oldest_engine`,
      printing the killed engine PID.
    """  # noqa: D205
    if len(argv) == 2 and argv[0] == "--kill-oldest-engine":
        try:
            pid = kill_oldest_engine(argv[1])
        except RuntimeError as error:
            print(error, file=sys.stderr)
            return 1
        print(pid)
        return 0
    runtime, bound_s = argv
    try:
        running = retire(runtime, bound_s=float(bound_s))
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    print(" ".join(map(str, running)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
