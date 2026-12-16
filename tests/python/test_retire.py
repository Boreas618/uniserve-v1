"""Retiring what a deployment's daemon left on its host: its processes and
its GPU claims, which a case ends before it releases the host's GPUs.
"""  # noqa: D205

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from hlse_testing import retire

pytestmark = pytest.mark.unit

# A daemon's stand-in: it claims GPU `slot` of the registration file the way
# a daemon does (an open file description lock on the slot, which names its
# holder), ignores SIGTERM as a daemon stuck in its shutdown does, starts a
# child that inherits its environment as an engine does, and waits.
DAEMON = """
import ctypes, fcntl, os, signal, subprocess, sys

class Flock(ctypes.Structure):
    _fields_ = [("l_type", ctypes.c_short), ("l_whence", ctypes.c_short),
                ("l_start", ctypes.c_int64), ("l_len", ctypes.c_int64),
                ("l_pid", ctypes.c_int32)]

claims, slot = sys.argv[1], int(sys.argv[2])
signal.signal(signal.SIGTERM, signal.SIG_IGN)
fd = os.open(claims, os.O_RDWR | os.O_CREAT, 0o666)
lock = Flock(fcntl.F_WRLCK, 0, slot * 256, 256, 0)
# Linux `<asm-generic/fcntl.h>` UAPI constant; python-build-standalone may omit
# `fcntl.F_OFD_SETLK` even on Linux kernels that support OFD locks.
F_OFD_SETLK = getattr(fcntl, "F_OFD_SETLK", 37)
fcntl.fcntl(fd, F_OFD_SETLK, bytes(lock))
name = f"deployment case of user 0, daemon process {os.getpid()}".encode()
os.pwrite(fd, name.ljust(256, b"\\0"), slot * 256)
child_code = "import sys; print('ready', flush=True); sys.stdin.read()"
child = subprocess.Popen(
    [sys.executable, "-c", child_code],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)
assert child.stdout is not None and child.stdout.readline() == "ready\\n"
print("claimed", flush=True)
sys.stdin.read()
"""


def start_daemon(
    claims: Path, slot: int, runtime: str | None
) -> subprocess.Popen[str]:
    """A stand-in daemon under `runtime` (none: outside every runtime
    directory) that claimed GPU `slot` of `claims`, once it claimed it.
    """  # noqa: D205
    environment = dict(os.environ)
    environment.pop("XDG_RUNTIME_DIR", None)
    if runtime is not None:
        environment["XDG_RUNTIME_DIR"] = runtime
    daemon = subprocess.Popen(
        [sys.executable, "-c", DAEMON, str(claims), str(slot)],
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert daemon.stdout is not None
    assert daemon.stdout.readline() == "claimed\n"
    return daemon


@pytest.fixture
def claims(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The node's registration file, in the case's directory, with the
    waits for the kernel's release bounded for a case.
    """  # noqa: D205
    path = tmp_path / "hlse-gpus"
    monkeypatch.setattr(retire, "CLAIMS", path)
    monkeypatch.setattr(retire, "KILLED_S", 5.0)
    return path


def test_every_process_under_the_runtime_ends_and_its_claims_are_released(
    tmp_path: Path, claims: Path
) -> None:
    runtime = str(tmp_path / "runtime")
    daemon = start_daemon(claims, 2, runtime)
    # The daemon synchronized on its child before signaling readiness, so both
    # processes are already visible under the runtime directory.
    assert len(retire.processes(runtime)) == 2
    assert retire.claims([daemon.pid]) == [
        f"GPU 2: deployment case of user 0, daemon process {daemon.pid}"
    ]

    running = retire.retire(runtime, bound_s=0.5)

    daemon.wait(timeout=5)
    assert daemon.pid in running
    assert len(running) == 2
    assert retire.processes(runtime) == []
    assert retire.claims(running) == []


def test_a_claim_its_daemon_still_holds_fails_the_retirement(
    tmp_path: Path, claims: Path
) -> None:
    # A daemon outside the runtime directory (one the caller owns and ends
    # itself) that has not ended: its claim stays held, which the
    # retirement reports rather than returning over GPUs still claimed.
    daemon = start_daemon(claims, 0, None)
    try:
        with pytest.raises(RuntimeError, match="GPU claims outlived"):
            retire.retire(None, daemons=[daemon.pid], bound_s=0.5)
    finally:
        daemon.kill()
        daemon.wait()


def test_another_deployments_claim_is_not_waited_for(
    tmp_path: Path, claims: Path
) -> None:
    other = start_daemon(claims, 1, None)
    try:
        assert retire.retire(str(tmp_path / "runtime"), bound_s=0.5) == []
        assert retire.claims([other.pid]) != []
    finally:
        other.kill()
        other.wait()


def test_kill_oldest_engine_targets_only_matching_runtime(
    tmp_path: Path,
) -> None:
    """`kill_oldest_engine` kills strictly the oldest ``engine --launch``
    process under its own ``XDG_RUNTIME_DIR`` and leaves sibling runtimes
    untouched.
    """  # noqa: D205
    rt_a = str(tmp_path / "runtime-a")
    rt_b = str(tmp_path / "runtime-b")
    env_a = {**os.environ, "XDG_RUNTIME_DIR": rt_a}
    env_b = {**os.environ, "XDG_RUNTIME_DIR": rt_b}
    cmd = [
        sys.executable,
        "-c",
        "import sys; print('ready', flush=True); sys.stdin.read()",
        "engine",
        "--launch",
    ]
    first_a = subprocess.Popen(
        cmd, env=env_a, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert first_a.stdout is not None and first_a.stdout.readline() == "ready\n"
    second_a = subprocess.Popen(
        cmd, env=env_a, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert (
        second_a.stdout is not None and second_a.stdout.readline() == "ready\n"
    )
    other_b = subprocess.Popen(
        cmd, env=env_b, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert other_b.stdout is not None and other_b.stdout.readline() == "ready\n"
    try:
        assert retire.engine_processes(rt_a) == [first_a.pid, second_a.pid]
        assert retire.engine_processes(rt_b) == [other_b.pid]

        killed = retire.kill_oldest_engine(rt_a)
        assert killed == first_a.pid
        first_a.wait(timeout=5)
        assert first_a.returncode == -9
        assert second_a.poll() is None
        assert other_b.poll() is None
    finally:
        for proc in (first_a, second_a, other_b):
            if proc.poll() is None:
                proc.kill()
                proc.wait()
