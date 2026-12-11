"""A change applied beside a case (:func:`hlse_testing.admin.changing`).

The ``hlse serve`` command is the external boundary here: a stand-in
executable prints what the command prints, rolling the change back on
``SIGINT`` as the command does (``docs/admin.md``, Updates).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from hlse_testing import admin, packages
from hlse_testing.servers import Server

pytestmark = pytest.mark.unit

#: How long the stand-in command keeps a change on trial unless
#: interrupted, in seconds: far longer than an interrupted change takes.
TRIAL_S = 600

#: The stand-in for ``hlse serve``: on trial until `TRIAL_S` passed or
#: ``SIGINT`` arrived, then the revision's record line of the outcome.
COMMAND = f"""#!{sys.executable}
import signal, sys, time

def rolled_back(*_):
    print("hlse: revision 2 rolled back", flush=True)
    sys.exit(1)

signal.signal(signal.SIGINT, rolled_back)
print("hlse: update 2: trial", flush=True)
# The package directory's name ends with the trial's seconds.
time.sleep(float(sys.argv[-1].rsplit("-", 1)[-1]))
print("hlse: revision 2 converged", flush=True)
"""


class BlockError(Exception):
    """What the case's block raises."""


def _server(tmp_path: Path, trial_s: float) -> Server:
    """A deployment whose command is the stand-in, at revision 1, its
    package's directory name stating the stand-in's trial `trial_s`.
    """  # noqa: D205
    command = tmp_path / "hlse"
    command.write_text(COMMAND)
    command.chmod(0o755)

    package = tmp_path / f"trial-{trial_s}"
    state = tmp_path / "state" / "hlse" / "deployments" / package.name
    packages.write(
        state / "revisions" / "1" / "source",
        {"model": "m", "mem_fraction_static": 0.7},
    )
    (state / "current").symlink_to(state / "revisions" / "1")
    # The record of the revision the change writes, which the command's
    # record line names by number.
    record = state / "revisions" / "2" / "revision.toml"
    record.parent.mkdir(parents=True)
    record.write_text('result = "stated by the record line"\n')

    # A server whose command is the stand-in, as a daemon this process
    # started states it.
    server = Server(
        subprocess.Popen([sys.executable, "-c", ""]),
        -1,
        None,
        executable=command,
        environment={"XDG_STATE_HOME": str(tmp_path / "state")},
        package=package,
    )
    server.process.wait()
    return server


def test_a_failed_block_rolls_the_change_back_at_once(tmp_path: Path):
    server = _server(tmp_path, TRIAL_S)

    began = time.monotonic()
    with pytest.raises(BlockError):
        with admin.changing(server, {"model": "other"}) as applied:
            raise BlockError

    # The block's failure interrupted the change, which rolled back, rather
    # than waiting for its trial to end.
    assert time.monotonic() - began < TRIAL_S / 10
    result = applied.result()
    assert result.code == 1
    assert "hlse: revision 2 rolled back" in result.output


def test_a_block_that_ends_leaves_the_change_to_end_by_itself(
    tmp_path: Path,
):
    server = _server(tmp_path, 2.0)

    with admin.changing(server, {"model": "other"}) as applied:
        pass

    result = applied.result()
    assert result.code == 0
    assert "hlse: revision 2 converged" in result.output


def test_admin_socket_identity_tracks_scm_rights_handoff_and_detects_rebind(
    tmp_path: Path,
):
    """In-place two-process switchover transfers the admin listening fd via
    ``SCM_RIGHTS`` from the initial child (`D1`) to its successor (`D2`), while
    the foreground supervisor shell keeps its PID. ``SO_PEERCRED`` + inode
    remain identical across the handoff even after `D1` exits, and change if
    `D2` unlinks and rebinds the socket instead.
    """  # noqa: D205
    admin_socket = tmp_path / "admin.sock"
    d1_script = """
import array, socket, sys

sock_path = sys.argv[1]
xfer_fd = int(sys.argv[2])
ready_fd = int(sys.argv[3])

listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
listener.bind(sock_path)
listener.listen(8)

# Notify parent that `admin.sock` is bound, then serve one pre-handoff probe.
ready = socket.socket(fileno=ready_fd)
ready.sendall(b"1")
conn, _ = listener.accept()
conn.close()

# Transfer the listening descriptor to D2 via SCM_RIGHTS and exit once parent
# confirms D2 has received it.
xfer = socket.socket(fileno=xfer_fd)
cmsg = (
    socket.SOL_SOCKET,
    socket.SCM_RIGHTS,
    array.array("i", [listener.fileno()]),
)
xfer.sendmsg([b"fd"], [cmsg])
assert ready.recv(1) == b"x"
listener.close()
xfer.close()
ready.close()
"""
    d2_script = """
import array, os, socket, sys

sock_path = sys.argv[1]
xfer_fd = int(sys.argv[2])
ctrl_fd = int(sys.argv[3])

xfer = socket.socket(fileno=xfer_fd)
cmsg_space = socket.CMSG_SPACE(array.array("i").itemsize)
_, ancdata, _, _ = xfer.recvmsg(16, cmsg_space)
fds = array.array("i")
for cmsg_level, cmsg_type, cmsg_data in ancdata:
    if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
        trimmed = len(cmsg_data) - (len(cmsg_data) % fds.itemsize)
        fds.frombytes(cmsg_data[:trimmed])
listener = socket.socket(fileno=fds[0])
xfer.close()

# Notify parent that the transferred listener is active, then serve one probe.
ctrl = socket.socket(fileno=ctrl_fd)
ctrl.sendall(b"r")
conn, _ = listener.accept()
conn.close()
assert ctrl.recv(1) == b"u"
listener.close()

# Rebind the path from D2 to prove a non-handoff rebind changes socket identity.
os.unlink(sock_path)
rebound = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
rebound.bind(sock_path)
rebound.listen(8)
ctrl.sendall(b"b")
conn, _ = rebound.accept()
conn.close()
rebound.close()
ctrl.close()
"""
    xfer_d1, xfer_d2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p_d1, c_d1 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    p_d2, c_d2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    server = Server(
        subprocess.Popen([sys.executable, "-c", ""]),
        -1,
        None,
    )
    server.record = {
        "pid": os.getpid(),
        "endpoints": {"admin": f"unix://{admin_socket}"},
    }
    server.process.wait()
    d1: subprocess.Popen[bytes] | None = None
    d2: subprocess.Popen[bytes] | None = None
    try:
        d1 = subprocess.Popen(
            [
                sys.executable,
                "-c",
                d1_script,
                str(admin_socket),
                str(xfer_d1.fileno()),
                str(c_d1.fileno()),
            ],
            pass_fds=(xfer_d1.fileno(), c_d1.fileno()),
        )
        d2 = subprocess.Popen(
            [
                sys.executable,
                "-c",
                d2_script,
                str(admin_socket),
                str(xfer_d2.fileno()),
                str(c_d2.fileno()),
            ],
            pass_fds=(xfer_d2.fileno(), c_d2.fileno()),
        )
        assert p_d1.recv(1) == b"1"

        before = admin.admin_socket_identity(server)
        listener_pid, before_inode = before
        assert listener_pid == d1.pid
        assert admin.parent_pid(listener_pid) == os.getpid()

        # Once D2 receives the fd via SCM_RIGHTS, tell D1 to exit.
        assert d2.pid != d1.pid
        assert admin.parent_pid(d2.pid) == os.getpid()
        assert p_d2.recv(1) == b"r"
        p_d1.sendall(b"x")
        assert d1.wait(timeout=5.0) == 0

        # After D1 exited, D2 serves the transferred fd with identical identity.
        after_handoff = admin.admin_socket_identity(server)
        assert after_handoff == before
        assert after_handoff == (d1.pid, before_inode)

        # After D2 unlinks and rebinds `admin.sock`, identity changes to D2.
        p_d2.sendall(b"u")
        assert p_d2.recv(1) == b"b"
        after_rebind = admin.admin_socket_identity(server)
        assert after_rebind != before
        assert after_rebind[0] == d2.pid
        assert d2.wait(timeout=5.0) == 0
    finally:
        for sock in (xfer_d1, xfer_d2, p_d1, c_d1, p_d2, c_d2):
            sock.close()
        for proc in (d1, d2):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
