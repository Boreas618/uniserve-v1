"""A change applied beside a case (:func:`hlse_testing.admin.changing`).

The ``hlse serve`` command is the external boundary here: a stand-in
executable prints what the command prints, rolling the change back on
``SIGINT`` as the command does (``docs/admin.md``, Updates).
"""

from __future__ import annotations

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
