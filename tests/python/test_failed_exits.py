"""The abnormal endings a two-host case reads from a daemon's log."""

from __future__ import annotations

from pathlib import Path

import pytest
from hlse_testing.deployments import failed_exits

pytestmark = pytest.mark.unit

# A daemon's log as it writes it, terminal colours included: the line each
# supervised process's end leaves, with its status, and the daemon's other
# lines. The status lines are captured from daemons' logs of GPU runs.
LOG = "\n".join(
    (
        "\x1b[0;36m(Daemon pid=2418265)\x1b[0m \x1b[32mINFO\x1b[0m "
        "\x1b[90m12-01 12:31:15\x1b[0m \x1b[90m[supervisor.rs:750]\x1b[0m "
        "a process ended \x1b[3mowner\x1b[0m\x1b[2m=\x1b[0mHead "
        "\x1b[3mgroup\x1b[0m\x1b[2m=\x1b[0mengine "
        "\x1b[3mrank\x1b[0m\x1b[2m=\x1b[0m0 "
        "\x1b[3mgeneration\x1b[0m\x1b[2m=\x1b[0m2 "
        "\x1b[3mstatus\x1b[0m\x1b[2m=\x1b[0mexit status: 0 "
        "\x1b[3mreason\x1b[0m\x1b[2m=\x1b[0m",
        "\x1b[0;36m(Daemon pid=3886481)\x1b[0m \x1b[32mINFO\x1b[0m "
        "\x1b[90m12-02 16:15:45\x1b[0m \x1b[90m[supervisor.rs:767]\x1b[0m "
        "a process ended \x1b[3mowner\x1b[0m\x1b[2m=\x1b[0mHead "
        "\x1b[3mgroup\x1b[0m\x1b[2m=\x1b[0mengine "
        "\x1b[3mrank\x1b[0m\x1b[2m=\x1b[0m0 "
        "\x1b[3mgeneration\x1b[0m\x1b[2m=\x1b[0m1 "
        "\x1b[3mstatus\x1b[0m\x1b[2m=\x1b[0mexit status: 1 "
        "\x1b[3mreason\x1b[0m\x1b[2m=\x1b[0mthe connection that asked for its "
        "launch closed",
        "(Daemon pid=7) INFO 12-04 01:02:03 [mod.rs:887] a process ended "
        "owner=Head group=engine rank=4 generation=3 "
        "status=signal: 11 (SIGSEGV) (core dumped) reason=",
        "(Daemon pid=7) INFO 12-04 01:02:04 [mod.rs:887] a process ended "
        "owner=Head group=transfer rank=0 generation=1 "
        "status=signal: 9 (SIGKILL) reason=stopped",
        "\x1b[0;36m(Daemon pid=3321287)\x1b[0m \x1b[32mINFO\x1b[0m "
        "\x1b[90m12-11 08:26:45\x1b[0m \x1b[90m[supervisor/mod.rs:1478]\x1b[0m "
        "a process ended \x1b[3mowner\x1b[0m\x1b[2m=\x1b[0mHead "
        "\x1b[3mgroup\x1b[0m\x1b[2m=\x1b[0mengine "
        "\x1b[3mrank\x1b[0m\x1b[2m=\x1b[0m4 "
        "\x1b[3mgeneration\x1b[0m\x1b[2m=\x1b[0m2 "
        "\x1b[3mstatus\x1b[0m\x1b[2m=\x1b[0mexit status: 0 "
        "\x1b[3mretire_reason\x1b[0m\x1b[2m=\x1b[0mEpochExited "
        "\x1b[3mreason\x1b[0m\x1b[2m=\x1b[0m",
        "(Daemon pid=3666420) INFO 12-11 08:42:17 [supervisor/mod.rs:1478] "
        "a process ended owner=Head group=engine rank=4 generation=2 "
        "status=signal: 9 (SIGKILL) retire_reason=Stopped reason=",
        "(Daemon pid=9) INFO 12-11 08:42:18 [supervisor/mod.rs:1478] "
        "a process ended owner=Head group=engine rank=4 generation=2 "
        "status=exit status: 2 retire_reason=Crashed reason=oom",
        "(Daemon pid=7) INFO 12-04 01:02:05 [serve.rs:40] the daemon stops "
        "status=exit status: 1",
    )
)


def test_every_ending_but_a_normal_exit_is_reported_in_order(tmp_path: Path):
    log = tmp_path / "follower.log"
    log.write_text(LOG + "\n")

    # Normal exits (both with and without trailing `retire_reason=...`) and
    # lines that report no process's end are left out; each non-zero status is
    # read whole without capturing trailing structured fields.
    assert failed_exits(log) == [
        "exit status: 1",
        "signal: 11 (SIGSEGV) (core dumped)",
        "signal: 9 (SIGKILL)",
        "signal: 9 (SIGKILL)",
        "exit status: 2",
    ]
