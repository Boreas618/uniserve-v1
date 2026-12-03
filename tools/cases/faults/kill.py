"""Kills one process of the deployment on another host: a remote point's fault.

`evoserve-eval` runs this script as a `command` change of a timeline load on
the deployment's leader (protocol.md section 5): `python3 kill.py --host HOST
--marker MARKER --pattern PATTERN` finds, on `HOST` over ssh, the one process
whose environment holds `MARKER` (the deployment's runtime directory there,
so that no other deployment's process is named) and whose command line
matches `PATTERN`, and sends it SIGKILL: the end of a host's process with no
chance to clean up, as a crash or the kernel's OOM killer ends it.

It prints one line, `FAULT-KILL <json>`: the host, the process and its command
line, the instant the signal was sent on that host (`killed`, nanoseconds of
its `CLOCK_REALTIME`), and the instants on this host before the ssh began and
after it returned (`asked`, `answered`), which bound the kill on this host's
clock. It exits 0 when exactly one process matched and was killed, 1
otherwise.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time

#: The program the remote host runs: it reads `[marker, pattern]` on its
#: standard input, kills the one match, and prints what it did.
REMOTE = r"""
import json, os, re, signal, sys, time
marker, pattern = json.loads(sys.stdin.readline())
own = {os.getpid(), os.getppid()}
found = []
for entry in os.listdir("/proc"):
    if not entry.isdigit() or int(entry) in own:
        continue
    try:
        with open(f"/proc/{entry}/environ", "rb") as environ:
            if marker.encode() not in environ.read().split(b"\0"):
                continue
        with open(f"/proc/{entry}/cmdline", "rb") as cmdline:
            command = cmdline.read().replace(b"\0", b" ").decode().strip()
    except OSError:
        continue
    if re.search(pattern, command):
        found.append((int(entry), command))
result = {"matches": found}
if len(found) == 1:
    result["killed"] = time.time_ns()
    os.kill(found[0][0], signal.SIGKILL)
print(json.dumps(result))
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--pattern", required=True)
    args = parser.parse_args()

    asked = time.time_ns()
    completed = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            args.host,
            "--",
            # ssh joins its arguments into one command line for the remote
            # shell: the program is quoted for that shell as one word.
            f"python3 -c {shlex.quote(REMOTE)}",
        ],
        input=json.dumps([args.marker, args.pattern]) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    answered = time.time_ns()
    try:
        remote = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        remote = {"error": completed.stderr.strip()[-2000:]}
    matches = remote.get("matches", [])
    result = {
        "host": args.host,
        "pattern": args.pattern,
        "asked": asked,
        "answered": answered,
        "matches": matches,
        "killed": remote.get("killed"),
        "error": remote.get("error"),
    }
    print("FAULT-KILL " + json.dumps(result), flush=True)
    sys.exit(0 if len(matches) == 1 and remote.get("killed") else 1)


if __name__ == "__main__":
    main()
