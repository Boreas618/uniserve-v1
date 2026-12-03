"""The second host of a two-host case.

A two-host case runs a deployment across this host and another one, which
``--peer-host`` names as an ssh destination reachable without a password
prompt. A deployment names its nodes by their addresses (the package's
``hosts``): the case names each host by the address of the ssh connection
between them, the other host by the address this host reached it at and this
host by the address the other host saw it connect from, so each reaches the
other at its entry and finds itself as the entry that is its own address,
whatever the two hosts' host names, which can be equal. The other
host runs the run's own ``evoserve`` executable, at the path it lies at on
this host, as it mounts the repository at the same path: no program found on
its login's search path stands in for the build under test. A command is an
argument vector run over ssh with no shell text, and with no variable of
this host's environment but the Hugging Face cache's (:data:`FORWARDED`), so
that both hosts read the case's checkpoints from one cache.
"""

from __future__ import annotations

import dataclasses
import os
import shlex
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from evoserve_testing.retire import KILLED_S

#: ssh's options: no password prompt, and its own messages limited to
#: errors, so a command's output is the command's alone.
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "LogLevel=ERROR")

#: How long a short command on the other host may take, in seconds.
COMMAND_S = 120.0

#: The variables of this host's environment every program on the other host
#: runs with, when this host states them: where the Hugging Face cache lies
#: and whether it is read offline. A checkpoint the cases serve is too large
#: for each host to fetch its own copy of; both hosts mount the cache at one
#: path, as they mount the repository.
FORWARDED = ("HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE")


@dataclasses.dataclass(frozen=True)
class RemoteHost:
    """The other host of a two-host case: its ssh destination, as the run's
    options state it; its entry in a deployment's ``hosts``, the address this
    host reaches it at, and this host's entry, the address it reaches this
    host at; the ``evoserve`` executable it runs; and the variables of this
    host's environment each program there runs with (:data:`FORWARDED`).
    """  # noqa: D205

    destination: str
    name: str
    #: This host's entry in a deployment's ``hosts``.
    here: str
    executable: str
    environment: tuple[tuple[str, str], ...] = ()
    #: The GPUs of the host a two-host case's daemon there runs on, which
    #: it sees as ``cuda:0`` onwards; every GPU of the host when `None`.
    devices: tuple[int, ...] | None = None

    @classmethod
    def of(
        cls,
        destination: str,
        executable: Path,
        devices: tuple[int, ...] | None = None,
    ) -> RemoteHost:
        """The host at the ssh destination `destination`, which runs
        `executable`, the run's own, on its GPUs `devices`, with the variables
        of :data:`FORWARDED` this host's environment states. Both hosts'
        entries are the addresses of the ssh connection to it, as its server
        states them there (``SSH_CONNECTION``: this host's address and port,
        then its own).
        """  # noqa: D205
        forwarded = tuple(
            (name, os.environ[name]) for name in FORWARDED if name in os.environ
        )
        named = cls(destination, "", "", str(executable), forwarded, devices)
        here, _, there, _ = named.run("printenv", "SSH_CONNECTION").split()
        return dataclasses.replace(named, name=there, here=here)

    def evoserve(self, *argv: str) -> list[str]:
        """The command line of the ``evoserve`` command `argv` there."""
        return [self.executable, *argv]

    def _ssh(self, argv: Sequence[str]) -> list[str]:
        """The ssh command that runs `argv` there, with the forwarded
        variables.

        ssh hands the remote side one command line, so each argument is
        quoted as one word of it.
        """  # noqa: D205
        declared = [f"{name}={value}" for name, value in self.environment]
        if declared:
            argv = ["env", *declared, *argv]
        return ["ssh", *SSH_OPTIONS, self.destination, "--", shlex.join(argv)]

    def run(self, *argv: str, timeout_s: float = COMMAND_S) -> str:
        """Run the program `argv` there and return its output.

        Raises:
            subprocess.CalledProcessError: When it fails, with its output.
        """
        return subprocess.run(
            self._ssh(argv),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        ).stdout

    def write(self, path: str, text: str) -> None:
        """Write `text` to the file `path` there.

        ``tee`` reads it from the connection's standard input.

        Raises:
            subprocess.CalledProcessError: When it cannot be written.
        """
        subprocess.run(
            self._ssh(["tee", path]),
            input=text,
            stdout=subprocess.DEVNULL,
            text=True,
            timeout=COMMAND_S,
            check=True,
        )

    def retire(self, runtime: str, *, bound_s: float) -> list[int]:
        """Retire what runs there under the runtime directory `runtime`
        (:func:`evoserve_testing.retire.retire`, run there by the host's
        ``python3``) and return the processes that were still running.

        Raises:
            subprocess.CalledProcessError: When a process or a GPU claim
                outlived the retirement, with the reason in its output.
        """  # noqa: D205
        script = Path(__file__).with_name("retire.py")
        output = self.run(
            "python3",
            str(script),
            runtime,
            str(bound_s),
            timeout_s=bound_s + 2 * KILLED_S + COMMAND_S,
        )
        return [int(pid) for pid in output.split()]

    @contextmanager
    def runtime_directory(self) -> Iterator[str]:
        """A runtime directory there (mode 0700, which ``mktemp`` makes),
        removed when the block ends.
        """  # noqa: D205
        directory = self.run("mktemp", "-d").strip()
        try:
            yield directory
        finally:
            self.run("rm", "-rf", directory)

    def start(
        self,
        argv: Sequence[str],
        log: Path,
        *,
        environment: Mapping[str, str],
    ) -> subprocess.Popen[bytes]:
        """Start the program `argv` there with the variables `environment`
        states for it, its output to `log` on this host; the returned process
        is the ssh connection, which ends when the program does.
        """  # noqa: D205
        declared = [f"{name}={value}" for name, value in environment.items()]
        with log.open("wb") as output:
            return subprocess.Popen(
                self._ssh(["env", *declared, *argv]),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
