"""What the live-update cases share.

The update modules (``test_live_updates_http.py`` and
``test_epoch_changes_http.py``) serve Qwen3 deployments and change them while
they serve. They share:

- :data:`PROFILE`, the options of the deployment the live-update cases serve;
- :func:`epoch_change`, options whose change is an epoch and changes nothing
  a chat engine computes;
- :class:`Stream`, a streamed completion read on a thread of its own that
  wakes its waiters at each frame, so a case acts a number of tokens into a
  response without polling it, and :func:`numbers`, a count's numbers;
- :func:`wait_for_end`, :func:`running` and :func:`terminate`, which
  follow a process through a pidfd (an engine the daemon supervises);
- :func:`listing`, what a Storage Server holds;
- :func:`epochs_label`, :func:`reservations`, :func:`reserved_bytes`,
  :func:`running_engine_pids` and :func:`running_engine_launches`, which read
  a deployment's quota reservations and running main processes or engine
  launches from the admin API;
- :func:`ballast`, a process that holds a GPU's free storage
  (:mod:`hlse_testing.updates.ballast`).
"""

from __future__ import annotations

import json
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

from hlse_testing import admin, chat
from hlse_testing.deployments import storage_socket
from hlse_testing.devices import Lease
from hlse_testing.servers import Server, environment

#: The options of the deployment the live-update cases serve: few captured
#: graphs, so that an epoch's engines start in about a minute, and a small
#: device KV cache (3 GiB, 32768 tokens of Qwen3-30B-A3B at 96 KiB each).
#: Its attention package and its step budget are the deployment's defaults:
#: the installed package of the highest priority for each key, and the widest
#: prefill graph it captures.
PROFILE: dict[str, Any] = {
    "dtype": "bfloat16",
    "mem_fraction_static": 0.7,
    "kv_cache_config": {"arena_bytes": 3 << 30},
    "chat_config": {"reasoning_parser": "none"},
    "cuda_graph_config": {
        "prefill_token_sizes": [512],
        "decode_batch_sizes": [1, 2, 4, 8],
    },
}

#: The program :func:`ballast` runs.
BALLAST = "hlse_testing.updates.ballast"


#: The media pool's queue depth a deployment states none of
#: (``proto::config::DEFAULT_HOST_QUEUE_DEPTH``).
HOST_QUEUE_DEPTH = 4


def epoch_change(index: int) -> dict[str, Any]:
    """The options of the `index`-th epoch change of a chat deployment.

    The media pool's queue depth (``worker_config.host_queue_depth``) builds
    the main process, so its change is an epoch; a chat model's engines use
    no media pool, so the target computes what the serving epoch computes,
    and an update to it builds nothing while it prepares: a request started
    before it still streams when the switch comes. Each `index` states
    another depth, so successive changes each move the deployment.
    """
    return {"worker_config": {"host_queue_depth": HOST_QUEUE_DEPTH + index}}


def listing(hlse: Path, runtime: Path) -> dict[str, Any]:
    """What the Storage Server under the runtime directory `runtime` holds,
    as ``storage-server list --json`` prints it
    (``storage::protocol::Listing``): its ``tensors``, the bytes its scopes
    hold (``device_bytes``, ``host_bytes``), its ``deployments``, its
    ``children`` and ``transfer`` server, its ``quotas`` and the
    ``buffer_pools`` of the deployments with a session.
    """  # noqa: D205
    listed = subprocess.run(
        [
            str(hlse),
            "storage-server",
            "list",
            "--json",
            "--socket",
            str(storage_socket(runtime)),
        ],
        env=environment(),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(listed.stdout)


def epochs_label(label: str) -> tuple[int, ...]:
    """The epochs a reservation's ``epochs`` label names, comma-joined."""
    return tuple(int(epoch) for epoch in label.split(",") if epoch)


def reservations(
    server: Server, after: int | None = None
) -> list[admin.Sample]:
    """Every reservation of every GPU quota of the deployment, as the leader
    last sampled them (in a second that began after the moment `after`,
    when stated).
    """  # noqa: D205
    return admin.gauge(server, "hlse_gpu_reserved_bytes", after=after)


def reserved_bytes(
    server: Server,
    item: str,
    epoch: int | None = None,
    after: int | None = None,
) -> int:
    """The bytes the deployment's quotas reserve for `item` (of `epoch`'s
    reservations, when stated), sampled after the moment `after` when
    stated.
    """  # noqa: D205
    return int(
        sum(
            sample.value
            for sample in reservations(server, after)
            if sample.labels["item"] == item
            and (
                epoch is None or epoch in epochs_label(sample.labels["epochs"])
            )
        )
    )


def sanitizer_samples(server: Server) -> int:
    """The samples of the deployment's storage history, one a GPU and second,
    in which storage was reserved for the sanitizer.

    The sanitizer reserves device storage for as long as one of its sessions
    lives and none between two sessions, so the count says whether a session
    ran: none while a deployment only serves, and the verification of an
    update while the update prepares.
    """  # noqa: D205
    rows = admin.query(
        server,
        "SELECT count(*) AS samples FROM stats"
        " WHERE name = 'hlse_gpu_reserved_bytes'"
        " AND labels['item'] = 'sanitizer' AND value > 0",
    )
    return int(rows[0]["samples"])


def running_engine_pids(server: Server) -> set[int]:
    """The process ids of the deployment's main processes that run, as their
    latest ``process`` events state them.
    """  # noqa: D205
    return {
        process["pid"]
        for process in admin.processes(server, group="engine")
        if process["pid"] is not None and process["state"] not in admin.ENDED
    }


def running_engine_launches(
    server: Server,
) -> set[tuple[str | None, str | None, int]]:
    """The running engine launches ``(host, rank, generation)`` of the
    deployment, as their latest ``process`` events state them.

    Each epoch launch carries a distinct generation even when successive
    epochs share one resident OS engine process, so checking launches rather
    than OS PIDs tracks per-epoch retirement across single-PID updates.
    """  # noqa: D205
    return {
        (process.get("host"), process.get("rank"), int(process["generation"]))
        for process in admin.processes(server, group="engine")
        if process.get("generation") is not None
        and process["state"] not in admin.ENDED
    }


class Stream:
    """A streamed chat completion, read on a thread of its own.

    It records each content delta as it arrives, with the moment it arrived
    (``time.monotonic``), every finish reason its chunks state, the error
    document the server ended it with, and what its reader raised, which a
    refusal, a timeout and a stall otherwise all show as a stream that
    produced nothing. A caller waits on the stream itself
    (:meth:`wait_for`), which wakes at each frame and when the stream ends.
    """

    def __init__(self, base_url: str, request: dict[str, Any]) -> None:
        """Start streaming `request` (its ``stream`` set) at the chat
        completions route of the client API at `base_url`.
        """  # noqa: D205
        self.sent = time.monotonic()
        self.deltas: list[str] = []
        self.arrivals: list[float] = []
        self.reasons: list[str] = []
        self.usage: dict[str, Any] | None = None
        #: The error document of the frame the server ended the stream with
        #: (``{"message", "type", "param", "code"}``): a response whose head
        #: left ends so when its request fails, with no finish reason.
        self.failure: dict[str, Any] | None = None
        #: The data frames read, whether or not they carry content.
        self.frames = 0
        #: What the reader raised, unless the caller closed the stream.
        self.error: BaseException | None = None
        self.ended = False
        # Every field above changes under this condition, which wakes the
        # waiters at each frame and at the end.
        self._changed = threading.Condition()
        self._closing = False
        self._response: httpx.Response | None = None
        self._reader = threading.Thread(
            target=self._read, args=(base_url, request), daemon=True
        )
        self._reader.start()

    @property
    def text(self) -> str:
        """The content streamed so far."""
        with self._changed:
            return "".join(self.deltas)

    def wait_for(self, predicate: Callable[[Stream], bool], what: str) -> None:
        """Wait until `predicate` holds of the stream, reading it at each
        frame; the stream's own read timeout bounds a stream that stalls.

        Raises:
            AssertionError: Naming `what`, when the stream ended first, with
                what its reader raised.
        """  # noqa: D205
        with self._changed:
            self._changed.wait_for(lambda: predicate(self) or self.ended)
            if predicate(self):
                return
            raise AssertionError(
                f"{what}: the stream ended after {len(self.deltas)} deltas "
                f"(reader error: {self.error!r})"
            )

    def first_token(self) -> float:
        """Monotonic time the first content token arrived."""
        self.wait_for(
            lambda stream: bool(stream.arrivals),
            "the stream ended with no token",
        )
        return self.arrivals[0]

    def join(self) -> None:
        """Wait until the stream ended."""
        self._reader.join()

    def close(self) -> None:
        """End the stream from the caller's side.

        The reader ends at its next read of the closed response, and what it
        raises then is the caller's doing, not the server's.
        """
        with self._changed:
            self._closing = True
            response = self._response
        if response is not None:
            response.close()

    def _read(self, base_url: str, request: dict[str, Any]) -> None:
        try:
            with httpx.stream(
                "POST",
                f"{base_url}/v1/chat/completions",
                json=request,
                timeout=chat.COMPLETION_S,
            ) as response:
                if response.status_code != 200:
                    raise AssertionError(
                        f"the stream was refused: {response.status_code}: "
                        f"{response.read()[:400]!r}"
                    )
                with self._changed:
                    if self._closing:
                        return
                    self._response = response
                for line in response.iter_lines():
                    if line == "data: [DONE]":
                        break
                    if line.startswith("data: "):
                        self._take(json.loads(line.removeprefix("data: ")))
        except BaseException as error:  # noqa: BLE001 - kept for the waiter
            with self._changed:
                if not self._closing:
                    self.error = error
        finally:
            with self._changed:
                self.ended = True
                self._changed.notify_all()

    def _take(self, chunk: dict[str, Any]) -> None:
        """Record one data frame's deltas, finish reasons and error."""
        moment = time.monotonic()
        with self._changed:
            self.frames += 1
            if chunk.get("usage") is not None:
                self.usage = chunk["usage"]
            if chunk.get("error") is not None:
                self.failure = chunk["error"]
            for choice in chunk.get("choices", ()):
                content = (choice.get("delta") or {}).get("content")
                if content:
                    self.deltas.append(content)
                    self.arrivals.append(moment)
                if choice.get("finish_reason"):
                    self.reasons.append(choice["finish_reason"])
            self._changed.notify_all()


def numbers(text: str) -> list[int]:
    """The integers `text` writes, in order: a count's numbers."""
    return [int(word) for word in re.findall(r"\d+", text)]


def wait_for_end(pid: int) -> None:
    """Return once process `pid` ended.

    The process is followed through a pidfd, which becomes readable when it
    ends, whoever its parent is; a process that already ended and was reaped
    has no pidfd to open, and is ended. An HLSE process ends within its own
    bounds, so the wait has none of its own: the case's bound (pytest-timeout)
    covers one that hangs.
    """
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        select.select([descriptor], [], [])
    finally:
        os.close(descriptor)


def running(pid: int) -> bool:
    """Whether process `pid` runs now, as a pidfd of it states."""
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        readable, _, _ = select.select([descriptor], [], [], 0)
        return not readable
    finally:
        os.close(descriptor)


def terminate(pid: int) -> None:
    """End process `pid` with SIGTERM and return once it ended.

    The signal goes through a pidfd, so it reaches the process the caller
    named even when its number was reused after it ended. An HLSE process
    ends on SIGTERM within its own bounds (:func:`wait_for_end`).
    """
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        select.select([descriptor], [], [])
    except ProcessLookupError:
        # It ended between the pidfd's opening and the signal.
        pass
    finally:
        os.close(descriptor)


@contextmanager
def ballast(lease: Lease, leave: int) -> Iterator[int]:
    """Hold the free storage of the leased GPU but ``leave`` bytes in a process
    of its own until the block ends; the bytes it holds.

    The process (:mod:`hlse_testing.updates.ballast`) sees the leased
    GPU alone, holds what the device lets it allocate of its free storage
    but ``leave`` bytes, and ends when its input closes, which frees them.
    """  # noqa: D205
    extra_env: dict[str, str] = {"CUDA_VISIBLE_DEVICES": lease.visible}
    pythonpath = os.environ.get("PYTHONPATH")
    if pythonpath:
        extra_env["PYTHONPATH"] = pythonpath
    process = subprocess.Popen(
        [sys.executable, "-m", BALLAST, str(leave)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment(**extra_env),
    )
    assert process.stdin is not None and process.stdout is not None
    assert process.stderr is not None
    try:
        line = process.stdout.readline()
        if not line.strip().isdigit():
            stderr = process.stderr.read()
            raise AssertionError(
                f"the ballast process responded {line!r} (stderr: {stderr!r})"
            )
        yield int(line)
    finally:
        process.stdin.close()
        process.wait()
