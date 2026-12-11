"""A deployment's updates and its admin API (``docs/admin.md``).

The deployment changes one way: ``hlse serve <package>`` run again
while its name serves (:func:`apply`), which ends once the change converged,
rolled back or was refused, and prints the revision's record. Every write a
case makes is an option of the package: :func:`change` applies options over
the current revision's, and :func:`changing` does so beside the case. The
current revision is read from the deployment's state directory
(:func:`current`).

The daemon serves its admin route on a Unix socket of its own, which its
readiness record states (:attr:`hlse_testing.servers.Server.admin_socket`):

- ``/admin/query``, the deployment's observation store, read with SQL
  (:func:`query`): the table ``stats`` holds one value of each metric series
  per second, and ``events`` every request, revision, process, span and log
  line. :func:`gauge` reads a gauge's latest values and :func:`counter` sums
  a counter; :func:`events` reads the events after a moment of the daemon's
  clock (:func:`now`), and :func:`wait_for` and :func:`wait_for_log` wait
  for one, so a case reads the clock before it causes what it waits for and
  misses no event that came first.

Beside them, what several cases read of what the deployment executes: the
state of a replica (:func:`replica`), the latest state of every process it
launched (:func:`processes`) and the main process that serves
(:func:`serving_engine`), and the admin socket's listener identity
(:func:`daemon_pid`, :func:`admin_socket_identity`), which the daemon's
switchover passes in place.
"""

from __future__ import annotations

import json
import re
import signal
import socket
import struct
import subprocess
import threading
import time
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import httpx

from hlse_testing import packages
from hlse_testing.packages import Config, merged, without
from hlse_testing.servers import Server, log_tail

#: The admin route of the deployment's observation store.
QUERY = "/admin/query"

#: How often a wait reads the events again, in seconds: the store's series
#: are one value per second, and an event is queryable once appended.
POLL_S = 0.5

#: The span of the daemon's clock a gauge's values are read over when no
#: moment bounds them, in seconds: the leader samples its gauges every
#: second, and a scheduler or a worker reports its own once a report period
#: (a second unless stated).
SPAN_S = 3.0

#: How long a gauge takes to state a second after a given moment, in
#: seconds: the leader samples its gauges every second, and a scheduler or
#: a worker reports its own once a report period (a second unless stated).
SAMPLED_S = 30.0

#: The gauge the leader states in every second it samples, whatever the
#: deployment serves: a whole second holding it is a second the leader's
#: status gauges were sampled in (``backends/daemon/src/node/status.rs``).
SAMPLED = "hlse_requests_held"

#: The states of a process that no longer runs (``process`` events).
ENDED = ("stopped", "failed")


def request(
    server: Server,
    method: str,
    path: str,
    *,
    content: bytes | None = None,
    data: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
    timeout_s: float | None = None,
) -> httpx.Response:
    """`method` on the admin route `path` (``/admin/...``) of the daemon
    `server`, with the raw `content` or the form `data`, waiting at most
    `timeout_s` seconds (scaled) for the response, or for as long as it takes
    when unset: a change responds once it ended.
    """  # noqa: D205
    transport = httpx.HTTPTransport(uds=str(server.admin_socket))
    timeout = server.scaled(timeout_s) if timeout_s is not None else None
    with httpx.Client(
        transport=transport, base_url="http://admin", timeout=timeout
    ) as client:
        return client.request(
            method,
            path,
            content=content,
            data=data,
            headers=headers,
            params=params,
        )


class Revision(NamedTuple):
    """A revision of the deployment: its options and its number."""

    config: dict[str, Any]
    revision: int


def state_directory(server: Server) -> Path:
    """The persistent state directory of `server`'s deployment
    (``XDG_STATE_HOME/hlse/deployments/<name>``).
    """  # noqa: D205
    return server.state_directory


def current(server: Server, revision: int | None = None) -> Revision:
    """The current revision of `server`'s deployment, or revision
    `revision`: its options, as its stored package states them, and its
    number.
    """  # noqa: D205
    state = state_directory(server)
    number = (
        revision
        if revision is not None
        else int((state / "current").readlink().name)
    )
    source = state / "revisions" / str(number) / "source"
    return Revision(packages.read(source), number)


class Result(NamedTuple):
    """How a run of ``hlse serve`` that updates a deployment ended: its
    exit status, the revision's record it printed, or the reason the change
    was refused, and everything it printed.
    """  # noqa: D205

    code: int
    record: dict[str, Any] | None
    refused: str | None
    output: str


#: The record line the command prints last: ``hlse: revision N <result>``.
RECORD_LINE = re.compile(
    r"^hlse: revision (\d+) (converged|rolled back|abandoned|converging)"
)


def run(
    server: Server,
    *,
    timeout_s: float | None = None,
    interrupt_after_s: float | None = None,
    interrupt: threading.Event | None = None,
) -> Result:
    """Run ``hlse serve`` again on `server`'s package directory, as the
    operator updates the deployment: once it ends, or once `interrupt_after_s`
    passed or `interrupt` is set, when it is interrupted (``SIGINT``), which
    rolls the change back.

    `timeout_s` bounds the wait for the command's end after any interrupt;
    the command still running then raises :class:`subprocess.TimeoutExpired`.
    """  # noqa: D205
    assert server.package is not None and server.executable is not None
    process = subprocess.Popen(
        [str(server.executable), "serve", str(server.package)],
        env=dict(server.environment),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    started = time.monotonic()
    interrupted_at: float | None = None
    while True:
        # The command's output is read as it comes (a retried `communicate`
        # loses none of it), waking every poll to see whether it is due to be
        # interrupted.
        try:
            output, _ = process.communicate(timeout=POLL_S)
            break
        except subprocess.TimeoutExpired:
            now = time.monotonic()
            due = (interrupt is not None and interrupt.is_set()) or (
                interrupt_after_s is not None
                and now - started >= interrupt_after_s
            )
            if interrupted_at is None and due:
                process.send_signal(signal.SIGINT)
                interrupted_at = now
            since = started if interrupted_at is None else interrupted_at
            if timeout_s is not None and now - since >= timeout_s:
                raise
    refused = None
    record: dict[str, Any] | None = None
    for line in output.splitlines():
        if line.startswith("hlse: refused: "):
            refused = line.removeprefix("hlse: refused: ")
        matched = RECORD_LINE.match(line)
        if matched:
            number = int(matched.group(1))
            stored = state_directory(server) / "revisions" / str(number)
            record = tomllib.loads((stored / "revision.toml").read_text())
    return Result(process.returncode, record, refused, output)


def apply(
    server: Server,
    config: Config,
    *,
    interrupt_after_s: float | None = None,
    interrupt: threading.Event | None = None,
) -> Result:
    """Write the package of `config` into `server`'s package directory and
    run the command again: the deployment's next package, which replaces
    its options whole (what it does not state takes its default). With
    `interrupt_after_s` or `interrupt` the command is interrupted then
    (:func:`run`).
    """  # noqa: D205
    assert server.package is not None
    packages.write(server.package, config)
    return run(server, interrupt_after_s=interrupt_after_s, interrupt=interrupt)


def change(
    server: Server,
    changes: Config,
    *,
    removed: Iterable[str] = (),
    interrupt_after_s: float | None = None,
    interrupt: threading.Event | None = None,
) -> Result:
    """Apply `changes` over the deployment's current options: the options
    :func:`current` reads less the options `removed` names (dotted paths,
    such as ``moe_config.expert_order``, which then take their defaults)
    and with `changes` merged over them
    (:func:`hlse_testing.packages.merged`) (:func:`apply`).
    """  # noqa: D205
    return apply(
        server,
        merged(without(current(server).config, *removed), changes),
        interrupt_after_s=interrupt_after_s,
        interrupt=interrupt,
    )


@contextmanager
def changing(
    server: Server, changes: Config, *, interrupt_after_s: float | None = None
) -> Iterator[Future[Result]]:
    """:func:`change` on a thread of its own while the block runs: the
    future of its end, which arrives once the change converged or ended,
    so the case acts on the deployment while it changes (a stream across a
    switch, a fault during a trial). The block's end waits for it.

    A block that raises interrupts the change, which rolls it back
    (:func:`run`): the case's failure is reported once the deployment is
    back, not after the rest of a trial the case no longer judges.
    """  # noqa: D205
    failed = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        applied = pool.submit(
            change,
            server,
            changes,
            interrupt_after_s=interrupt_after_s,
            interrupt=failed,
        )
        try:
            yield applied
        except BaseException:
            failed.set()
            raise
        finally:
            # The change's end bounds the thread's life.
            applied.exception()


def revision(applied: Result) -> dict[str, Any]:
    """The revision record of a change the deployment converged to: the
    command ended normally with the record.
    """  # noqa: D205
    assert applied.code == 0, applied.output
    assert applied.record is not None, applied.output
    assert applied.record["result"] == "converged", applied.record
    return applied.record


def flush(server: Server) -> dict[str, Any]:
    """Revoke every cached prefix page at the engines' next step: a change
    of the package's ``flush`` number, responded once it converged; the
    revision's record.
    """  # noqa: D205
    stated = current(server).config.get("flush", 0)
    return revision(change(server, {"flush": stated + 1}))


def query(server: Server, sql: str) -> list[dict[str, Any]]:
    """The rows of the statement `sql` over the deployment's observation
    store (``POST /admin/query``), each a mapping of its columns: a map
    column (``labels``, ``fields``) is a mapping of strings, a time an RFC
    3339 string unless the statement casts it.

    While no engine of the deployment serves its query package (as it comes
    up, between two epochs), the daemon answers ``503`` with a
    ``Retry-After`` (``docs/admin.md``, Endpoints): the statement is asked
    again after that delay, for at most 60 seconds (scaled) in all.

    Raises:
        AssertionError: With the daemon's reason, when it refused the
            statement or no engine served it in time.
    """  # noqa: D205
    deadline = time.monotonic() + server.scaled(60)
    while True:
        response = request(server, "POST", QUERY, data={"q": sql}, timeout_s=60)
        if (
            response.status_code != httpx.codes.SERVICE_UNAVAILABLE
            or time.monotonic() >= deadline
        ):
            break
        time.sleep(float(response.headers.get("retry-after", POLL_S)))
    assert response.status_code == 200, f"{sql}: {response.text}"
    return response.json()


def literal(text: str) -> str:
    """`text` as an SQL string literal."""
    escaped = text.replace("'", "''")
    return f"'{escaped}'"


def matching(column: str, values: Mapping[str, str]) -> str:
    """The SQL condition that the map column `column` holds every entry of
    `values`; ``TRUE`` for none.
    """  # noqa: D205
    return " AND ".join(
        [
            f"{column}[{literal(key)}] = {literal(value)}"
            for key, value in values.items()
        ]
        or ["TRUE"]
    )


def now(server: Server) -> int:
    """The daemon's clock, in nanoseconds since the Unix epoch: the moment
    after which a case reads the events it causes next.
    """  # noqa: D205
    [row] = query(server, "SELECT CAST(now() AS BIGINT) AS now")
    return int(row["now"])


class Sample(NamedTuple):
    """One series' value of a metric: its labels and its value."""

    labels: dict[str, str]
    value: float


def gauge(
    server: Server,
    name: str,
    *,
    after: int | None = None,
    sampled: bool = False,
    **labels: str,
) -> list[Sample]:
    """The values of the gauge `name` in the latest whole second that holds
    a value of one of its series holding every label of `labels`: one value
    per series stated then, among the seconds after the moment `after` of
    the daemon's clock (:func:`now`, an event's time), or among the last
    :data:`SPAN_S` seconds when unstated; none when no such second holds
    one.

    The second the daemon's clock is in is left out, since its values may
    still be arriving: the leader states every gauge it samples in each
    earlier second. With `after`, the values are what the gauge stated of a
    state an event announced: the read waits, within :data:`SAMPLED_S`
    seconds (scaled), until a whole second after `after` holds a value of
    the gauge, whatever its labels, and a series no longer stated by then
    is none of them. Without it, the read waits the same way until a whole
    second of the span holds a value of the gauge: the leader states a
    gauge it reads from reports (a node's storage usage) once the first
    report arrived, which can be seconds after a deployment began to serve
    and after the leader's own sampling began. A gauge stated only when what
    it states changes is read with ``after=0``, over the store's whole
    retention. A gauge the leader samples itself
    (``backends/daemon/src/node/status.rs``) and states only while what it
    states stands, such as a replica's serving launch generation, is read with
    `sampled`: the read waits for a whole second holding the leader's
    sampling (:data:`SAMPLED`) instead, so a series the leader did not state
    then is none rather than awaited.

    Raises:
        TimeoutError: When no whole second after `after` was recorded in
            time.
    """  # noqa: D205
    lower = _gauge_start(after)
    window = _gauge_window(name, lower)
    # The second that must be whole before the gauge is read: one holding
    # the gauge, or with `sampled` one holding the leader's sampling.
    awaited = _gauge_window(SAMPLED, lower) if sampled else window
    deadline = time.monotonic() + server.scaled(SAMPLED_S)
    while not query(
        server, f"SELECT 1 AS stated FROM stats WHERE {awaited} LIMIT 1"
    ):
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"no value of {SAMPLED if sampled else name} was "
                f"recorded after {lower} within "
                f"{server.scaled(SAMPLED_S):.0f} s"
            )
        time.sleep(POLL_S)

    return latest_gauge(server, name, after=after, **labels)


def _gauge_start(after: int | None) -> str:
    if after is not None:
        return str(int(after))
    return f"CAST(now() AS BIGINT) - {int(SPAN_S * 1e9)}"


def _gauge_window(name: str, lower: str) -> str:
    return (
        f"name = {literal(name)} AND CAST(time AS BIGINT) > {lower} "
        "AND time < date_trunc('second', now())"
    )


def latest_gauge(
    server: Server, name: str, *, after: int | None = None, **labels: str
) -> list[Sample]:
    """Read the latest completed second in the same window as `gauge`.

    Return an empty list immediately if no sample matches. This lets a
    caller keep driving the workload that produces the next observation.
    """
    window = _gauge_window(name, _gauge_start(after))
    rows = query(
        server,
        "SELECT CAST(time AS BIGINT) AS time, labels, value FROM stats "
        f"WHERE {window} AND {matching('labels', labels)} "
        "AND time = (SELECT max(time) FROM stats "
        f"WHERE {window} AND {matching('labels', labels)}) "
        "ORDER BY revision",
    )
    # A series is also its configuration revision: of a label set written
    # under two revisions in one second, the later revision's value holds.
    latest = {
        tuple(sorted(row["labels"].items())): Sample(
            row["labels"], float(row["value"])
        )
        for row in rows
    }
    return list(latest.values())


#: How many successive reads, a second apart, must agree before counters
#: count as settled (:func:`settled`).
SETTLED_READS = 3

#: How long counters may take to settle, in seconds (scaled): a worker's and
#: a scheduler's counters reach the observation store with the engine's
#: report, one each ``worker_config.report_period`` (a second by default),
#: so the work of a finished request appears within a few periods.
SETTLE_S = 120.0


def settled[T](server: Server, read: Callable[[], T], what: str) -> T:
    """What `read` returns once its counters stopped moving.

    A counter reaches the store with the report of the interval it was
    counted in, and no response reports the work of its own request, so
    after the work ends the counts are read a second apart until
    :data:`SETTLED_READS` successive reads agree with the one before them:
    a read taken earlier can hold some of the work's reports and not the
    rest.

    Raises:
        TimeoutError: Naming `what` when the reads did not settle within
            :data:`SETTLE_S` seconds (scaled).
    """  # noqa: D205
    reads: list[T] = []

    def stopped() -> bool:
        reads.append(read())
        latest = reads[-SETTLED_READS - 1 :]
        return len(latest) > SETTLED_READS and all(
            value == reads[-1] for value in latest
        )

    server.wait_until(stopped, SETTLE_S, f"{what} did not settle")
    return reads[-1]


def counter(server: Server, name: str, **labels: str) -> float:
    """The counter `name`'s total over the store's retention, summed over
    the series that hold every label of `labels`, such as ``mode="eager"``.
    """  # noqa: D205
    [row] = query(
        server,
        f"SELECT sum(value) AS total FROM stats WHERE name = {literal(name)} "
        f"AND {matching('labels', labels)}",
    )
    return float(row["total"] or 0.0)


class Event(NamedTuple):
    """A row of ``events``: when the store recorded it (nanoseconds since
    the Unix epoch, a cursor for the events after it), its labels and its
    fields, each field that is JSON text decoded.
    """  # noqa: D205

    time: int
    labels: dict[str, str]
    fields: dict[str, Any]


def decoded(text: str | None) -> Any:
    """A field's value: the value of its JSON text (an event's field that is
    not a string is written as its JSON text), or the string itself.
    """  # noqa: D205
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def events(
    server: Server, kind: str, *, after: int = 0, **labels: str
) -> list[Event]:
    """The events of `kind` (``request``, ``revision``, ``process``,
    ``span``, ``log``) the store recorded after the moment `after`
    (:func:`now`) that hold every label of `labels`, oldest first.
    """  # noqa: D205
    rows = query(
        server,
        "SELECT CAST(time AS BIGINT) AS time, labels, fields FROM events "
        f"WHERE kind = {literal(kind)} AND {matching('labels', labels)} "
        f"AND CAST(time AS BIGINT) > {int(after)} ORDER BY 1",
    )
    return [
        Event(
            int(row["time"]),
            row["labels"],
            {key: decoded(value) for key, value in row["fields"].items()},
        )
        for row in rows
    ]


def wait_for(
    server: Server,
    kind: str,
    matches: Callable[[Event], bool],
    *,
    after: int,
    timeout_s: float,
    what: str,
    **labels: str,
) -> Event:
    """The first event of `kind` holding `labels` after the moment `after`
    that `matches`, within `timeout_s` seconds (scaled). `after` is the
    daemon's clock (:func:`now`) the caller read before it caused the event,
    so an event that came first is not missed.

    Raises:
        TimeoutError: Naming `what`, with the daemon's log tail.
    """  # noqa: D205
    deadline = time.monotonic() + server.scaled(timeout_s)
    while True:
        for event in events(server, kind, after=after, **labels):
            if matches(event):
                return event
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"{what} within {server.scaled(timeout_s):.0f} s"
                f"{log_tail(server.log_path)}"
            )
        time.sleep(POLL_S)


def logs(
    server: Server, source: str, *, after: int = 0, **labels: str
) -> list[Event]:
    """The ``log`` events of the writer `source` (``node``, ``engine``,
    ``update``, ``profile``) after the moment `after` holding `labels`,
    oldest first.
    """  # noqa: D205
    return events(server, "log", after=after, source=source, **labels)


def wait_for_log(
    server: Server,
    source: str,
    *,
    after: int,
    timeout_s: float = 900,
    what: str | None = None,
    labels: Mapping[str, str] | None = None,
    **fields: str | tuple[str, ...],
) -> Event:
    """The first ``log`` event of the writer `source` after the moment
    `after` holding `labels` whose every field of `fields` is the value
    stated, or one of the values a tuple states: an update entering one of
    its phases (``wait_for_log(server, "update", after=t, phase=("trial",
    "rolled_back"))``) or an engine's lifecycle change.
    """  # noqa: D205

    def held(event: Event) -> bool:
        return all(
            event.fields.get(key)
            in (wanted if isinstance(wanted, tuple) else (wanted,))
            for key, wanted in fields.items()
        )

    stated = ", ".join(f"{key}={value}" for key, value in fields.items())
    return wait_for(
        server,
        "log",
        held,
        after=after,
        timeout_s=timeout_s,
        what=what or f"no {source} log of {stated}",
        source=source,
        **(labels or {}),
    )


class Replica(NamedTuple):
    """A replica as the leader states it each second: the lifecycle state of
    its engine (``serving``, ``parked``, ``draining``, ...), the epoch it
    executes, the launch generation of the engine that serves (``None``
    while none does) and those of its parked standby's members, member 0
    first (the one a promotion serves; empty without a standby).
    """  # noqa: D205

    state: str | None
    epoch: int | None
    generation: int | None
    standby: list[int]


def replica(
    server: Server, ordinal: int = 0, *, after: int | None = None
) -> Replica:
    """Replica `ordinal`'s :class:`Replica`, from the leader's gauges: as
    the leader last sampled them, or, with `after`, as it sampled them in a
    second after the moment `after` of the daemon's clock (an event's time,
    :func:`now`), once one was sampled.
    """  # noqa: D205
    at = str(ordinal)

    def sampled(name: str) -> list[Sample]:
        return gauge(server, name, after=after, sampled=True, replica=at)

    states = [
        sample.labels["state"]
        for sample in sampled("hlse_replica_state")
        if sample.value == 1
    ]
    epochs = sampled("hlse_replica_epoch")
    generations = sampled("hlse_replica_generation")
    standby = sorted(
        sampled("hlse_replica_standby_generation"),
        key=lambda sample: int(sample.labels["member"]),
    )
    return Replica(
        state=states[0] if states else None,
        epoch=int(epochs[0].value) if epochs else None,
        generation=int(generations[0].value) if generations else None,
        standby=[int(sample.value) for sample in standby],
    )


def processes(server: Server, **labels: str) -> list[dict[str, Any]]:
    """The latest state of every process the deployment launched whose
    ``process`` events hold `labels` (``host``, ``group``, ``rank``), one
    launch each: its labels and its fields (``generation``, ``pid``,
    ``epoch``, ``state``, ``reason``) in one mapping.
    """  # noqa: D205
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for event in events(server, "process", **labels):
        launch = (
            event.labels.get("host"),
            event.labels.get("group"),
            event.labels.get("rank"),
            event.fields.get("generation"),
        )
        latest[launch] = {**event.labels, **event.fields}
    return list(latest.values())


def serving_engine(server: Server, after: int | None = None) -> dict[str, Any]:
    """The main process that serves: the latest state (:func:`processes`)
    of the launch of group ``engine`` whose generation replica 0 serves, as
    the leader last sampled it, or in a second after the moment `after`
    when stated (an update's phase that changed which process serves).
    """  # noqa: D205
    generation = replica(server, after=after).generation
    assert generation is not None, "no main process serves"
    (serving,) = [
        process
        for process in processes(server, group="engine")
        if process["generation"] == generation
    ]
    return serving


def daemon_pid(server: Server) -> int:
    """The process that originally bound `server`'s admin socket: the
    credentials of its listener (``SO_PEERCRED``).

    Under the two-process supervisor shell (`hlse serve`), the foreground
    shell process (`server.pid`) spawns the serving daemon child that binds
    `admin.sock`. On Linux, ``SO_PEERCRED`` on an ``AF_UNIX`` stream socket
    stays fixed at the process that called ``listen()`` across ``SCM_RIGHTS``
    descriptor transfer, so this value stays identical across in-place daemon
    switchover and changes only if a new listener rebinds the socket.
    """  # noqa: D205
    credentials = struct.Struct("3i")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(str(server.admin_socket))
        pid, _, _ = credentials.unpack(
            connection.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, credentials.size
            )
        )
    return pid


def parent_pid(pid: int) -> int | None:
    """The parent process identifier of `pid` from ``/proc/<pid>/stat``, or
    ``None`` when `pid` is no longer present in ``/proc``.
    """  # noqa: D205
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # Process names in `/proc/<pid>/stat` are parenthesized and may contain
    # spaces or parentheses; parse fields starting after the final ')'.
    closing = stat.rfind(")")
    if closing < 0:
        return None
    fields = stat[closing + 1 :].split()
    if len(fields) < 2:
        return None
    return int(fields[1])


def admin_socket_identity(server: Server) -> tuple[int, int]:
    """The ``(listener_pid, inode)`` identity of `server`'s admin socket.

    In-place daemon switchover hands the listening socket descriptor over via
    ``SCM_RIGHTS`` without unlinking or rebinding `server.admin_socket`, so
    both the ``SO_PEERCRED`` listener PID and the socket inode stay identical
    across switchovers; an out-of-band restart that rebinds the socket changes
    them.
    """
    return (daemon_pid(server), server.admin_socket.stat().st_ino)
