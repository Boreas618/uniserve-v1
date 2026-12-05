"""An epoch change moves the requests in flight to a target epoch.

The target serves on trial until its trial lasted ``update_config.trial``,
when it commits by itself, or until a fault on trial rolls it back.

Qwen3-MoE streams a long greedy count. While it streams, ``hlse
serve`` run again changes what only a new epoch executes: the target's engines
start beside the serving ones on the same GPUs, open their sessions with the
host's buffer pool, map the weights they share and park. At the switch the
target is promoted and holds every new request, and the serving engines
drain, stepping their running requests until each ends or the drain's
deadline (``update_config.drain_s``) ends it as migratable, its blocks
committed under their keys, the partial last one too. Once the serving
engines' processes exited, the target instantiates its graphs, creates its KV
cache and admits; the daemon submits the migrated request again to the target
with the tokens it generated. The client reads one uninterrupted
stream, equal to the count the committed epoch decodes for the same request
alone, with the same usage.

- A change of the engine alone keeps the layout: the two epochs name the
  same regions, so every block the serving epoch committed is a hit of the
  target at once, on the device; the request that migrates pays one admission
  and the clone of its partial last block. The previous epoch's engine exits
  at the switch and keeps its weights for the trial; the commit releases
  them, and the quotas reserve the committed epoch alone. The deployment runs
  on one GPU, as two schedulers sharing their experts
  (``data_parallel_size = 2`` with expert parallelism), or as
  attention and expert workers exchanging through DeepEP.
- A change of the request slots (``max_running_requests``) is another
  layout (``shrink``): the target opens regions of its own, creates its KV
  cache in the memory the serving engines freed once they exited, and grows
  into the rest at the commit, so no segment is ever held by both epochs. A
  cached prompt reaches the target through the host tier, where the write
  policy stored its blocks.
- A change of the model's files keeps the layout and changes every key: the
  target loads its weights beside the serving epoch's and reads none of its
  blocks; the commit leaves its weights alone on the GPU, and a rollback,
  which the loss of the target's main process on trial causes, resumes the
  previous epoch on the weights it kept (``update_config.previous_epoch``)
  and finds the blocks the target evicted from the shared regions in the
  host tier or the remote store behind it.

A change is applied on a thread of its own
(:func:`hlse_testing.admin.changing`), whose response arrives once it
committed or rolled back, while the case reads the target on trial. A case
that reads the trial serves with a trial of :data:`READ_TRIAL`, one whose
target a fault rolls back with :data:`FAULT_TRIAL`, and one that reads
nothing of the trial with :data:`SHORT_TRIAL`. What the tests check is what
the admin API reports: ``hlse serve`` run again reports the revision the
change converged to and the current revision states the configuration that
serves; the observation store (``/admin/query``) holds the update as it entered
each phase (``log`` events of source ``update``), the main processes' states
(``process`` events), the epoch replica 0 executes
(``hlse_replica_epoch``), every GPU's quota and its reservations
(``hlse_gpu_quota_bytes``, ``hlse_gpu_reserved_bytes``) and the
prefix cache's counters. The tests print the time of every switch. Each
test's deployment runs a Storage Server of its own.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import signal
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from hlse_testing import admin, chat, client, updates
from hlse_testing.assets import CHECKPOINTS
from hlse_testing.deployments import HOST_CACHE_GIB, Deployments, two_hosts
from hlse_testing.packages import Config, merged
from hlse_testing.remote import RemoteHost
from hlse_testing.servers import Server, log_tail

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

NAME = "qwen3-epoch-change"
# Tokens the client reads before it asks for the change.
EARLY_TOKENS = 64

#: The count, greedy and with each token's logprob, whose tokens a stream
#: and a later response compare.
COUNT = chat.body(
    NAME,
    "Count from 1 to 5000, separated by commas and spaces. "
    "Write only the numbers.",
    16384,
    temperature=0,
    logprobs=True,
    **chat.NO_THINKING,
)
# A prompt of several blocks, whose blocks the serving epoch commits.
CACHED_PROMPT = "Describe the sea in one sentence. " * 40
# Options every deployment of the tests serves with: few captured graphs,
# so that epochs start while the count streams, and a small KV cache: 3 GiB
# hold 32768 tokens of Qwen3-30B-A3B at 96 KiB each.
OPTIONS: Config = {
    "model": CHECKPOINTS["qwen3"].model,
    "served_model_name": NAME,
    "kv_cache_config": {"arena_bytes": 3 << 30},
    "chat_config": {"reasoning_parser": "none"},
    "cuda_graph_config": {
        "prefill_token_sizes": [512],
        "decode_batch_sizes": [1, 2, 4, 8],
    },
}
# A change of another layout: fewer request slots than the default 128, which
# lay the epoch's device memory out anew (`proto::config::Layout`).
OTHER_LAYOUT: Config = {"max_running_requests": 64}
# The items of a GPU's quota an epoch holds while it serves.
EPOCH_ITEMS = ("weights", "cache_segment", "graph_pool", "process")

#: The trial of a case that reads the target on trial: longer than what the
#: case reads takes (a few reports of the schedulers, a few dozen tokens of
#: the stream), after which the change commits by itself.
READ_TRIAL: Config = {"update_config": {"trial": "1m"}}

#: The trial of a case whose target a fault rolls back: longer than the case
#: takes to read the trial and fault, so that the fault alone ends it.
FAULT_TRIAL: Config = {"update_config": {"trial": "30m"}}

#: The trial of a case that reads nothing of it: the change commits at once.
SHORT_TRIAL: Config = {"update_config": {"trial": "1s"}}

#: The failure kinds a trial that lost its target's main process states: the
#: serving trial controller's ``target_lost`` is ``Rollback`` by default, so
#: the loss rolls the update back at once, failed by the daemon's observation
#: of the process's exit or the engine's own report.
TARGET_LOST = ("process_exit", "process_exit_fault")

#: How long a stream may wait for its next line, in seconds (scaled): across
#: a switch, until the target serves the migrated request.
STREAM_GAP_S = 1800.0

#: How long the statistics a scheduler reports once a second take to include
#: what came before, in seconds (scaled): two report intervals. A hit is
#: counted when its admission's responses arrive, before the request computes,
#: so the counters are read once the report holding the query arrived and
#: another followed.
REPORT_SETTLE_S = 2.0

#: How long a request's prefix cache query takes to reach the observation
#: store, in seconds (scaled): the report that carries it follows within a
#: second.
QUERY_REPORTED_S = 30.0

#: How long a commit or a rollback takes to release what only one epoch held,
#: in seconds (scaled): the released epoch's processes finish their last
#: batch, exit, and their reservations end with them.
RELEASE_S = 120.0

#: How long the previous epoch's weights take to leave its GPU for host
#: storage once its target serves, in seconds (scaled): a copy of the
#: weights the target does not map.
MOVE_TO_HOST_S = 300.0


def _serve(
    deployments: Deployments,
    *configs: Config,
    host_gib: int = HOST_CACHE_GIB,
    calibration: Path | None = None,
) -> AbstractContextManager[Server]:
    """A deployment of Qwen3 with :data:`OPTIONS` and `configs` over them,
    its host tier `host_gib` GiB, its Storage Server copying by the transfer
    calibration `calibration` when one is given.
    """  # noqa: D205
    return deployments.serve(
        merged(OPTIONS, *configs), host_gib=host_gib, calibration=calibration
    )


def _topology(topology: str) -> Config:
    """The options of a deployment on the case's GPUs.

    ``single``: one GPU. ``experts``: two schedulers sharing their experts
    over the all-to-all. ``dedicated``: attention on the first GPU and the
    routed experts on the second, exchanging through DeepEP.
    """
    if topology == "single":
        return {}
    if topology == "experts":
        return {
            "data_parallel_size": 2,
            "moe_config": {"expert_parallel": True},
        }
    return merged(
        client.dedicated_experts(), {"moe_config": {"expert_parallel": True}}
    )


def _tokens(response: dict[str, Any]) -> list[str]:
    """The tokens of a response's first choice, from its logprobs."""
    return [
        entry["token"]
        for entry in response["choices"][0]["logprobs"]["content"]
    ]


def _ask(server: Server) -> tuple[list[str], dict[str, Any]]:
    """The count's tokens and usage for the request alone."""
    response = chat.complete(
        server.base_url, COUNT, server.scaled(chat.COMPLETION_S)
    )
    return _tokens(response), response["usage"]


def _chat(server: Server, prompt: str, tokens: int = 32) -> str:
    """The greedy response to `prompt`, of at most `tokens` tokens."""
    request = chat.body(NAME, prompt, tokens, temperature=0, **chat.NO_THINKING)
    return chat.content(chat.complete(server.base_url, request))


#: A greedy response's numerics: each token with its logprob and the
#: logprobs of the five likeliest tokens in its place.
Numerics = list[tuple[str, float, list[tuple[str, float]]]]


def _numerics(server: Server) -> Numerics:
    """The numerics of the greedy response to :data:`CACHED_PROMPT`, asked
    alone (:data:`Numerics`).

    They tell the case's two checkpoints apart where their text does not:
    both answer the prompt with the same tokens, their weights differing by
    about 1e-3 of a tensor's norm or less, but the logprobs of those tokens
    differ by tenths. One checkpoint's are the same to the bit for a request
    computed or found cached, and in another deployment of it, so two
    responses of one checkpoint compare equal.
    """  # noqa: D205
    request = chat.body(
        NAME,
        CACHED_PROMPT,
        32,
        temperature=0,
        logprobs=True,
        top_logprobs=5,
        **chat.NO_THINKING,
    )
    response = chat.complete(server.base_url, request)
    return [
        (
            entry["token"],
            entry["logprob"],
            [(top["token"], top["logprob"]) for top in entry["top_logprobs"]],
        )
        for entry in response["choices"][0]["logprobs"]["content"]
    ]


def _numerics_alone(deployments: Deployments, *configs: Config) -> Numerics:
    """The numerics (:func:`_numerics`) of a deployment of `configs` over
    :data:`OPTIONS` started for them alone: what a target of the same
    options responds with once it serves.
    """  # noqa: D205
    with _serve(deployments, *configs) as server:
        return _numerics(server)


class Streaming:
    """The count streaming on a thread of its own: the tokens it read, its
    usage, and how many tokens it had read when `mark` was called.

    ``started`` and ``read_at`` (one entry per token) are the host's clock in
    nanoseconds since the Unix epoch: the clock the case's daemon stamps its
    events with (:func:`admin.now`), since a case's server runs on the case's
    host.

    ``done`` is the stream's future, which ends with the stream and raises
    what the stream raised.
    """  # noqa: D205

    def __init__(self, server: Server) -> None:
        """Start streaming the count from `server`."""
        self.tokens: list[str] = []
        self.read_at: list[int] = []
        self.usage: dict[str, Any] | None = None
        self.marked: int | None = None
        self._ended = False
        # Notified with each line the stream reads and when it ends.
        self._changed = threading.Condition()
        executor = ThreadPoolExecutor(max_workers=1)
        # Read before the request is sent, so the server receives it after.
        self.started = time.time_ns()
        self.done: Future[None] = executor.submit(self._read, server)
        executor.shutdown(wait=False)

    def _read(self, server: Server) -> None:
        try:
            with httpx.stream(
                "POST",
                f"{server.base_url}/v1/chat/completions",
                json=chat.stream_options(COUNT),
                timeout=server.scaled(STREAM_GAP_S),
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    tokens, usage, done = chat.stream_tokens(line)
                    if done:
                        break
                    read = time.time_ns()
                    with self._changed:
                        self.tokens.extend(tokens)
                        self.read_at.extend(read for _ in tokens)
                        self.usage = usage or self.usage
                        self._changed.notify_all()
        finally:
            with self._changed:
                self._ended = True
                self._changed.notify_all()

    def wait_for(self, count: int) -> None:
        """Return once the stream read `count` tokens.

        Raises:
            AssertionError: When the stream ended first, or what the stream
                raised.
        """
        with self._changed:
            self._changed.wait_for(
                lambda: len(self.tokens) >= count or self._ended
            )
        if len(self.tokens) < count:
            self.done.result()
            # A count that read every token it asked for ended by its length:
            # the change took longer than the whole count, which ends no
            # stream early by itself.
            raise AssertionError(
                f"the stream ended early: {len(self.tokens)} of "
                f"{count} tokens read, of the "
                f"{COUNT['max_completion_tokens']} the count asks for"
            )

    def mark(self) -> None:
        """Note how many tokens the stream read until now (``marked``)."""
        with self._changed:
            self.marked = len(self.tokens)

    def join(self) -> None:
        """Return once the stream ended, raising what it raised."""
        self.done.result()


def _executing(server: Server, after: int | None = None) -> int:
    """The epoch that serves, as the leader states replica 0's: as it last
    sampled it, or in a second after the moment `after` when stated.
    """  # noqa: D205
    serving = admin.replica(server, after=after)
    assert serving.state == "serving", serving
    assert serving.epoch is not None, serving
    return serving.epoch


@dataclass
class Trial:
    """An epoch change on trial: the update as its trial began, the epoch on
    trial, the response the change's ``PUT`` will give, the daemon's clock
    before the change, after which its phases are read, and the moment its
    trial began, after which the gauges state the trial.
    """  # noqa: D205

    update: dict[str, Any]
    epoch: int
    response: Future[admin.Result]
    after: int
    began: int


def _until_trial(
    server: Server,
    after: int,
    response: Future[admin.Result],
    streams: list[Streaming] | None = None,
) -> admin.Event:
    """The update begun after the moment `after` as it entered its trial, or
    ended without one (its log event). A change whose command ended before
    either, refused or failed, fails the case at once with the command's
    reason and output.

    With `streams`, the count streams meanwhile: whenever the last of
    `streams` ends first, its result is read and the next count starts and
    is appended, so a request is in flight however long the target
    prepares.
    """  # noqa: D205
    phases = ("trial", "abandoned", "rolled_back")
    deadline = time.monotonic() + server.scaled(900)

    def entered() -> admin.Event | None:
        return next(
            (
                event
                for event in admin.logs(server, "update", after=after)
                if event.fields.get("phase") in phases
            ),
            None,
        )

    while True:
        if (event := entered()) is not None:
            return event
        if response.done():
            # The command prints its outcome after the update logged its
            # phases, so a trial that came first is in the log by now.
            if (event := entered()) is not None:
                return event
            ended = response.result()
            pytest.fail(
                f"the change ended before its trial (exit {ended.code}, "
                f"refused: {ended.refused}):\n{ended.output}"
            )
        if streams is not None and streams[-1].done.done():
            streams[-1].join()
            streams.append(Streaming(server))
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"no update log of phase in {phases} within "
                f"{server.scaled(900):.0f} s{log_tail(server.log_path)}"
            )
        time.sleep(admin.POLL_S)


@contextmanager
def _on_trial(
    server: Server, changes: Config, streams: list[Streaming] | None = None
) -> Iterator[Trial]:
    """Apply `changes` over the deployment's package as an epoch change, on
    a thread of its own; the change once its target is on trial, while the
    block runs. The block's end waits for the change's response.

    With `streams`, the count streams until the trial begins, the next count
    starting whenever the last ends (:func:`_until_trial`), so the
    last of `streams` is in flight across the switch.
    """  # noqa: D205
    after = admin.now(server)
    with admin.changing(server, changes) as response:
        entered = _until_trial(server, after, response, streams)
        update = entered.fields
        assert update["phase"] == "trial", update
        assert update["change"] == "epoch", update
        print(f"switch: {update['switch_ms']} ms")
        # The switch promoted the target before the trial began, so replica 0
        # executes it in every second the leader sampled since.
        executing = _executing(server, entered.time)
        assert executing == update["epoch"], (executing, update)
        yield Trial(update, executing, response, after, began=entered.time)


def _crossing(
    server: Server, streams: list[Streaming], promoted: int
) -> tuple[Streaming, admin.Event]:
    """The count of `streams` in flight when the target was promoted at the
    moment `promoted` (the update's ``switching`` event), once it ended, and
    the server's record of it (its ``request`` event).

    `streams` start one after another, so the crossing one is the last that
    started before the promotion; the server received it after it started
    and before the promotion (its ``arrival``), so the previous epoch
    admitted it.
    """  # noqa: D205
    crossing = max(
        (stream for stream in streams if stream.started < promoted),
        key=lambda stream: stream.started,
    )
    crossing.join()
    served = admin.wait_for(
        server,
        "request",
        lambda event: (
            crossing.started <= event.fields["arrival"] * 1e9 < promoted
        ),
        after=crossing.started,
        timeout_s=60,
        what="the crossing count's request event",
    )
    return crossing, served


def _committed(trial: Trial) -> dict[str, Any]:
    """The revision the change on trial converged to, once its trial ended
    and it committed by itself.
    """  # noqa: D205
    record = admin.revision(trial.response.result())
    assert record["effect"] == "epoch", record
    return record


def _fault(server: Server, trial: Trial) -> dict[str, Any]:
    """Kill the target's main process on trial, which rolls the update back
    at once (:data:`TARGET_LOST`); the update once it rolled back, which the
    change's response states as its reason (``409``).
    """  # noqa: D205
    target = admin.serving_engine(server, after=trial.began)["pid"]
    os.kill(target, signal.SIGKILL)
    update = admin.wait_for_log(
        server, "update", after=trial.after, phase="rolled_back"
    ).fields
    assert update["failure"]["kind"] in TARGET_LOST, update
    response = trial.response.result()
    assert response.code != 0, response.output
    return update


def _change_under_traffic(
    server: Server, streaming: Streaming, changes: Config
) -> tuple[int, list[Streaming]]:
    """Keep one request running throughout preparation, retaining every
    result, and apply `changes` as an epoch change, responded once it
    committed; returns the epoch it committed and the streams.

    A finite request can finish while a target prepares. Start the next with
    the same prompt and token limit so the test observes the migration of a
    live request regardless of the number of requests preparation spans.
    """  # noqa: D205
    streams = [streaming]
    after = admin.now(server)
    with admin.changing(server, changes) as response:
        update = _until_trial(server, after, response, streams).fields
        assert update["phase"] == "trial", update
        streams[-1].mark()
        epoch = update["epoch"]
        record = admin.revision(response.result())
    assert record["effect"] == "epoch", record
    return epoch, streams


def _quotas(server: Server, after: int | None = None) -> list[dict[str, Any]]:
    """Every GPU's quota of the deployment, each of whose reservations' bytes
    sum to no more than its limit, as the leader stated them in a second
    after the moment `after` (the daemon's clock now by default): each
    quota's ``limit`` and its ``reservations``, each with its ``item``,
    ``epochs`` and ``bytes``.
    """  # noqa: D205
    if after is None:
        after = admin.now(server)
    quotas: dict[tuple[str, str], dict[str, Any]] = {}

    def quota(labels: dict[str, str]) -> dict[str, Any]:
        gpu = (labels["host"], labels["gpu"])
        return quotas.setdefault(gpu, {"limit": None, "reservations": []})

    for sample in admin.gauge(server, "hlse_gpu_quota_bytes", after=after):
        quota(sample.labels)["limit"] = int(sample.value)
    for sample in updates.reservations(server, after=after):
        quota(sample.labels)["reservations"].append(
            {
                "item": sample.labels["item"],
                "epochs": updates.epochs_label(sample.labels["epochs"]),
                "bytes": int(sample.value),
            }
        )
    assert quotas, "the deployment reports no quota"
    for stated in quotas.values():
        used = sum(entry["bytes"] for entry in stated["reservations"])
        assert stated["limit"] is not None and used <= stated["limit"], stated
    return list(quotas.values())


def _epochs_of(quotas: list[dict[str, Any]], item: str) -> set[tuple[int, ...]]:
    """The sets of epochs holding the quotas' reservations of `item`."""
    return {
        tuple(entry["epochs"])
        for quota in quotas
        for entry in quota["reservations"]
        if entry["item"] == item
    }


def _cache_bytes_of(
    server: Server, epoch: int, after: int | None = None
) -> int:
    """The bytes of the KV cache segments `epoch` holds on the deployment's
    GPUs, in a second after the moment `after` (:func:`_quotas`).

    The quota states the segments of one scope and set of epochs as one
    reservation of their bytes together (``hlse_gpu_reserved_bytes``), so
    an epoch that gives segments back holds fewer bytes, not fewer
    reservations.
    """  # noqa: D205
    return sum(
        entry["bytes"]
        for quota in _quotas(server, after)
        for entry in quota["reservations"]
        if entry["item"] == "cache_segment" and epoch in entry["epochs"]
    )


def _released(server: Server, epoch: int, previous: set[int]) -> None:
    """Return once the quotas reserve the committed `epoch` alone and the
    previous epoch's main processes `previous` ended.

    The releases follow the commit's phase: the processes' exits are their
    ``process`` events and the reservations' ends the quotas' gauges, which
    are read every second.
    """  # noqa: D205
    server.wait_until(
        lambda: all(
            _epochs_of(_quotas(server), item) == {(epoch,)}
            for item in EPOCH_ITEMS
        ),
        RELEASE_S,
        "the quotas did not reserve the committed epoch alone",
    )
    server.wait_until(
        lambda: not previous & updates.running_engine_pids(server),
        RELEASE_S,
        "an engine of the previous epoch outlived the commit",
    )


def _counters(server: Server) -> dict[str, float]:
    """The prefix cache's counters of every epoch so far, in tokens: the
    tokens admissions looked up (``queries``, a request's prompt less its
    last token), the tokens of their hits (``hits``) and those of the hits
    loaded from the host tier (``host_hits``).
    """  # noqa: D205
    return {
        name: admin.counter(server, f"hlse_prefix_cache_{counter}_total")
        for name, counter in (
            ("queries", "queried_tokens"),
            ("hits", "hit_tokens"),
            ("host_hits", "host_hit_tokens"),
        )
    }


def _query_reported(server: Server, queries: float, what: str) -> None:
    """Return once the observation store counts more prefix cache queries
    than `queries`.

    The counters reach the store with the schedulers' reports, which no
    event announces, so they are read every second.
    """  # noqa: D205
    server.wait_until(
        lambda: _counters(server)["queries"] > queries, QUERY_REPORTED_S, what
    )


def _settled_counters(server: Server) -> dict[str, float]:
    """The counters once the report after the latest one arrived.

    No report states a sequence number or the requests it counts, so the
    reports of what came before are waited for by their interval.
    """
    time.sleep(server.scaled(REPORT_SETTLE_S))
    return _counters(server)


def _found(
    server: Server, ask: Callable[[], str]
) -> tuple[str, dict[str, float]]:
    """What `ask` responds, and how much each prefix cache counter grew over
    it: the tokens its admission found cached, per tier.

    The counters before `ask` are read after the reports of the admissions
    before it, so the growth counts `ask`'s admission alone. `ask` must look
    its prompt up: a deployment without ``prefix_caching`` counts no query.
    """  # noqa: D205
    before = _settled_counters(server)
    response = ask()
    _query_reported(
        server,
        before["queries"],
        "the request's prefix cache query was not reported",
    )
    after = _settled_counters(server)
    return response, {name: after[name] - before[name] for name in after}


def _reused_by_the_migrated_request(
    server: Server, before: dict[str, float]
) -> None:
    """The target's admission of the migrated request found every token it
    looked up cached: the blocks the serving epoch committed under their
    keys, the partial last one by its tail key, so admission leaves only the
    last emitted token to compute.
    """  # noqa: D205
    _query_reported(
        server,
        before["queries"],
        "the migrated request's cache query was not reported",
    )
    after = _settled_counters(server)
    reused = after["hits"] - before["hits"]
    queried = after["queries"] - before["queries"]
    assert reused == queried > 0, (reused, queried)


@pytest.mark.parametrize(
    "topology",
    [
        "single",
        pytest.param("experts", marks=pytest.mark.gpus(2)),
        pytest.param("dedicated", marks=pytest.mark.gpus(2)),
    ],
)
def test_an_epoch_change_continues_a_streaming_request_and_commits(
    deployments: Deployments,
    topology: str,
):
    with _serve(deployments, _topology(topology), READ_TRIAL) as server:
        serving = _executing(server)
        engines_before = updates.running_engine_pids(server)
        # Every GPU's quota reserves the serving epoch alone, within its
        # limit: its weights, KV cache segments, graph pool and process.
        quotas = _quotas(server)
        for item in EPOCH_ITEMS:
            assert _epochs_of(quotas, item) == {(serving,)}, quotas

        change = updates.epoch_change(1)
        streaming = Streaming(server)
        streaming.wait_for(EARLY_TOKENS)
        _query_reported(
            server, 0, "the original request's cache query was not reported"
        )
        counters = _counters(server)
        # A change of the media pool's depth alone keeps the layout.
        with _on_trial(server, change) as trial:
            streaming.mark()
            assert trial.epoch != serving
            assert trial.update["shrink"] is False, trial.update

            # The target serves on trial once the previous epoch drained
            # and its processes exited: the target settles its memory only
            # then. The previous epoch keeps its weights for the trial
            # (``update_config.previous_epoch`` defaults to ``weights``), so
            # the weights and the segments of the regions both name are
            # reserved once, held by both, and only the target's process
            # and graph pool remain.
            assert not engines_before & updates.running_engine_pids(server), (
                engines_before
            )
            quotas = _quotas(server, trial.began)
            both = (serving, trial.epoch)
            assert _epochs_of(quotas, "weights") == {both}, quotas
            assert both in _epochs_of(quotas, "cache_segment"), quotas
            assert _epochs_of(quotas, "process") == {(trial.epoch,)}, quotas

            # The trial ends while the count streams on the target.
            streaming.wait_for(streaming.marked + 64)
            _reused_by_the_migrated_request(server, counters)
            record = _committed(trial)
        print(f"committed: {json.dumps(record)}")
        # The leader's last sample may predate the commit, still stating the
        # previous epoch: read one taken after it.
        assert _executing(server, after=admin.now(server)) == trial.epoch
        configured = admin.current(server).config["worker_config"]
        assert (
            configured["host_queue_depth"]
            == change["worker_config"]["host_queue_depth"]
        ), configured
        # The commit released everything only the previous epoch held: the
        # segments the target mapped are its own on the quota now, and the
        # previous epoch's engine exited, its reservations ending with it.
        _released(server, trial.epoch, engines_before)
        streaming.join()
        reference, reference_usage = _ask(server)

    assert len(streaming.tokens) > streaming.marked, (
        "the stream ended before the target served"
    )
    assert streaming.tokens == reference
    assert streaming.usage == reference_usage


def test_a_target_continues_a_request_from_its_predecessors_device_blocks(
    deployments: Deployments,
):
    """A target of the same layout reads the streaming request's blocks
    where the serving epoch left them: with no host tier, every token the
    request computed is a device hit of its admission on the target, and the
    stream is the count alone. A prompt the serving epoch cached before the
    change is found as deep on the committed target, which learned the
    pool's catalogue before it served.
    """  # noqa: D205
    with _serve(
        deployments, {"kv_cache_config": {"host_tier": False}}, SHORT_TRIAL
    ) as server:
        response = _chat(server, CACHED_PROMPT)
        cached_response, before = _found(
            server, lambda: _chat(server, CACHED_PROMPT)
        )
        assert cached_response == response and before["hits"] > 0, before

        change = updates.epoch_change(1)
        streaming = Streaming(server)
        streaming.wait_for(EARLY_TOKENS)
        _query_reported(
            server, 0, "the original request's cache query was not reported"
        )
        counters = _counters(server)

        with _on_trial(server, change) as trial:
            streaming.mark()
            _committed(trial)
        streaming.wait_for(streaming.marked + 64)
        _reused_by_the_migrated_request(server, counters)
        host_hits = _counters(server)["host_hits"]
        assert host_hits == counters["host_hits"], (host_hits, counters)
        streaming.join()
        reference, reference_usage = _ask(server)
        cached_response, after = _found(
            server, lambda: _chat(server, CACHED_PROMPT)
        )

    assert len(streaming.tokens) > streaming.marked, (
        "the stream ended before the target served"
    )
    assert streaming.tokens == reference
    assert streaming.usage == reference_usage
    assert cached_response == response
    assert after["hits"] == before["hits"], (after, before)


def test_a_change_of_the_engine_alone_finds_device_blocks_without_a_host_tier(
    deployments: Deployments,
):
    """With no host tier and no request in flight across the change, the
    committed target finds a prompt the serving epoch cached as deep on the
    device as the serving epoch did, and responds to it as before: the two
    epochs share their regions, and the target learned the pool's catalogue
    before it served.
    """  # noqa: D205
    with _serve(
        deployments, {"kv_cache_config": {"host_tier": False}}, SHORT_TRIAL
    ) as server:
        response = _chat(server, CACHED_PROMPT)
        cached_response, before = _found(
            server, lambda: _chat(server, CACHED_PROMPT)
        )
        assert cached_response == response and before["hits"] > 0, before

        change = updates.epoch_change(1)
        with _on_trial(server, change) as trial:
            _committed(trial)

        cached_response, after = _found(
            server, lambda: _chat(server, CACHED_PROMPT)
        )
        assert cached_response == response
        assert after["hits"] == before["hits"], (after, before)


# Distinct prompts whose blocks together outgrow the device KV cache (32768
# tokens), pushing out the blocks of a prompt asked before them, which the
# host tier keeps.
EVICTING_FILLS = 6
# A prompt longer than one segment of the KV cache (an eighth of its 32768
# tokens).
FILL_PROMPT = "Name one colour of the rainbow. " * 900


def _fill(server: Server, first: int) -> None:
    """Asks `EVICTING_FILLS` fill prompts numbered from `first`, whose blocks
    push older blocks out of the device KV cache.
    """  # noqa: D205
    for index in range(first, first + EVICTING_FILLS):
        _chat(server, f"{index}: {FILL_PROMPT}", tokens=1)


def test_a_resource_change_continues_requests_with_a_smaller_cache(
    deployments: Deployments,
):
    """Quotas, queue depth and cache capacity change through an epoch."""
    changes = {
        "mem_fraction_static": 0.8,
        "device_config": {"queue_depth": 3},
        "kv_cache_config": {"arena_bytes": 3 << 30, "host_gib": 8},
    }
    # The cache also holds the executor's scratch units. Both capacities must
    # fit the full count beside those units throughout the target's
    # preparation.
    with _serve(
        deployments, {"kv_cache_config": {"arena_bytes": 6 << 30}}, SHORT_TRIAL
    ) as server:
        before = _executing(server)
        streaming = Streaming(server)
        streaming.wait_for(EARLY_TOKENS)
        epoch, streams = _change_under_traffic(server, streaming, changes)
        assert epoch != before
        configured = admin.current(server).config
        assert configured["mem_fraction_static"] == 0.8
        assert configured["device_config"]["queue_depth"] == 3
        assert configured["kv_cache_config"]["arena_bytes"] == 3 << 30
        assert configured["kv_cache_config"]["host_gib"] == 8
        for stream in streams:
            stream.join()
        reference, usage = _ask(server)
        for stream in streams:
            assert stream.tokens == reference
            assert stream.usage == usage


def test_a_change_of_the_engine_alone_invalidates_nothing(
    deployments: Deployments,
):
    with _serve(deployments, READ_TRIAL) as server:
        serving = _executing(server)
        # The prompt's blocks are computed once and then found cached, on the
        # device and, once pushed out of it, in the host tier.
        response = _chat(server, CACHED_PROMPT)
        cached_response, device_before = _found(
            server, lambda: _chat(server, CACHED_PROMPT)
        )
        assert cached_response == response and device_before["hits"] > 0, (
            cached_response,
            device_before,
        )
        _fill(server, 0)
        _, host_before = _found(server, lambda: _chat(server, CACHED_PROMPT))
        assert host_before["host_hits"] > 0, host_before

        # Another media pool depth changes none of the weights or keys: the
        # target maps every weight the serving epoch holds.
        change = updates.epoch_change(1)
        with _on_trial(server, change) as trial:
            weights = _epochs_of(_quotas(server, trial.began), "weights")
            assert weights == {(serving, trial.epoch)}, weights
            _committed(trial)

        # The committed epoch finds as many of the prompt's tokens cached,
        # on the device and in the host tier, and responds to it as before.
        cached_response, device_after = _found(
            server, lambda: _chat(server, CACHED_PROMPT)
        )
        assert cached_response == response
        assert device_after["hits"] == device_before["hits"], device_after
        _fill(server, EVICTING_FILLS)
        _, host_after = _found(server, lambda: _chat(server, CACHED_PROMPT))
        assert (host_after["hits"], host_after["host_hits"]) == (
            host_before["hits"],
            host_before["host_hits"],
        ), (host_after, host_before)


def test_a_change_of_layout_moves_device_memory_and_reaches_the_host_tier(
    deployments: Deployments,
):
    """A change of the request slots is another layout. The target opens
    regions of its own and creates its KV cache in the device memory the
    serving engines freed once they drained and exited, so no segment is held
    by the two epochs at once (R10). The
    streaming request migrates at the drain's deadline and computes on the
    target what it reaches through the host tier. A prompt the serving epoch
    cached is found as deep as before, every block of it loaded from the host
    tier, where the write policy stored it.
    """  # noqa: D205
    with _serve(deployments, READ_TRIAL) as server:
        serving = _executing(server)
        engines_before = updates.running_engine_pids(server)
        held = _cache_bytes_of(server, serving)
        response = _chat(server, CACHED_PROMPT)
        _, cached = _found(server, lambda: _chat(server, CACHED_PROMPT))
        assert cached["hits"] > 0, cached

        streaming = Streaming(server)
        streaming.wait_for(EARLY_TOKENS)
        with _on_trial(server, OTHER_LAYOUT) as trial:
            streaming.mark()
            assert trial.update["shrink"] is True, trial.update

            # The two layouts' device memory is never in two regions: no
            # segment is reserved for both epochs, the drained epoch, whose
            # processes exited, holds fewer than it did, and the target holds
            # the rest.
            quotas = _quotas(server, trial.began)
            assert (serving, trial.epoch) not in _epochs_of(
                quotas, "cache_segment"
            ), quotas
            assert _cache_bytes_of(server, serving, trial.began) < held, quotas
            assert _cache_bytes_of(server, trial.epoch, trial.began) > 0, quotas

            # The migrated request streams on the target, so its admission
            # is counted before the cached prompt's is read.
            streaming.wait_for(streaming.marked + 64)
            cached_response, found = _found(
                server, lambda: _chat(server, CACHED_PROMPT)
            )
            assert cached_response == response
            assert found["hits"] == cached["hits"], (found, cached)
            assert found["host_hits"] == found["hits"], found
            _committed(trial)

        configured = admin.current(server).config
        assert configured["max_running_requests"] == 64, configured
        _released(server, trial.epoch, engines_before)
        streaming.join()
        reference, reference_usage = _ask(server)

    assert len(streaming.tokens) > streaming.marked, (
        "the stream ended before the target served"
    )
    assert streaming.tokens == reference
    assert streaming.usage == reference_usage


def _tensor_group(ranks: list[str], degree: int) -> Config:
    """The options of one replica of `degree` tensor-parallel ranks on the
    devices `ranks` names (``cuda:0-3`` on this host, ``<host>/cuda:0-3`` on
    another host of the deployment).
    """  # noqa: D205
    return client.layout(
        [
            {
                "id": "model",
                "ranks": ranks,
                "queue_depth": 2,
                "blocks": {"model": {"tensor_parallel_size": degree}},
            }
        ]
    )


def _tensor_parallel(degree: int) -> Config:
    """The options of one replica of `degree` tensor-parallel ranks on the
    case's first `degree` GPUs.
    """  # noqa: D205
    return _tensor_group([f"cuda:{rank}" for rank in range(degree)], degree)


def _counted(tokens: list[str]) -> int:
    """How many numbers of the count `tokens` spell, each one more than the
    one before from 1; the last, which the stream may have cut, is left out.
    """  # noqa: D205
    numbers = "".join(tokens).split(", ")[:-1]
    assert numbers == [str(n) for n in range(1, len(numbers) + 1)], numbers
    return len(numbers)


#: The checkpoints a change of the tensor-parallel degree serves: Qwen3-MoE
#: splits its attention heads and every expert's width; Qwen3.6 also its
#: gated delta layers' heads and channels; Qwen3.8 Flash Next's NVFP4
#: experts are padded to another width at each degree (160 of 640 columns a
#: rank at four, padded to 192), which the target converts on its GPUs.
DEGREE_CHECKPOINTS = [
    "qwen3",
    pytest.param("qwen3.6", marks=pytest.mark.model("qwen3.6")),
    pytest.param(
        "qwen3.8-flash-next-nvfp4", marks=pytest.mark.model("qwen4_exp")
    ),
]


def _degree_model(checkpoint: str) -> Config:
    """The model options of a degree change of `checkpoint`. Qwen3.8 Flash
    Next caches its keys and values in E4M3, as its release deployment does:
    a drain lends no E4M3 page (its scale lies in the engine's per-page
    state, outside the page's bytes), so its crossing count computes its
    state again on the target.
    """  # noqa: D205
    model: Config = {"model": CHECKPOINTS[checkpoint].model}
    if checkpoint == "qwen3.8-flash-next-nvfp4":
        model["kv_cache_config"] = {"dtype": "float8_e4m3fn"}
    return model


def _degree_changed(
    server: Server, target: Config
) -> tuple[dict[str, int], dict[str, int]]:
    """Change the serving deployment's layout to `target`, another
    tensor-parallel degree, while a count streams across the switch, and
    hold the count to its contract: the count the serving epoch admitted
    before the promotion reads tokens past it, reaches its full length and
    counts on without a break. Returns, once the change committed and the
    previous epoch's engines ended, the bytes each rank the leader states
    read from the checkpoint and those it derived, by rank.
    """  # noqa: D205
    engines_before = updates.running_engine_pids(server)
    streams = [Streaming(server)]
    streams[0].wait_for(EARLY_TOKENS)
    # The target derives its weights before its switch, which can take
    # longer than one count streams: the count starts again whenever it
    # ends, so a count is in flight when the target is promoted.
    with _on_trial(server, target, streams) as trial:
        assert trial.update["shrink"] is True, trial.update
        promoted = admin.wait_for_log(
            server, "update", after=trial.after, phase="switching"
        ).time
        crossing, served = _crossing(server, streams, promoted)
        _committed(trial)

    # Once the previous epoch's engines ended, their series are stale, and
    # the gauges state the committed epoch's ranks alone.
    _released(server, trial.epoch, engines_before)
    after = admin.now(server)
    read = {
        sample.labels["rank"]: int(sample.value)
        for sample in admin.gauge(
            server, "hlse_weights_checkpoint_bytes", after=after
        )
    }
    derived = {
        sample.labels["rank"]: int(sample.value)
        for sample in admin.gauge(
            server, "hlse_weights_derived_bytes", after=after
        )
    }

    assert any(read_at > promoted for read_at in crossing.read_at), (
        "the crossing count read no token past the promotion"
    )
    count = COUNT["max_completion_tokens"]
    assert served.fields["finish_reason"] == "length", served
    assert crossing.usage is not None, "the count reported no usage"
    assert crossing.usage["completion_tokens"] == count, crossing.usage
    _counted(crossing.tokens)
    return read, derived


# Each change of degree leases the GPUs of the larger of its two degrees.
@pytest.mark.parametrize(
    ("serving", "target"),
    [
        pytest.param(2, 4, marks=pytest.mark.gpus(4)),
        pytest.param(4, 2, marks=pytest.mark.gpus(4)),
        pytest.param(4, 8, marks=pytest.mark.gpus(8)),
        pytest.param(8, 4, marks=pytest.mark.gpus(8)),
    ],
)
@pytest.mark.parametrize("checkpoint", DEGREE_CHECKPOINTS)
def test_a_change_of_tensor_parallel_degree_copies_the_weights_between_gpus(
    deployments: Deployments, checkpoint: str, serving: int, target: int
):
    """A change of the tensor-parallel degree is another layout: the target
    replica starts beside the serving one on the case's first GPUs (on the
    serving replica's GPUs and more for a larger degree, on part of them for
    a smaller one) and takes every weight from the copies the serving
    epoch's GPUs hold, sliced anew for its ranks, through the Storage
    Server's copy manifests within each GPU and over the links between them:
    no rank of the committed epoch reads a byte from the checkpoint
    (``hlse_weights_checkpoint_bytes``), and each derived its weights
    (``hlse_weights_derived_bytes``). The count streaming across the
    switch moves to the target, which continues it, so the client reads one
    uninterrupted count.
    """  # noqa: D205
    with _serve(
        deployments,
        _degree_model(checkpoint),
        _tensor_parallel(serving),
        READ_TRIAL,
    ) as server:
        read, derived = _degree_changed(server, _tensor_parallel(target))

    assert read == dict.fromkeys(map(str, range(target)), 0), read
    assert set(derived) == set(read), derived
    assert all(bytes_ > 0 for bytes_ in derived.values()), derived


def _over_two_hosts(peer: RemoteHost, degree: int) -> Config:
    """One tensor-parallel group of `degree` ranks, four or eight: this
    host's four GPUs, and for eight also four GPUs of the second host `peer`.
    """  # noqa: D205
    ranks = ["cuda:0-3"]
    if degree == 8:
        ranks.append(f"{peer.name}/cuda:0-3")
    return _tensor_group(ranks, degree)


# Each host serves the deployment on four GPUs: this host's leased ones and
# the peer host's (``--peer-devices``).
@pytest.mark.gpus(4)
@pytest.mark.parametrize(("serving", "target"), [(4, 8), (8, 4)])
@pytest.mark.parametrize("checkpoint", DEGREE_CHECKPOINTS)
def test_a_tensor_group_over_two_hosts_changes_its_degree_in_place(
    deployments: Deployments,
    peer_host: RemoteHost,
    checkpoint: str,
    serving: int,
    target: int,
):
    """A tensor-parallel group of four ranks on this host becomes one of
    eight over this host and a second one in the same NVLink domain (this
    host's four GPUs and four of the peer's), or the other way, by an epoch
    update of the deployment over both hosts (``hosts``, the second host's
    daemon joining the leader). The ranks of the committed epoch take their
    weights from the copies the serving epoch's GPUs hold, on either host,
    through the Storage Servers' copy manifests: from eight ranks to four,
    the slices of this host's ranks that the peer's GPUs held cross from
    the peer. Every rank the leader states, those of this host's main
    process, read no byte from the checkpoint
    (``hlse_weights_checkpoint_bytes``) and derived its weights
    (``hlse_weights_derived_bytes``). The count streaming across the
    switch continues on the target unbroken.
    """  # noqa: D205
    config = merged(
        OPTIONS,
        _degree_model(checkpoint),
        two_hosts(peer_host),
        _over_two_hosts(peer_host, serving),
        READ_TRIAL,
    )
    with (
        deployments.serve(config, serving=False) as server,
        deployments.follower(peer_host, server),
    ):
        read, derived = _degree_changed(
            server, _over_two_hosts(peer_host, target)
        )

    # Ranks 0-3 lie on this host in both layouts.
    here = {str(rank) for rank in range(4)}
    assert here <= set(read), read
    assert all(bytes_ == 0 for bytes_ in read.values()), read
    assert set(derived) == set(read), derived
    assert all(bytes_ > 0 for bytes_ in derived.values()), derived


def _numbered_over_two_hosts(peer: RemoteHost, degree: int) -> Config:
    """One tensor-parallel group of `degree` ranks, four or eight, stated by
    the rank-layout shorthand alone, so an epoch update places its ranks: four
    on this host, and for eight four more on the second host `peer`
    (``device_config.worker_hosts``), each host's numbered from GPU 0.
    """  # noqa: D205
    hosts = [peer.name] if degree == 8 else []
    return {
        "tensor_parallel_size": degree,
        "device_config": {"worker_hosts": hosts},
    }


# One placement the leader logs per host of the target: the host, the GPUs of
# its ranks in rank order, each rank's bytes on each of those GPUs, the GPU
# each rank runs on, and the bytes those placed and the numbered order find.
PLACED = "placed the target's ranks on the GPUs holding their weights"


@dataclass(frozen=True)
class _Placement:
    host: str
    devices: list[int]
    local: list[list[int]]
    placed: list[int]
    local_bytes: int
    numbered_local_bytes: int


def _placements(log: Path) -> list[_Placement]:
    """The placements the leader's log `log` states (:data:`PLACED`)."""

    def field(line: str, name: str, pattern: str) -> str:
        match = re.search(rf"\b{name}=({pattern})", line)
        assert match, f"no {name} in {line!r}"
        return match.group(1)

    placements = []
    text = log.read_text(encoding="utf-8", errors="replace")
    for line in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines():
        if PLACED not in line:
            continue
        placements.append(
            _Placement(
                host=field(line, "host", r"\S+"),
                devices=json.loads(field(line, "devices", r"\[[^\]]*\]")),
                local=json.loads(field(line, "local", r"\[\[.*?\]\]")),
                placed=json.loads(field(line, "placed", r"\[[^\]]*\]")),
                local_bytes=int(field(line, "local_bytes", r"\d+")),
                numbered_local_bytes=int(
                    field(line, "numbered_local_bytes", r"\d+")
                ),
            )
        )
    return placements


def _most_bytes(placement: _Placement) -> int:
    """The most bytes any assignment of the host's GPUs to its ranks finds
    on them, by every ordering of its GPUs.
    """  # noqa: D205
    return max(
        sum(row[column] for row, column in zip(placement.local, order))
        for order in itertools.permutations(range(len(placement.devices)))
    )


@pytest.mark.gpus(4)
@pytest.mark.parametrize(("serving", "target"), [(4, 8), (8, 4)])
@pytest.mark.parametrize("checkpoint", DEGREE_CHECKPOINTS)
def test_a_tensor_group_over_two_hosts_placed_by_its_weights_changes_its_degree(
    deployments: Deployments,
    peer_host: RemoteHost,
    checkpoint: str,
    serving: int,
    target: int,
):
    """A tensor-parallel group whose configuration states no devices changes
    its degree between four ranks on this host and eight over this host and
    a second one in the same NVLink domain, and the leader places the
    target's ranks on the GPUs that hold their weights: each host's ranks run
    in the order of the most bytes the host's description shows any order of
    its GPUs finding, more than the numbered order finds on this host, whose
    GPUs hold the serving epoch's slices either way. The ranks of this host's
    main process read no byte from the checkpoint and derived their weights,
    and the count streaming across the switch continues on the target
    unbroken.
    """  # noqa: D205
    config = merged(
        OPTIONS,
        _degree_model(checkpoint),
        two_hosts(peer_host),
        _numbered_over_two_hosts(peer_host, serving),
        READ_TRIAL,
    )
    with (
        deployments.serve(config, serving=False) as server,
        deployments.follower(peer_host, server),
    ):
        read, derived = _degree_changed(
            server, _numbered_over_two_hosts(peer_host, target)
        )
        assert server.log_path is not None
        placements = _placements(server.log_path)

    # One placement per host of the target: the peer's ranks are the target's
    # from four ranks to eight alone.
    hosts = [placement.host for placement in placements]
    targets = [peer_host.here, peer_host.name][: target // 4]
    assert sorted(hosts) == sorted(targets), placements
    for placement in placements:
        found = sum(
            row[placement.devices.index(gpu)]
            for row, gpu in zip(placement.local, placement.placed)
        )
        assert found == placement.local_bytes, placement
        assert found == _most_bytes(placement), placement
        assert sorted(placement.placed) == sorted(placement.devices), placement
    here = [p for p in placements if p.host == peer_host.here]
    assert all(p.local_bytes > p.numbered_local_bytes for p in here), here

    assert {str(rank) for rank in range(4)} <= set(read), read
    assert all(bytes_ == 0 for bytes_ in read.values()), read
    assert set(derived) == set(read), derived
    assert all(bytes_ > 0 for bytes_ in derived.values()), derived


# The share of the GPU a deployment whose target loads every weight again
# serves with: both epochs' weights, the target's graph pool and the KV
# regions fit in it.
WEIGHTS_SHARE: Config = {"mem_fraction_static": 0.9}


def _model_change() -> Config:
    """The options of an epoch change to another checkpoint of the model,
    of the same files but for other weights.

    Skips the calling case when no repository publishes that checkpoint, so
    a case asks for it before its deployment starts.
    """  # noqa: D205
    return {"model": CHECKPOINTS["qwen3-other-weights"].model}


def _kept(previous_epoch: str) -> Config:
    """The options of a deployment whose updates keep the previous epoch as
    `previous_epoch` (``update_config.previous_epoch``) through their trial.
    """  # noqa: D205
    return {"update_config": {"previous_epoch": previous_epoch}}


def _weights_of(
    server: Server, after: int | None = None
) -> set[tuple[int, ...]]:
    """The sets of epochs holding weights on the deployment's GPUs, in a
    second after the moment `after` (:func:`_quotas`).
    """  # noqa: D205
    return _epochs_of(_quotas(server, after), "weights")


def _last_update(server: Server) -> dict[str, Any]:
    """The update as it entered its latest phase: the fields of the latest
    ``log`` event of source ``update``.
    """  # noqa: D205
    entered = admin.logs(server, "update")
    assert entered, "the deployment recorded no update"
    return entered[-1].fields


@pytest.mark.parametrize(
    ("previous_epoch", "end"),
    [
        # The target serves without the predecessor's weights of the
        # changed files: they are loaded, not mapped.
        pytest.param("weights", "commit", marks=pytest.mark.missing_state),
        ("weights", "rollback"),
        ("host", "rollback"),
    ],
)
def test_a_change_of_model_files_loads_the_targets_weights(
    deployments: Deployments, previous_epoch: str, end: str
):
    """An epoch change to other model files of the same model loads the
    target's changed weights from them beside the serving epoch's and maps
    the tensors both checkpoints hold alike. A switch to other model files
    migrates no request: the draining side runs every request it holds to
    its end (``update_config.drain_s`` reads none of it), so the count the
    previous epoch admitted before the promotion streams on there past the
    promotion, uninterrupted, to its own length with its full usage, and the
    trial begins once it ended; a count started after the promotion streams
    on the target. The target responds with its weights, as its
    checkpoint served alone responds (:func:`_numerics`). The commit leaves
    its weights alone on the GPU; a rollback, which the loss of the target's
    main process causes, responds as before on the previous epoch, started
    again on the weights it kept on the GPU, or on the weights it kept in
    host storage, which return to the GPU first.
    """  # noqa: D205
    change = _model_change()
    target = _numerics_alone(deployments, WEIGHTS_SHARE, change)
    trial_length = READ_TRIAL if end == "commit" else FAULT_TRIAL
    # A previous epoch kept in host storage moves its weights there and back
    # as Transfer Server copies, which copy by the calibration of the case's
    # GPU and host.
    calibration = (
        deployments.calibration() if previous_epoch == "host" else None
    )
    with _serve(
        deployments,
        WEIGHTS_SHARE,
        trial_length,
        _kept(previous_epoch),
        calibration=calibration,
    ) as server:
        serving = _numerics(server)
        assert serving != target, "the checkpoints respond alike"
        previous = _executing(server)
        assert _weights_of(server) == {(previous,)}
        streams = [Streaming(server)]
        streams[0].wait_for(EARLY_TOKENS)

        rolled: dict[str, Any] | None = None
        # The target loads every changed weight before its switch, longer
        # than one count streams: the count starts again whenever it ends, so
        # a count is in flight when the target is promoted.
        with _on_trial(server, change, streams) as trial:
            epoch = trial.epoch
            update = trial.update
            assert update["shrink"] is False, update

            # The count the previous epoch admitted before the promotion is
            # judged by events alone, whenever the target loads: its
            # admission before the promotion, and its tokens after it.
            promoted = admin.wait_for_log(
                server, "update", after=trial.after, phase="switching"
            ).time
            crossing, served = _crossing(server, streams, promoted)
            assert any(read > promoted for read in crossing.read_at), (
                "the crossing count read no token past the promotion"
            )
            count = COUNT["max_completion_tokens"]
            assert served.fields["finish_reason"] == "length", served
            assert served.fields["output_tokens"] == count, served
            assert crossing.usage is not None, "the count reported no usage"
            assert crossing.usage["completion_tokens"] == count, crossing.usage

            # A count started on trial streams on the target.
            streaming = Streaming(server)
            streaming.wait_for(EARLY_TOKENS)

            if previous_epoch == "host":
                # The previous epoch's weights the target does not map leave
                # its GPU for host storage while the target serves, which no
                # event announces: the GPU's quota then reserves none of them
                # for the previous epoch alone. The update states the bytes
                # it moved in the phase it enters next.
                server.wait_until(
                    lambda: (previous,) not in _weights_of(server),
                    MOVE_TO_HOST_S,
                    "the previous epoch's weights did not move",
                )

            # Both epochs hold the tensors the checkpoints share; the
            # previous epoch keeps its other weights on the GPU, or in host
            # storage, which leaves no weights of the previous epoch alone in
            # the GPU's quota.
            shared = {(previous, epoch)}
            if previous_epoch == "host":
                assert _weights_of(server) - shared == {(epoch,)}
            else:
                assert _weights_of(server) - shared == {(previous,), (epoch,)}

            if end == "commit":
                _committed(trial)
            else:
                # The target responds with its own weights, asked alone once
                # every count ended: a response sharing its batch may part
                # from one computed alone.
                for stream in [*streams, streaming]:
                    stream.join()
                assert _numerics(server) == target
                rolled = _fault(server, trial)
                print(f"rolled back: {json.dumps(rolled)}")

        # The update states what the previous epoch kept through the trial,
        # and, kept in host storage, that the node moved its weights there.
        ended = rolled if rolled is not None else _last_update(server)
        assert ended["previous_epoch_kept"] == previous_epoch, ended
        if previous_epoch == "host":
            assert not ended["host_refused"], ended
            assert ended["moved_to_host_bytes"] > 0, ended

        if end == "commit":
            # The weights' reservations end once the released epoch's
            # processes exited, which the quota states.
            server.wait_until(
                lambda: _weights_of(server) == {(epoch,)},
                RELEASE_S,
                "the previous epoch's weights outlived the commit",
            )
            for stream in [*streams, streaming]:
                stream.join()
            # The committed epoch responds with the target's weights, asked
            # alone once every count ended.
            assert _numerics(server) == target
            return
        # The leader's last sample may be the failed target's, taken before
        # the rollback promoted the previous epoch: read one taken after it.
        assert _executing(server, after=admin.now(server)) == previous
        streaming.join()
        assert _numerics(server) == serving
        server.wait_until(
            lambda: _weights_of(server) == {(previous,)},
            RELEASE_S,
            "the target's weights outlived the rollback",
        )


# A prompt of 17 blocks of 64 tokens, which the fill prompts cached after it
# push out of a small host tier, and which a rollback prefetches from the
# remote store whole.
LONG_CACHED_PROMPT = "Describe the sea in one sentence. " * 160

#: The host tier of the remote store's case, in GiB: smaller than the blocks
#: the target's fills store, so the rollback finds the prompt's blocks in
#: the remote store rather than on the host.
SMALL_HOST_GIB = 1

#: The host storage the deployment's Storage Server gives Mooncake, in GiB:
#: room for every block the case stores, below the share at which Mooncake's
#: master evicts the oldest objects.
MOONCAKE_SEGMENT_GIB = 8


#: How the updates of a deployment whose rollback reads back evicted blocks
#: run: a trial a fault rolls back, and the requests a switch migrates
#: computing their state again, since the target reads none of the serving
#: epoch's keys.
RECOMPUTED: Config = merged(
    FAULT_TRIAL, {"update_config": {"in_flight": "recompute"}}
)


def _rollback_reads_back_evicted_blocks(
    server: Server, prompt: str, target: Numerics
) -> None:
    """A change to other model files keeps the layout, so the target shares
    the serving epoch's regions, and changes every key, so it reads none of
    their blocks. The target responds with its own weights: with `target`,
    the numerics of its checkpoint served alone. Filling the regions with
    its own blocks, the target evicts the previous epoch's unpinned blocks,
    which it learns of from the buffer pool's listing. A rollback, which
    the loss of the target's main process on trial causes, promotes the
    previous epoch again, which finds its prompt's blocks in the lower
    tiers, where its write policy stored them, and responds as before.
    """  # noqa: D205
    original = _chat(server, prompt)
    serving = _numerics(server)
    assert serving != target, "the checkpoints respond alike"
    previous = _executing(server)

    with _on_trial(server, _model_change()) as trial:
        assert trial.update["shrink"] is False, trial.update
        assert _numerics(server) == target
        _fill(server, 0)
        _fault(server, trial)

    # The leader's last sample may be the failed target's, taken before the
    # rollback promoted the previous epoch: read one taken after it.
    assert _executing(server, after=admin.now(server)) == previous
    response, found = _found(server, lambda: _chat(server, prompt))
    assert response == original
    assert found["host_hits"] > 0, (
        f"the evicted blocks were not read back: {found}"
    )


def test_a_rollback_finds_the_blocks_its_target_evicted_in_the_host_tier(
    deployments: Deployments,
):
    target = _numerics_alone(deployments, WEIGHTS_SHARE, _model_change())
    with _serve(deployments, WEIGHTS_SHARE, RECOMPUTED) as server:
        _rollback_reads_back_evicted_blocks(server, CACHED_PROMPT, target)


def test_a_rollback_finds_the_blocks_its_target_evicted_in_the_remote_store(
    deployments: Deployments, mooncake_master: str
):
    """Every block stored on the host is stored on to Mooncake, and the host
    tier holds fewer blocks than the target's fills store: the rollback's
    admission prefetches what the host tier no longer holds from the remote
    store, and loads it from the host.
    """  # noqa: D205
    target = _numerics_alone(deployments, WEIGHTS_SHARE, _model_change())
    remote = {
        "kv_cache_config": {
            "mooncake": {
                "master": mooncake_master,
                "segment_gib": MOONCAKE_SEGMENT_GIB,
            }
        }
    }
    with _serve(
        deployments,
        WEIGHTS_SHARE,
        RECOMPUTED,
        remote,
        host_gib=SMALL_HOST_GIB,
    ) as server:
        _rollback_reads_back_evicted_blocks(server, LONG_CACHED_PROMPT, target)
