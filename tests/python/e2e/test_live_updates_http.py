"""A deployment's lifecycle and live updates through the admin API.

Qwen3 serves on the GPUs each case leases, as the live-update deployment
(:data:`evoserve_testing.updates.PROFILE`), its daemon serving the
deployment's storage: a case that reads the storage names the runtime
directory it serves under (the ``runtime`` fixture).

- A deployment's storage belongs to it: once the deployment comes down
  (its daemon ends on SIGTERM), its storage is released with its daemon,
  and a deployment whose host regions the host's available storage cannot
  hold does not come up, with the sizes that decided it.
- A serving deployment responds to its admin API, on the daemon's admin socket:
  new requests wait while the package states ``paused`` and are served once
  it no longer does; a change of ``flush`` evicts the device copies of the
  cached blocks; scheduling limits change at the next step while a request
  streams, and a change of the request slots is an epoch change under the
  same stream, which commits once its trial (``update_config.trial``)
  passed; the manager applies a package to the node.
- The daemon's exec, which a change of the daemon's own options starts,
  hands the deployment and its responses in flight to the daemon's next
  image in the same process, and a storage setting the daemon takes at its
  exec keeps it serving.
- A target beside a full GPU, which takes its room from the serving
  epoch's KV cache, a lost main process and a fault on trial leave the
  requests in flight whole.

Every change is a package ``evoserve serve`` run again applies
(:mod:`evoserve_testing.admin`): the options a case changes over the
deployment's current package. What the deployment executes and owns a case
reads from its observation store (``/admin/query``): the leader's gauges of
each replica and GPU quota, and the ``log`` events of each update phase.
The options of how an update proceeds (``update_config``) are the daemon's
own, so a case states them in the package it starts with.
- A sleeping deployment gives back its KV cache, holds new requests and
  recomputes the ones it ran once it wakes, and responds as before.
- The host tier keeps a prompt's blocks across flushes, devices, cache
  pressure and weight updates.
- A kernel generation of a deployment that keeps a recurrent state is
  verified in its shadow sandbox, with and without speculation: Qwen3.6,
  serving as its model package, gains the kernel package
  ``chunked-rms-norm`` while requests run; the sandbox computes its probe
  steps with the generation within the deployment's shadow bounds, the update
  commits, and every response holds by vLLM's near-tie rule to the
  responses of its prompt served before the update.
- Speculation turns on and off in place: Qwen3.6 without drafts states
  three drafts and then none again while requests run, each a generation
  that commits, with no request failed and every response held to the
  responses of its prompt served before the first update. The case covers
  a drafter of a model that keeps a recurrent state only: no checkpoint
  the cases serve pairs a drafter with a model that keeps none, and such a
  model's generation differs only in taking no token pages: the wider slot
  table it takes is the one Qwen3.6's takes too.
"""

from __future__ import annotations

import json
import re
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import httpx
import pytest
from evoserve_testing import admin, chat, packages, updates
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.caching import cached_tokens
from evoserve_testing.deployments import (
    HOST_CACHE_GIB,
    Deployments,
    free_port,
    runtime_directory,
    storage_status,
)
from evoserve_testing.devices import Lease
from evoserve_testing.packages import Config, merged
from evoserve_testing.servers import Server
from evoserve_testing.updates import Stream, numbers

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

#: How long a trial lasts in a case that does not act in it: the update
#: commits soon after its switch, so a case that changes the deployment
#: several times spends no GPU time waiting.
TRIAL = "5s"

#: The trial of a case that changes step options under one count, one after
#: another: each change converges once its trial passed.
STEP_TRIAL = "1s"

#: A trial no case outlasts, for a case that ends it by a fault or a
#: threshold of its own and reads what the trial keeps meanwhile.
HELD_TRIAL = "10m"

#: A trial a case causes a fault in once it began, short enough that the
#: other updates of the same deployment commit soon after it.
FAULT_TRIAL = "60s"

#: The options every deployment of the module serves with.
OPTIONS = merged(updates.PROFILE, {"update_config": {"trial": TRIAL}})


#: A change of the options that only a new epoch executes: fewer request slots
#: than the default 128, which lay the epoch's device memory out anew.
CHANGE = {"max_running_requests": 64}

#: The options of a deployment whose KV cache takes the device storage its
#: share leaves, rather than a fixed token count.
SIZED_OPTIONS = {
    key: value for key, value in OPTIONS.items() if key != "kv_cache_config"
}

#: The count a case streams while it acts on the deployment: long enough to
#: be in flight across what the case does.
PROMPT = (
    "Count from 1 to 3000, separated by commas and spaces. "
    "Write only the numbers."
)

#: The completion tokens a streamed count may take, more than any count of
#: the module needs.
COUNT_TOKENS = 8192

#: A prompt whose blocks a second request finds cached.
SEA = "Describe the sea in one sentence. "

#: The count a recovery case streams across its kill, and asks for when it
#: compares responds: long enough that the kill and a switch land inside the
#: response, short enough to be compared whole.
RECOVERY_PROMPT = (
    "Count from 1 to 300, separated by commas and spaces. "
    "Write only the numbers."
)

#: The completion tokens a recovery case compares: the same prompt every
#: time, so the same numbers are the same response to the same question.
RECOVERY_TOKENS = 256

#: How long a request a case sends to an idle deployment takes to be held or
#: admitted and to appear in the deployment's gauges, in seconds: the daemon
#: takes it within a step, the leader samples its gauges every second and
#: its schedulers report once a second. No event states a single request
#: before it ends.
ADMITTED_S = 60

#: How long the daemon's next image takes to record that it serves (a
#: ``node`` log of state ``serving``) once the change that executed it
#: responded, in seconds.
TAKEOVER_S = 120

#: How long a standby takes to park, in seconds: it starts as an update's
#: target does, and the bound is the one a target's preparation has
#: (:func:`evoserve_testing.admin.wait_for_log`).
STANDBY_S = 900

#: How long the copies of a request's blocks to the host tier take to
#: complete after the request responded, in seconds. Nothing announces their
#: completion and a flush does not wait for them, so a case waits this long
#: before it flushes the device copies.
STORE_S = 2

#: The bytes of a GiB.
GIB = 1 << 30


@pytest.fixture
def runtime(evoserve: Path, tmp_path: Path) -> Iterator[Path]:
    """The runtime directory of a case that reads or restarts its Storage
    Server, whose logs the case keeps under ``storage-server``.
    """  # noqa: D205
    with runtime_directory(tmp_path / "storage-server") as directory:
        yield directory


def _serve(
    deployments: Deployments,
    name: str,
    options: Config = OPTIONS,
    runtime: Path | None = None,
    host_gib: int | None = HOST_CACHE_GIB,
    calibration: Path | None = None,
    **package: Any,
) -> AbstractContextManager[Server]:
    """The deployment `name` of Qwen3 serving `name` with `options`, its
    Storage Server copying by the transfer calibration `calibration` when
    one is given, and its package's ``dependencies`` and ``main`` as
    `package` states them (:func:`_trial_controller`).
    """  # noqa: D205
    return deployments.serve(
        merged(
            {
                "model": CHECKPOINTS["qwen3"].model,
                "served_model_name": name,
            },
            options,
        ),
        name=name,
        runtime=runtime,
        host_gib=host_gib,
        calibration=calibration,
        **package,
    )


def _trial_controller(repository: Path, deployment: str) -> dict[str, Any]:
    """The ``dependencies`` and ``main`` of a deployment whose root package
    registers the trial controller with its own thresholds, as the test
    deployment ``tests/deployments/<deployment>`` does.
    """  # noqa: D205
    main = repository / "tests" / "deployments" / deployment / "src"
    return {
        "dependencies": {
            name: {"path": str(packages.package_dir(repository, name))}
            for name in ("evoserve", "trial")
        },
        "main": (main / "main.rs").read_text(),
    }


def _request(name: str, prompt: str, tokens: int) -> dict[str, Any]:
    """A greedy request for `prompt` without a thinking section."""
    return chat.body(name, prompt, tokens, **chat.GREEDY, **chat.NO_THINKING)


def _ask(base_url: str, name: str, prompt: str, tokens: int = 16) -> str:
    """The greedy response to `prompt`."""
    return chat.content(chat.complete(base_url, _request(name, prompt, tokens)))


def _cached(base_url: str, name: str, prompt: str, tokens: int = 1) -> int:
    """The prompt tokens the admission of a request for `prompt` found
    cached, in any tier (:mod:`evoserve_testing.caching`).
    """  # noqa: D205
    return cached_tokens(
        chat.complete(base_url, _request(name, prompt, tokens))
    )


def _counting_to(last: int) -> str:
    """A prompt that asks for the numbers from 1 to `last`."""
    return (
        f"Count from 1 to {last}, separated by commas and spaces. "
        "Write only the numbers."
    )


def _count(base_url: str, name: str, prompt: str = PROMPT) -> Stream:
    """Stream the count `prompt` asks for."""
    request = _request(name, prompt, COUNT_TOKENS)
    return Stream(base_url, {**request, "stream": True})


def _streaming(server: Server, name: str) -> Stream:
    """Stream the count, once it carried its first deltas."""
    stream = _count(server.base_url, name)
    stream.wait_for(
        lambda streamed: len(streamed.deltas) >= 32, "the count did not stream"
    )
    return stream


def _start_count(server: Server, name: str) -> Stream:
    """Stream the count, once it wrote its first numbers."""
    stream = _count(server.base_url, name)
    stream.wait_for(
        lambda streamed: len(numbers(streamed.text)) >= 8,
        "the count did not stream",
    )
    return stream


def _assert_whole(stream: Stream) -> int:
    """Wait for the count's end; it lost and repeated nothing, and finished
    once, at its token limit: :data:`PROMPT` asks for more numbers than
    :data:`COUNT_TOKENS` hold, so a count that ends otherwise (``abort``,
    ``error``) lost the rest of its response, however its last number reads.
    Returns how many numbers it wrote.
    """  # noqa: D205
    stream.join()
    assert stream.error is None, f"the count failed: {stream.error!r}"
    counted = numbers(stream.text)
    wrong = next(
        (index for index, number in enumerate(counted) if number != index + 1),
        None,
    )
    if wrong is not None:
        text = stream.text
        at = text.find(f"{wrong}, ")
        pytest.fail(
            f"the response lost or repeated a count at {wrong}: "
            f"{text[max(at - 60, 0) : at + 80]!r}, deltas "
            f"{stream.deltas[max(3 * wrong - 12, 0) : 3 * wrong + 12]}"
        )
    assert stream.reasons == ["length"], f"the count ended {stream.reasons}"
    return len(counted)


def _assert_counts_from_one(stream: Stream, count: int) -> None:
    """Wait for the count's end; it failed nothing and wrote its first
    `count` numbers in order.
    """  # noqa: D205
    stream.join()
    assert stream.error is None, f"the count failed: {stream.error!r}"
    written = numbers(stream.text)
    assert written[:count] == list(range(1, count + 1)), stream.text[:400]


def _apply(server: Server, changes: Config) -> dict:
    """Apply `changes` over the deployment's package; the revision's record
    once the deployment converged to it: an update's once its trial passed
    and it committed.
    """  # noqa: D205
    return admin.revision(admin.change(server, changes))


def _change_epoch(server: Server, changes: Config) -> dict:
    """Apply `changes` as an epoch switch, which commits once its trial
    passed; the update as its last phase's ``update`` log states it then.
    """  # noqa: D205
    record = _apply(server, changes)
    assert record["effect"] == "epoch", record
    update = admin.logs(server, "update")[-1].fields
    assert update["phase"] == "committed", update
    return update


def _executed(server: Server, applied: admin.Result, after: int) -> dict:
    """The record of a change whose daemon options the daemon's exec applies,
    once the next image serves: the command follows the change across the
    exec, which keeps the daemon's process, and ends with the converged
    record; the next image records that it serves the deployment (a ``node``
    log of state ``serving``) after the moment `after`.
    """  # noqa: D205
    record = admin.revision(applied)
    assert record["effect"] == "daemon", record
    admin.wait_for_log(
        server,
        "node",
        after=after,
        timeout_s=TAKEOVER_S,
        what="the daemon's next image did not serve the deployment",
        state="serving",
    )
    assert admin.daemon_pid(server) == server.pid, (
        "another process serves the admin socket after the exec"
    )
    return record


def _exec(server: Server) -> dict:
    """Execute the daemon's image again in place: a change of one of its own
    options (``logging_config.log_requests``, turned over); the change's
    record once the next image serves (:func:`_executed`).
    """  # noqa: D205
    after = admin.now(server)
    logging = admin.current(server).config.get("logging_config", {})
    stated = logging.get("log_requests", False)
    return _executed(
        server,
        admin.change(server, {"logging_config": {"log_requests": not stated}}),
        after,
    )


def _held_requests(server: Server) -> int:
    """The new requests the daemon holds before an engine takes them."""
    return int(
        sum(
            sample.value
            for sample in admin.gauge(server, "evoserve_requests_held")
        )
    )


def _epochs(sample: admin.Sample) -> set[int]:
    """The epochs a reservation's gauge names (its ``epochs`` label, the
    epoch numbers joined by commas).
    """  # noqa: D205
    return {int(epoch) for epoch in sample.labels["epochs"].split(",") if epoch}


def _reservations(
    server: Server, after: int | None = None
) -> list[admin.Sample]:
    """Every reservation of every GPU quota of the deployment, as the leader
    last sampled them (in a second that began after the moment `after`,
    when stated).
    """  # noqa: D205
    return admin.gauge(server, "evoserve_gpu_reserved_bytes", after=after)


def _bytes_of(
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
            for sample in _reservations(server, after)
            if sample.labels["item"] == item
            and (epoch is None or epoch in _epochs(sample))
        )
    )


def _engine_pids(server: Server) -> set[int]:
    """The process ids of the deployment's main processes that run."""
    return {
        process["pid"]
        for process in admin.processes(server, group="engine")
        if process["state"] not in admin.ENDED
    }


def _failed_requests(server: Server) -> float:
    """The requests that ended in an error so far."""
    return admin.counter(
        server, "evoserve_requests_total", finish_reason="error"
    )


def _flush(server: Server) -> None:
    """Evict the device copies of every cached block."""
    admin.flush(server)


def _held_of(listing: dict[str, Any], name: str) -> dict[str, list]:
    """What a Storage Server's listing holds of the deployment `name`: its
    claim, its tensors, its quotas and its buffer pool.
    """  # noqa: D205
    return {
        "deployments": [
            entry
            for entry in listing["deployments"]
            if entry["deployment"] == name
        ],
        "tensors": [
            tensor
            for tensor in listing["tensors"]
            if any(scope["deployment"] == name for scope in tensor["scopes"])
        ],
        "quotas": [
            quota for quota in listing["quotas"] if quota["deployment"] == name
        ],
        "buffer_pools": [
            pool
            for pool in listing["buffer_pools"]
            if pool["deployment"] == name
        ],
    }


def test_a_deployment_releases_its_storage_and_one_too_large_does_not_come_up(
    deployments: Deployments, evoserve: Path, runtime: Path
):
    name = "qwen3-live-storage-owner"
    with _serve(deployments, name, runtime=runtime) as server:
        assert _ask(server.base_url, name, "Say hello.")

        # The deployment's Storage Server holds the deployment: its claim and
        # the weights its quota reserves.
        assert storage_status(evoserve, runtime, name) is not None
        held = _held_of(updates.listing(evoserve, runtime), name)
        assert held["deployments"], held
        reserved = {
            entry["item"]
            for quota in held["quotas"]
            for entry in quota["reservations"]
        }
        assert "weights" in reserved, held
        # The host's available storage, as the Storage Server reads it.
        (usage,) = admin.gauge(server, "evoserve_host_available_bytes")
        available = int(usage.value)

        # The daemon serves the deployment's storage on a thread of its own,
        # so its weights and caches are released as it comes down on SIGTERM.
        server.process.send_signal(signal.SIGTERM)
        assert server.process.wait() == 0, "the daemon ended in an error"
    assert storage_status(evoserve, runtime, name) is None, (
        "the deployment's storage outlived its daemon"
    )

    # A host tier the host's available storage cannot hold, under the same
    # runtime directory: the deployment's own Storage Server reads the
    # host's available storage, the deployment does not come up, and its
    # daemon's log states the sizes that decided it.
    too_large = "qwen3-live-too-large"
    with (
        pytest.raises(RuntimeError, match="ended before it was serving"),
        _serve(
            deployments,
            too_large,
            runtime=runtime,
            host_gib=2 * available // GIB,
        ),
    ):
        pass
    log = (deployments.directory / f"{too_large}.log").read_text()
    refusal = [
        line
        for line in log.splitlines()
        if "available" in line and "reserve" in line
    ]
    print(f"refused: {refusal}")
    assert refusal, log[-4000:]


def test_a_serving_deployment_responds_to_its_admin_api(
    deployments: Deployments,
):
    name = "qwen3-live-admin"
    # The deployment keeps no host tier: what a request finds cached is on the
    # device, so the tokens its response states as cached say what a flush
    # evicted.
    options = merged(OPTIONS, {"kv_cache_config": {"host_tier": False}})
    with _serve(deployments, name, options=options) as server:
        node = admin.wait_for_log(
            server, "node", after=0, timeout_s=ADMITTED_S, state="serving"
        )
        assert node.fields["deployment"] == name, node
        replica = admin.replica(server)
        assert replica.state == "serving", replica

        # New requests wait while the package states generation paused.
        paused = admin.revision(admin.change(server, {"paused": True}))
        assert paused["effect"] == "step", paused
        responded: list[str] = []
        waiting = threading.Thread(
            target=lambda: responded.append(
                _ask(server.base_url, name, "Say hello.")
            )
        )
        waiting.start()
        server.wait_until(
            lambda: _held_requests(server) >= 1,
            ADMITTED_S,
            "the daemon reported no held request while generation paused",
        )
        assert not responded, "a request was served while generation paused"
        admin.revision(admin.change(server, {"paused": False}))
        waiting.join()
        assert responded and responded[0], responded

        # A flush evicts the device copies of the blocks the same prompt
        # committed: asked again, it finds none of them on the device.
        prompt = SEA * 40
        _ask(server.base_url, name, prompt)
        cached = _cached(server.base_url, name, prompt)
        assert cached > 0, cached
        _flush(server)
        after_flush = _cached(server.base_url, name, prompt)
        assert after_flush == 0, after_flush

        # Scheduling limits change at the next step under a streaming
        # request, and the request slots by an epoch change under the same
        # stream.
        stream = _streaming(server, name)
        limits = _apply(server, {"scheduler_config": {"max_batch": 4}})
        assert limits["effect"] == "step", limits
        before_update = len(stream.deltas)
        report = _change_epoch(server, CHANGE)
        print(f"epoch switch: {report['switch_ms']} ms")
        _assert_counts_from_one(stream, 100)
        assert len(stream.deltas) > before_update, (
            "the stream ended before the update"
        )

        assert _ask(server.base_url, name, "Say hello.")


#: The streams the daemon's exec hands over: three counts of different lengths,
#: so their event boundaries fall at different points of the response, and
#: the number each stream must carry with no gap and no repetition.
ADOPTED_STREAMS = (200, 500, 900)

#: The count an exec hands over with a stop string, and the number whose
#: text stops it: the engine holds a request with stop strings for the
#: daemon's acknowledgements, so the next image must go on acknowledging its
#: tokens for the count to reach the stop string well after the exec.
STOPPED_STREAM = 900
STOP_AT = 800

#: The prompt of the one-body request an exec hands over: long enough that
#: its generation is certainly in flight when the restart pauses it.
JSON_PROMPT = _counting_to(1500)


def test_the_daemons_exec_hands_the_deployment_to_its_next_image(
    deployments: Deployments,
):
    name = "qwen3-live-restart"
    with _serve(deployments, name) as server:
        _exec_while_streaming(server, name)


def test_a_switch_after_the_daemons_exec_finds_the_storage_of_the_epoch_before(
    deployments: Deployments,
):
    """The daemon's next image learns what a target maps from the process that serves.

    The epoch that serves took its storage from the one before it, under that
    epoch's name. The image that switched it is gone, and the next target still
    maps that storage.
    """  # noqa: E501
    name = "qwen3-live-restart-switch"
    with _serve(deployments, name) as server:
        revisions = [updates.epoch_change(index + 1) for index in range(2)]
        response = _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32)
        _change_epoch(server, revisions[0])
        _exec(server)
        _ask(server.base_url, name, RECOVERY_PROMPT, tokens=8)
        _change_epoch(server, revisions[1])
        assert _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32) == (
            response
        )


def _exec_while_streaming(server: Server, name: str) -> None:
    engines_before = _engine_pids(server)
    replica = admin.replica(server)
    assert replica.state == "serving", replica
    first = admin.now(server)

    # Three streams in flight at the exec, of different lengths so their
    # boundaries fall at different events of different requests.
    streams = [
        _count(server.base_url, name, _counting_to(last))
        for last in ADOPTED_STREAMS
    ]
    # One more, which a stop string ends after the exec.
    stopped = Stream(
        server.base_url,
        {
            **_request(name, _counting_to(STOPPED_STREAM), COUNT_TOKENS),
            "stream": True,
            "stop": [f"{STOP_AT},"],
        },
    )
    for stream in [*streams, stopped]:
        stream.wait_for(
            lambda streamed: len(streamed.deltas) >= 32,
            "the counts did not stream",
        )
    # What each stream carried when the exec began: the next image carries
    # the rest.
    before_restart = [len(stream.deltas) for stream in streams]
    stopped_before = numbers("".join(stopped.deltas))
    _exec(server)

    # The next image serves the package the previous one served rather than
    # a command line of its own.
    assert (
        admin.current(server).config["model"] == CHECKPOINTS["qwen3"].model
    ), "the next image serves another package"

    # New requests are served beside the streams the next image took over.
    for _ in range(3):
        assert _ask(server.base_url, name, "Say hello."), (
            "a new request after the exec responded to an empty completion"
        )
    for index, (stream, last) in enumerate(
        zip(streams, ADOPTED_STREAMS, strict=True)
    ):
        stream.join()
        assert stream.error is None, f"stream {index} failed: {stream.error!r}"
        assert len(stream.deltas) > before_restart[index], (
            f"stream {index} ended at the exec ({len(stream.deltas)} "
            f"deltas, {before_restart[index]} before it, last={last})"
        )
        # Every stream carries its count whole: a frame lost, repeated or
        # reordered at the boundary — the one thing the handoff must not do —
        # breaks the sequence, and the boundary lies inside it, not after the
        # first two hundred numbers.
        counted = numbers(stream.text)
        assert counted == list(range(1, len(counted) + 1)), (
            f"stream {index} broke: {stream.text[:400]}"
        )
        # `before_restart` counts deltas, and a delta need not hold a number.
        before = numbers("".join(stream.deltas[: before_restart[index]]))
        assert len(counted) > len(before), (
            f"stream {index} carried no number after the exec"
        )
        assert counted and counted[-1] >= last // 2, (
            f"stream {index} stopped at {counted[-1] if counted else 0}"
        )
        # It finished rather than being closed: the next image's last chunk
        # names why it stopped.
        assert stream.reasons, f"stream {index} ended without a finish reason"
        assert stream.reasons[-1] in ("stop", "length"), stream.reasons

    # The count with a stop string ends at it, under the next image: every
    # number before it, whole, and a finish by the stop string.
    stopped.join()
    assert stopped.error is None, f"the stopped count failed: {stopped.error!r}"
    assert len(stopped_before) < STOP_AT - 1, stopped_before[-1:]
    counted = numbers(stopped.text)
    assert counted == list(range(1, STOP_AT)), (
        f"the stopped count broke: {stopped.text[-400:]}"
    )
    assert stopped.reasons == ["stop"], stopped.reasons

    # A one-body chat response in flight at a further exec is written by the
    # next image too, whole (design 7.5.1: every response in flight moves).
    restarted = _exec_with_a_json_body(server, name)

    # The daemon the case started is the process that serves throughout, on
    # the same address, and the engine and its workers are the same processes.
    assert server.process.poll() is None, "the daemon's process ended"
    assert admin.daemon_pid(server) == server.pid
    assert _ask(server.base_url, name, "Say hello.")
    replica = admin.replica(server)
    assert replica.state == "serving", replica
    assert _engine_pids(server) == engines_before
    # Each next image records the deployment it serves and how the change
    # that executed it ended: the revision converged.
    serving = admin.logs(server, "node", after=first)
    assert any(event.fields.get("state") == "serving" for event in serving), (
        serving
    )
    admin.wait_for(
        server,
        "revision",
        lambda event: (
            event.fields.get("revision") == restarted["revision"]
            and event.fields.get("result") == "converged"
        ),
        after=first,
        timeout_s=TAKEOVER_S,
        what="the next image did not record the exec's revision converged",
    )

    # The next image executes in turn, and takes a change at the next step.
    _exec(server)
    assert _ask(server.base_url, name, "Say hello.")
    # A scheduling limit takes effect at a scheduler's next step;
    # `max_running_requests` sizes what the engine is started for and would
    # switch the epoch.
    limits = _apply(server, {"scheduler_config": {"max_batch": 4}})
    assert limits["effect"] == "step", limits

    # A change of the listening address executes the daemon on it: the new
    # address serves, and the old one is closed.
    after = admin.now(server)
    port = free_port()
    moved = _executed(
        server,
        admin.change(
            server, {"admin_config": {"host": "localhost", "port": port}}
        ),
        after,
    )
    # The next image binds the new address once it holds the deployment, and
    # records the revision converged.
    moved_url = f"http://localhost:{port}"
    assert _ask(moved_url, name, "Say hello.")
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"{server.base_url}/health", timeout=5)
    served = admin.current(server).config["admin_config"]
    assert served["host"] == "localhost", served
    server.wait_until(
        lambda: admin.current(server).revision == moved["revision"],
        TAKEOVER_S,
        "the next image did not record the address's revision converged",
    )

    # A change of both the daemon's options and what an epoch executes
    # executes the daemon on its new options first, and its next image then
    # changes the epoch in an update of its own, which commits once its
    # trial passed.
    before = admin.now(server)
    port = free_port()
    both = _executed(
        server,
        admin.change(
            server,
            merged(
                {"admin_config": {"host": "127.0.0.1", "port": port}}, CHANGE
            ),
        ),
        before,
    )
    both_url = f"http://127.0.0.1:{port}"
    ended = admin.wait_for_log(
        server,
        "update",
        after=before,
        phase=("committed", "abandoned", "rolled_back"),
    )
    update = ended.fields
    assert update["phase"] == "committed", update
    assert update["change"] == "epoch", update
    # The revision becomes current once the deployment converged to it, and
    # the update the next image started is numbered by it.
    server.wait_until(
        lambda: admin.current(server).revision == both["revision"],
        TAKEOVER_S,
        "the next image did not record the change's revision converged",
    )
    admin.wait_for(
        server,
        "revision",
        lambda event: (
            event.fields.get("revision") == both["revision"]
            and event.fields.get("result") == "converged"
        ),
        after=before,
        timeout_s=TAKEOVER_S,
        what="the next image recorded no converged revision of the change",
    )
    assert ended.labels["update"] == str(both["revision"]), (ended, both)
    # The configuration is the target's from then on: its request slots and
    # its address, the port it named on the default host (`127.0.0.1`),
    # which the policy read back leaves out.
    served = admin.current(server).config
    assert served["max_running_requests"] == 64, served
    address = served["admin_config"]
    assert address.get("host", "127.0.0.1") == "127.0.0.1", served
    assert address["port"] == port, served
    assert _ask(both_url, name, "Say hello.")


def _exec_with_a_json_body(server: Server, name: str) -> dict:
    """A non-streaming chat body in flight across the daemon's exec is written
    whole; the record of the change that executed the daemon.

    The body is one response built from a collector's state, so a field lost in
    the crossing is silent: the request still responds 200 with a response that
    parses. What catches it is a body that finished, whose text is a contiguous
    count and whose usage adds up.
    """  # noqa: D205
    bodies: list[dict] = []
    failures: list[BaseException] = []

    def collect() -> None:
        try:
            bodies.append(
                chat.complete(
                    server.base_url, _request(name, JSON_PROMPT, COUNT_TOKENS)
                )
            )
        except BaseException as error:  # noqa: BLE001 - a failure is the case's
            failures.append(error)

    request = threading.Thread(target=collect)
    request.start()
    # The exec pauses what the engine serves, so it is issued only once the
    # one-body request is being served: the schedulers' gauge says so, and no
    # event states a single request before it ends.
    server.wait_until(
        lambda: (
            sum(
                sample.value
                for sample in admin.gauge(
                    server, "evoserve_scheduler_running_requests"
                )
            )
            >= 1
        ),
        ADMITTED_S,
        "the one-body request was never served",
    )
    restarted = _exec(server)
    request.join()
    assert not failures, failures
    assert bodies, "the one-body request responded nothing"
    body = bodies[0]
    assert body["choices"][0]["finish_reason"] not in (None, "migratable"), body
    text = chat.content(body)
    counted = numbers(text)
    assert counted == list(range(1, len(counted) + 1)), text[:400]
    assert len(counted) > 100, text[:400]
    usage = body["usage"]
    assert usage["prompt_tokens"] > 0, usage
    assert usage["completion_tokens"] >= len(counted), usage
    assert (
        usage["total_tokens"]
        == usage["prompt_tokens"] + usage["completion_tokens"]
    ), usage
    return restarted


def _storage_pid(evoserve: Path, runtime: Path) -> int | None:
    """The process that serves the Storage Server's socket under `runtime`,
    as its readiness record states it; ``None`` while none responds.
    """  # noqa: D205
    record = storage_status(evoserve, runtime)
    return None if record is None else record["pid"]


def _held(listing: dict[str, Any]) -> dict[str, Any]:
    """What a Storage Server holds: its tensors, deployments and the quotas
    of its deployments.

    Its Transfer Server's process, contexts, link measurements and tasks are
    no storage it holds: a restarted server's Transfer Server measures anew
    and reserves its context only while it has work on a GPU. Its buffer
    pools' blocks, groups and copies change with every step of the requests
    the deployment serves.
    """  # noqa: D205
    return {
        "tensors": listing["tensors"],
        "deployments": listing["deployments"],
        "quotas": [
            {
                "gpu": quota["gpu"],
                "deployment": quota["deployment"],
                "limit": quota["limit"],
                "reservations": [
                    entry
                    for entry in quota["reservations"]
                    if entry["item"] != "transfer_context"
                ],
            }
            for quota in listing["quotas"]
            if quota["deployment"] is not None
        ],
    }


def test_a_storage_setting_of_the_daemons_exec_keeps_the_deployment_serving(
    deployments: Deployments, evoserve: Path, runtime: Path, tmp_path: Path
):
    """A storage setting the storage server takes only at its start (its
    trace's directory) is the daemon's exec: the daemon, which serves the
    deployment's storage on a thread of its own, executes its image again in
    place, keeping its process, every block and the streams in flight.
    """  # noqa: D205
    name = "qwen3-live-storage"
    with _serve(deployments, name, runtime=runtime) as server:
        prompt = SEA * 40
        _ask(server.base_url, name, prompt)
        before = _held(updates.listing(evoserve, runtime))
        storage_pid = _storage_pid(evoserve, runtime)

        stream = _streaming(server, name)
        trace = tmp_path / "storage-trace"
        trace.mkdir()
        changed = admin.revision(
            admin.change(
                server, {"storage_config": {"server_trace": str(trace)}}
            )
        )
        assert changed["effect"] == "daemon", changed
        assert _storage_pid(evoserve, runtime) == storage_pid, (
            "the storage is served by another process after the exec"
        )
        assert _held(updates.listing(evoserve, runtime)) == before

        # The deployment serves throughout: the count goes on, a new
        # request is responded to, and an epoch change maps the weights the
        # storage kept across the exec.
        assert _ask(server.base_url, name, prompt)
        _assert_counts_from_one(stream, 200)
        weights = _bytes_of(server, "weights")
        _change_epoch(server, CHANGE)
        committed = admin.now(server)
        assert _ask(server.base_url, name, "Say hello.")
        # The quota reserves a storage once however many epochs map it, so a
        # target that read the checkpoint again would reserve its weights
        # beside these.
        assert _bytes_of(server, "weights", after=committed) == weights


#: The bytes the ballast of a full GPU leaves free: room for a target's CUDA
#: context, so its start reaches its storage, and not for its division of its
#: share of the GPU (its pools, request slots and first cache segment).
TARGET_ROOM = 2 * GIB


def test_a_target_beside_a_full_gpu_takes_its_room_from_the_serving_cache(
    deployments: Deployments, lease: Lease
):
    """A target beside a full GPU starts in room the serving epoch gives it.

    The serving epoch's KV cache takes what its share of the GPU leaves, and
    another process holds all of the GPU's free storage but ``TARGET_ROOM``,
    room for the target's CUDA context and no more. Where the target's start
    lacks quota, its division and its warm process, it asks the daemon for
    room, and the serving engine gives back the tail of its KV cache until
    the GPU's quota holds what was asked (``docs/admin.md``, the epoch
    update's room): the target starts, the stream migrates to it, the update
    commits, and the count is whole.

    A serving epoch that cannot give the room back abandons the update with
    the reason, changing nothing of its cache. The daemon's unit tests of the
    update cover that refusal (``backends/daemon/src/updates/tests``): on a
    GPU it needs a quota sized to the model's weights, since a serving cache
    that takes the share's rest gives any target's room.
    """
    name = "qwen3-live-pressure"
    prompt = "Describe the sea in one sentence."
    with _serve(deployments, name, options=SIZED_OPTIONS) as server:
        before = _ask(server.base_url, name, prompt, 32)
        serving = admin.replica(server).epoch
        stream = _start_count(server, name)
        with updates.ballast(lease, leave=TARGET_ROOM) as held:
            print(f"ballast holds {held / GIB:.1f} GiB")
            update = _change_epoch(server, CHANGE)
            print("epoch switch beside a full GPU:", json.dumps(update))
        assert admin.replica(server).epoch == update["epoch"] != serving
        _assert_whole(stream)
        assert _ask(server.base_url, name, prompt, 32) == before


def test_a_sleeping_deployment_gives_back_its_cache_and_graph_storage(
    deployments: Deployments,
):
    name = "qwen3-live-sleep"
    prompt = "Describe the sea in one sentence."
    with _serve(deployments, name, options=SIZED_OPTIONS) as server:
        before = _ask(server.base_url, name, prompt, 32)
        epoch = admin.replica(server).epoch
        awake = _bytes_of(server, "cache_segment", epoch)
        assert awake > 0, _reservations(server)
        stream = _streaming(server, name)

        slept = admin.revision(admin.change(server, {"asleep": True}))
        assert slept["effect"] == "step", slept
        assert admin.current(server).config["asleep"] is True
        # The workers give back every segment of the KV cache, which the
        # GPU's quota reserves no more.
        asleep_at = admin.now(server)
        asleep = _bytes_of(server, "cache_segment", epoch, asleep_at)
        assert asleep == 0, _reservations(server)
        responded: list[str] = []
        waiting = threading.Thread(
            target=lambda: responded.append(
                _ask(server.base_url, name, prompt, 32)
            )
        )
        waiting.start()
        server.wait_until(
            lambda: _held_requests(server) >= 1,
            ADMITTED_S,
            "the daemon reported no held request while the engine slept",
        )
        assert not responded, "a sleeping deployment served a request"

        admin.revision(admin.change(server, {"asleep": False}))
        woke_at = admin.now(server)
        waiting.join()
        assert responded and responded[0], responded
        _assert_counts_from_one(stream, 200)
        # The wake creates the KV cache again, as large as it was.
        woken = _bytes_of(server, "cache_segment", epoch, woke_at)
        print(f"KV cache: awake {awake} B, asleep {asleep} B, woken {woken} B")
        assert woken == awake, (awake, woken)
        # Alone, as before the sleep, the deployment responds as it did: the
        # request that waited ran beside the recomputed count, whose batch
        # changes the numerics.
        assert _ask(server.base_url, name, prompt, 32) == before
        # The policy read back leaves an option at its default out, so the
        # woken deployment's states neither.
        config = admin.current(server).config
        assert config.get("asleep", False) is False, config
        assert config.get("paused", False) is False, config


def _prepared_standby(server: Server) -> list[int]:
    """The launch generations of the parked standby, which parks once it
    captured its graphs; empty while there is none.
    """  # noqa: D205
    return admin.replica(server).standby


def _wait_for_standby(
    server: Server, replaced: list[int] | None = None
) -> list[int]:
    """Wait until a standby parked, other than `replaced`; its launch
    generations.

    The leader's gauges state the standby's launch generations once it
    parked (``evoserve_replica_standby_generation``), which are read every
    second.
    """  # noqa: D205
    server.wait_until(
        lambda: _prepared_standby(server) not in ([], replaced),
        STANDBY_S,
        "the deployment reported no prepared standby",
    )
    return _prepared_standby(server)


def _lose_the_serving_engine(
    server: Server, name: str, case: str, standby: bool
) -> dict:
    """Kills the engine that serves under a request in flight.

    The request in flight is a count: it must carry every number it wrote
    before the loss and every number after it, with no gap and no repetition,
    because the response migrates to the engine that takes over. The response to
    the same question after the recovery must be the response the deployment
    gave before it — that is what says the surviving engine serves the same
    model and not merely a live one.
    """
    if standby:
        # The standby is what takes over, so the loss waits for it to stand
        # by with its graphs.
        _wait_for_standby(server)
    response = chat.complete(
        server.base_url, _request(name, RECOVERY_PROMPT, RECOVERY_TOKENS)
    )
    baseline = chat.content(response)
    baseline_numbers = numbers(baseline)
    # The prompt's own token count is in the response, and it is what separates
    # a deployment that reads the question wrongly from one that responds
    # wrongly: this sentence is about twenty tokens long, so a `prompt_tokens`
    # of a handful says the request never reached the model as text it could
    # read.
    assert baseline_numbers[:10] == list(range(1, 11)), (
        f"{baseline[:200]!r} usage={response.get('usage')}"
    )

    stream = _count(server.base_url, name, RECOVERY_PROMPT)
    stream.wait_for(
        lambda streamed: len(numbers(streamed.text)) >= 8,
        "the count did not stream",
    )
    serving = admin.replica(server)
    standby_generations = serving.standby
    killed = admin.serving_engine(server)["pid"]
    started = time.monotonic()
    updates.terminate(killed)
    # The response goes on past the kill; the silence it lived through is
    # measured from the tokens that arrived from then on, so at least one
    # must have.
    stream.wait_for(
        lambda streamed: (
            bool(streamed.arrivals) and streamed.arrivals[-1] >= started
        ),
        f"the response in flight did not continue after the engine {killed} "
        "ended",
    )
    stream.join()

    # What the client lived through: the longest silence of the stream from the
    # last token before the loss on. The arrival of each token is its own
    # reading, so this is exact to the token.
    last_before = [moment for moment in stream.arrivals if moment < started]
    after = [moment for moment in stream.arrivals if moment >= started]
    spans = (last_before[-1:] or [started]) + after
    recovery_s = max(
        later - earlier for earlier, later in zip(spans, spans[1:])
    )
    # The measurement is taken before the tokens are judged: a run whose served
    # path is broken still states how long the recovery took, which is the one
    # number this case exists to record.
    evidence_time = round(recovery_s, 3)
    assert stream.error is None, f"the count failed: {stream.error!r}"
    counted = numbers(stream.text)
    assert counted == list(range(1, len(counted) + 1)), (
        f"the response lost or repeated a count across the loss: {counted[:40]}"
    )
    assert len(counted) >= 300, f"the count stopped at {len(counted)} numbers"
    assert stream.reasons == ["stop"], f"the count ended {stream.reasons}"

    again = _ask(server.base_url, name, RECOVERY_PROMPT, RECOVERY_TOKENS)
    assert numbers(again) == baseline_numbers, (
        f"the engine that serves after the loss responds differently: "
        f"{again[:200]}"
    )

    # The main process that serves now: the standby's, promoted, or one
    # launched anew.
    generation = admin.replica(server).generation
    promoted = bool(standby_generations) and (
        generation == standby_generations[0]
    )
    relaunched = generation not in (
        None,
        serving.generation,
        *standby_generations,
    )
    assert promoted or relaunched, "no engine took the lost one's place"
    expected = promoted if standby else relaunched
    assert expected, (
        f"a deployment with standby={standby} recovered by "
        f"promoted={promoted} relaunched={relaunched}"
    )

    evidence = {
        "case": case,
        "standby": standby,
        "engine_lost": killed,
        "recovery_s": evidence_time,
        "promoted": promoted,
        "relaunched": relaunched,
        "numbers_across_the_loss": len(counted),
        "response_matches_the_response_before": True,
    }
    print(f"{case}: {json.dumps(evidence, sort_keys=True)}")
    return evidence


def test_a_lost_main_process_is_promoted_from_its_standby(
    deployments: Deployments,
):
    """A deployment with a standby loses its serving process and serves on.

    The standby stands beside it for exactly this: it is promoted in place,
    with the graphs it captured at their addresses, so the requests in flight
    and the ones after them are responded to by the process that was already
    parked rather than by one that starts now.
    """
    name = "qwen3-live-standby"
    options = merged(OPTIONS, {"worker_config": {"standby": True}})
    with _serve(deployments, name, options=options) as server:
        evidence = _lose_the_serving_engine(
            server, name, "standby-promoted", standby=True
        )
        assert evidence["promoted"]


def test_a_lost_main_process_is_relaunched_without_a_standby(
    deployments: Deployments,
):
    """The same loss with no standby beside the serving process.

    The daemon launches a replacement and hands it the epoch's own modules and
    the requests in flight: the count migrates to the new process, which
    responds to the next request as the lost one did.
    """
    name = "qwen3-live-relaunched"
    with _serve(deployments, name) as server:
        evidence = _lose_the_serving_engine(
            server, name, "relaunched", standby=False
        )
        assert evidence["relaunched"]


def test_a_standby_started_after_a_switch_maps_what_its_epoch_serves_from(
    deployments: Deployments,
):
    """A standby of a target maps storage another epoch created.

    A target serves from the storage of the epoch before it, under that epoch's
    name. The standby started beside the target finds it under the same name,
    and takes over when the target's process is lost.
    """
    name = "qwen3-live-standby-switch"
    options = merged(OPTIONS, {"worker_config": {"standby": True}})
    with _serve(deployments, name, options=options) as server:
        revision = updates.epoch_change(1)
        first = _wait_for_standby(server)
        _change_epoch(server, revision)
        _wait_for_standby(server, replaced=first)
        evidence = _lose_the_serving_engine(
            server, name, "standby-after-a-switch", standby=True
        )
        assert evidence["promoted"]


def _fail_the_target(server: Server, after: int) -> dict:
    """End the update on trial by a fault: the target's serving main process
    ends, which rolls a trial back whatever its thresholds; the update once
    it entered ``rolled_back``, which serves its kept side again. `after` is
    the daemon's clock the case read before it applied the change.
    """  # noqa: D205
    trial = admin.wait_for_log(server, "update", after=after, phase="trial")
    # The target serves from its switch on, which the trial follows.
    updates.terminate(admin.serving_engine(server, after=trial.time)["pid"])
    return admin.wait_for_log(
        server, "update", after=after, phase="rolled_back"
    ).fields


def _rolled_back(applied: admin.Result) -> None:
    """The end of a change its trial rolled back: the command failed, with
    the reason, and no revision converged.
    """  # noqa: D205
    assert applied.code != 0, applied.output
    print("rolled back:", applied.output)


def test_a_relaunched_epoch_hands_its_own_storage_to_the_next_target(
    deployments: Deployments,
):
    """A process started again keys the storage it creates by its own epoch.

    The epoch that replaces it maps that storage. So it does after a target's
    process is lost, when the first epoch's storage is gone with it, and after a
    rollback that started the epoch again on the weights it kept: the target
    of the second update is lost on trial, which rolls it back.
    """
    name = "qwen3-live-relaunched-storage"
    options = merged(
        OPTIONS,
        {"update_config": {"previous_epoch": "weights", "trial": FAULT_TRIAL}},
    )
    with _serve(deployments, name, options=options) as server:
        revisions = [updates.epoch_change(index + 1) for index in range(3)]
        response = _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32)
        _change_epoch(server, revisions[0])
        _lose_the_serving_engine(
            server, name, "relaunched-after-a-switch", standby=False
        )
        before = admin.now(server)
        with admin.changing(server, revisions[1]) as applied:
            _fail_the_target(server, before)
        _rolled_back(applied.result())
        # The rollback released the target, so the next update starts.
        _change_epoch(server, revisions[2])
        assert _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32) == (
            response
        )


@pytest.mark.parametrize("previous_epoch", ["parked", "weights", "host"])
def test_a_fault_on_trial_returns_to_the_previous_epoch_under_a_request(
    deployments: Deployments, previous_epoch: str
):
    """A target lost on trial rolls back with no request lost.

    The previous epoch is kept as ``update_config.previous_epoch`` states: its
    drained processes stay alive through the trial, or they exit with its
    weights kept, and the rollback starts them again on those. The trial
    outlasts the case, which ends it by ending the target's main process.
    """
    name = "qwen3-live-rollback"
    options = merged(
        OPTIONS,
        {
            "update_config": {
                "previous_epoch": previous_epoch,
                "trial": HELD_TRIAL,
            }
        },
    )
    with _serve(deployments, name, options=options) as server:
        revision = updates.epoch_change(1)
        before = _engine_pids(server)
        previous = admin.replica(server).epoch
        response = _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32)
        stream = _start_count(server, name)
        applying = admin.now(server)
        with admin.changing(server, revision) as applied:
            trial = admin.wait_for_log(
                server, "update", after=applying, phase="trial"
            ).fields
            assert trial["change"] == "epoch", trial
            if previous_epoch != "parked":
                # The previous epoch's processes end.
                for pid in before:
                    updates.wait_for_end(pid)
            else:
                assert all(updates.running(pid) for pid in before)

            if previous_epoch == "weights":
                # The previous epoch keeps its weights alone: each GPU's
                # quota reserves nothing else of it once its processes
                # exited, the segments the target maps being the target's.
                # The Storage Server releases a process's reservations once
                # it saw the process end, and the leader's gauges state the
                # quotas every second.
                def kept() -> set[str]:
                    return {
                        sample.labels["item"]
                        for sample in _reservations(server)
                        if previous in _epochs(sample)
                    }

                try:
                    server.wait_until(
                        lambda: kept() == {"weights"},
                        ADMITTED_S,
                        "the previous epoch kept more than its weights",
                    )
                except TimeoutError as timeout:
                    held = [
                        sample
                        for sample in _reservations(server)
                        if previous in _epochs(sample)
                    ]
                    raise AssertionError(
                        f"the previous epoch keeps {held}"
                    ) from timeout
            # The previous epoch serves again once its processes stopped for
            # the trial started again; the target serves until it is lost.
            update = _fail_the_target(server, applying)
            print("rolled back:", json.dumps(update))
        _rolled_back(applied.result())
        # A node that cannot move the weights keeps them on its GPUs, and
        # says why: the update states what the previous epoch kept.
        if not update["host_refused"]:
            assert update["previous_epoch_kept"] == previous_epoch, update
        _assert_whole(stream)
        assert _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32) == (
            response
        )


#: The requests the threshold case sends beside the count it streams on trial:
#: each is shed with ``503`` while the count holds the deployment's one
#: request, so that every request that ends on trial failed.
SHED_REQUESTS = 4


def test_a_trial_rolls_back_once_its_failed_requests_pass_the_registered_rate(
    deployments: Deployments, repository: Path
):
    """An update rolls back on a threshold the deployment's root package
    registers the trial controller with, the decision the controller's.

    The root package (``tests/deployments/trial-failures``) registers
    ``trial`` with a failure rate of a quarter, and the deployment admits one
    request at a time (``server_config.max_concurrent_requests``). While an
    epoch update is on trial, a count holds that request and the requests
    sent beside it are shed with ``503``: every request that ended on trial
    failed. The trial controller reads the trial's requests, which the base
    publishes as the deployment's series, and rolls the update back: the
    update fails with the kind ``decision``, naming the controller, the
    count goes on whole on the previous epoch, and the previous epoch
    answers as it did before the update.
    """  # noqa: D205
    name = "qwen3-live-threshold"
    options = merged(
        OPTIONS,
        {
            "server_config": {"max_concurrent_requests": 1},
            "update_config": {"trial": HELD_TRIAL},
        },
    )
    thresholds = _trial_controller(repository, "trial-failures")
    with _serve(deployments, name, options=options, **thresholds) as server:
        revision = updates.epoch_change(1)
        response = _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32)
        applying = admin.now(server)
        with admin.changing(server, revision) as applied:
            trial = admin.wait_for_log(
                server, "update", after=applying, phase="trial"
            ).fields
            assert trial["change"] == "epoch", trial

            # The count holds the one request the deployment admits; the
            # requests beside it are shed.
            stream = _start_count(server, name)
            shed = [
                httpx.post(
                    f"{server.base_url}/v1/chat/completions",
                    json=_request(name, RECOVERY_PROMPT, 8),
                    timeout=chat.COMPLETION_S,
                )
                for _ in range(SHED_REQUESTS)
            ]
            assert [answer.status_code for answer in shed] == [503] * len(
                shed
            ), [answer.text for answer in shed]

            update = admin.wait_for_log(
                server,
                "update",
                after=applying,
                phase=("rolled_back", "committed"),
            ).fields
            print("rolled back:", json.dumps(update))
            assert update["phase"] == "rolled_back", update
            assert update["failure"]["kind"] == "decision", update
            assert "`trial`" in update["failure"]["reason"], update
        _rolled_back(applied.result())
        _assert_whole(stream)
        assert _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32) == (
            response
        )


#: The trial of the part-share case: long enough for the case to split new
#: requests, lose the target and see it serve again, and steer the share whole
#: before the trial ends and commits.
SHARE_TRIAL = "240s"

#: The requests the part-share case counts on each side of the split.
SPLIT_REQUESTS = 8


def _replica_engine(server: Server, ordinal: int) -> dict[str, Any] | None:
    """The main process replica `ordinal` serves with, if one serves."""
    generation = admin.replica(server, ordinal).generation
    if generation is None:
        return None
    serving = [
        process
        for process in admin.processes(server, group="engine")
        if process["generation"] == generation
    ]
    return serving[0] if serving else None


def test_a_part_share_splits_new_requests_and_its_lost_target_serves_again(
    deployments: Deployments, repository: Path
):
    """An epoch update whose target takes half of the new requests at first.

    The target serves as a replica of its own beside the replica it
    replaces, and the new requests alternate between the two. The serving
    trial controller, registered by the deployment's root package with
    ``target_lost: Relaunch`` (``tests/deployments/trial-relaunch``), states
    that a lost target goes on: the loss of the target's main process starts
    it again in its place while the trial goes on, and it serves its share
    again. A
    command that changes the share alone steers the update in flight rather
    than starting another: every new request then goes to the target, the
    previous epoch drains, and both commands end with the update's revision
    once the trial commits.
    """
    name = "qwen3-live-share"
    options = merged(
        OPTIONS,
        {
            "update_config": {
                "previous_epoch": "parked",
                "trial": SHARE_TRIAL,
                "share": 0.5,
            }
        },
    )
    relaunching = _trial_controller(repository, "trial-relaunch")
    with _serve(deployments, name, options=options, **relaunching) as server:
        revision = updates.epoch_change(1)
        response = _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32)

        def sides(after: int) -> dict[str, int]:
            """The requests that ended after `after`, by the replica that
            served them (each replica of one scheduler).
            """  # noqa: D205
            served: dict[str, int] = {}
            for event in admin.events(server, "request", after=after):
                replica = event.labels["replica"]
                served[replica] = served.get(replica, 0) + 1
            return served

        applying = admin.now(server)
        with admin.changing(server, revision) as applied:
            trial = admin.wait_for_log(
                server, "update", after=applying, phase="trial"
            )
            assert trial.fields["change"] == "epoch", trial.fields
            # The target serves as a replica of its own, beside the one it
            # replaces.
            target_epoch = admin.replica(server, 1, after=trial.time).epoch
            assert target_epoch != admin.replica(server, 0).epoch, target_epoch

            # Half of the new requests go to the target replica, beside the
            # one it replaces, which serves the rest in the previous epoch.
            asked = admin.now(server)
            for _ in range(SPLIT_REQUESTS):
                answer = _ask(server.base_url, name, RECOVERY_PROMPT, 32)
                assert answer == response
            split = sides(asked)
            print("split:", split)
            assert sorted(split.values()) == [
                SPLIT_REQUESTS // 2,
                SPLIT_REQUESTS // 2,
            ], split

            # The target is lost on trial: the trial goes on, the target
            # started again in its place, and it takes its share again.
            lost_at = admin.now(server)
            # The target serves as replica 1, beside replica 0, which it
            # replaces.
            target = _replica_engine(server, 1)
            assert target is not None, "no main process serves the target"
            updates.terminate(target["pid"])
            lost = admin.wait_for_log(
                server, "update", after=lost_at, event="lost"
            )
            print("lost:", lost.fields)

            def relaunched() -> bool:
                serving = _replica_engine(server, 1)
                return (
                    serving is not None
                    and serving["pid"] != target["pid"]
                    and admin.replica(server, 1).state == "serving"
                )

            server.wait_until(
                relaunched, ADMITTED_S, "the lost target did not serve again"
            )
            asked = admin.now(server)
            for _ in range(SPLIT_REQUESTS):
                answer = _ask(server.base_url, name, RECOVERY_PROMPT, 32)
                assert answer == response
            again = sides(asked)
            print("split after the relaunch:", again)
            assert sorted(again.values()) == [
                SPLIT_REQUESTS // 2,
                SPLIT_REQUESTS // 2,
            ], again
            phase = admin.wait_for_log(
                server, "update", after=applying, phase=("trial", "rolled_back")
            )
            assert phase.fields["phase"] == "trial", phase.fields

            # A command that changes the share alone steers the update: every
            # new request goes to the target from then on.
            steered = admin.change(
                server, merged(revision, {"update_config": {"share": 1.0}})
            )
        started = admin.revision(applied.result())
        assert admin.revision(steered)["revision"] == started["revision"], (
            steered.output
        )
        asked = admin.now(server)
        for _ in range(SPLIT_REQUESTS // 2):
            assert _ask(server.base_url, name, RECOVERY_PROMPT, 32) == response
        whole = sides(asked)
        print("after the commit:", whole)
        assert list(whole.values()) == [SPLIT_REQUESTS // 2], whole
        assert admin.replica(server).epoch == target_epoch


def test_a_request_that_ends_at_once_leaves_its_blocks_in_the_host_tier(
    deployments: Deployments,
):
    """A prompt's blocks reach the host tier though no batch follows them.

    A request of one output token ends with the step that fills its blocks,
    and nothing else runs, so the copies its stores need have no later batch
    to go with: the scheduler sends its executor an empty batch, which runs
    them on the device's copy stream.
    """
    name = "qwen3-live-copies-alone"
    prompt = " ".join(f"entry {index} of the table" for index in range(800))
    with _serve(deployments, name) as server:
        _ask(server.base_url, name, prompt, tokens=1)
        time.sleep(server.scaled(STORE_S))
        _flush(server)
        # The device holds none of the prompt's blocks after the flush, so
        # what the admission finds cached it loads from the host tier.
        found = _cached(server.base_url, name, prompt)
        print("host tokens of a request of one token:", found)
        assert found > 0, found
        # What moved the blocks is on the report beside what computed them.
        copied = admin.counter(
            server, "evoserve_stream_seconds_total", stream="copy"
        )
        print("copy stream:", copied)
        assert copied > 0, copied


def test_host_hits_beyond_the_device_cache_all_finish(
    deployments: Deployments,
):
    """Requests that find more blocks in the host tier than the device holds
    all end.

    A host hit takes the units of its blocks at admission, and a running
    request keeps its units until it ends. Admitted together, requests whose
    tails run past their first chunk would hold every unit with none left for
    those tails, so admission keeps available the units the running requests
    still need to reach their next call and low watermark.
    """  # noqa: D205
    name = "qwen3-live-host-hits"
    prompts = [
        " ".join(f"{turn}-{word}" for word in range(2495)) for turn in range(4)
    ]
    tail = " ".join(f"tail-{word}" for word in range(300))
    with _serve(deployments, name) as server:
        for prompt in prompts:
            _ask(server.base_url, name, prompt, tokens=1)
        time.sleep(server.scaled(STORE_S))
        _flush(server)
        found: list[int] = []
        errors: list[BaseException] = []

        def ask(prompt: str) -> None:
            try:
                found.append(_cached(server.base_url, name, prompt))
            except httpx.HTTPError as error:
                errors.append(error)

        # The four prompts share no block, and the device holds none of
        # theirs after the flush: what each admission finds cached it loads
        # from the host tier.
        asking = [
            threading.Thread(target=ask, args=(f"{prompt} {tail}",))
            for prompt in prompts
        ]
        for thread in asking:
            thread.start()
        for thread in asking:
            thread.join()
        print("host tokens of the four requests:", found)
        assert not errors, f"{errors[0]!r}"
        assert sum(found) > 0, found


@pytest.mark.gpus(2)
@pytest.mark.parametrize(
    "parallel",
    [
        (
            "expert",
            {
                "data_parallel_size": 2,
                "moe_config": {"expert_parallel": True},
            },
        ),
        ("data", {"data_parallel_size": 2}),
    ],
    ids=lambda parallel: parallel[0],
)
def test_a_process_of_two_devices_keeps_the_host_kv_cache(
    deployments: Deployments, parallel: tuple[str, Config]
):
    """A main process over two devices finds a prompt's blocks in the host
    tier.

    Each of its schedulers serves one device with a queue pair of its own on
    the host's buffer pool, whose host regions keep the blocks it stores,
    which an expert union computes on both devices. A prompt whose device
    copies a flush evicted is loaded back from the host, and the response is the
    one it gave before.
    """  # noqa: D205
    kind, options = parallel
    name = f"qwen3-live-host-{kind}"
    prompt = " ".join(f"item {index} of the list" for index in range(800))
    with _serve(deployments, name, options=merged(OPTIONS, options)) as server:
        response = _ask(server.base_url, name, prompt, tokens=16)
        time.sleep(server.scaled(STORE_S))
        _flush(server)
        # The device holds none of the prompt's blocks after the flush, so
        # what the admission finds cached it loads from the host tier.
        loaded = chat.complete(server.base_url, _request(name, prompt, 16))
        found = cached_tokens(loaded)
        print(f"host tokens on {kind} parallel devices:", found)
        assert found > 0, loaded["usage"]
        assert chat.content(loaded) == response


@pytest.mark.parametrize(
    "tiers",
    [
        {},
        {"host_tier": False},
        {"prefix_caching": False},
    ],
    ids=["host", "device", "uncached"],
)
def test_requests_that_outgrow_the_cache_in_decode_all_finish(
    deployments: Deployments, tiers: Config
):
    """A cache that fills while its requests decode gives one of them up.

    Admission holds what a request's prompt takes and not what it generates, so
    eight counts on a cache of 8192 tokens (768 MiB of 96 KiB tokens) outgrow it as they decode. The one
    admitted last gives its units back and continues from the tokens it
    generated, so every count ends whole and none starves. A count alone that
    fills the whole cache ends at the length the cache holds, with the finish
    reason ``cache_capacity``.
    """
    name = "qwen3-live-decode-growth"
    options = merged(
        SIZED_OPTIONS, {"kv_cache_config": {"arena_bytes": 768 << 20, **tiers}}
    )
    # About 3400 tokens each (a number of three digits, its comma and its
    # space are five tokens), so eight of them need more than three caches of
    # 8192 tokens by their ends, and the cache fills while every one decodes.
    prompt = _counting_to(700)
    with _serve(deployments, name, options=options) as server:
        streams = [_count(server.base_url, name, prompt) for _ in range(8)]
        counts = []
        for stream in streams:
            stream.join()
            assert stream.error is None, f"{stream.error!r}"
            counted = numbers(stream.text)
            assert counted == list(range(1, 701)), counted[-60:]
            assert stream.reasons == ["stop"], stream.reasons
            counts.append(len(counted))
        # Eight such counts outgrow the cache by their length alone, so every
        # one ending whole is the request given up continuing.
        print("numbers of each count:", counts)
        # A count longer than the cache holds runs alone until it fills it, and
        # ends there: its next token needs a block the whole cache lacks.
        alone = _count(server.base_url, name)
        alone.join()
        assert alone.error is None, f"{alone.error!r}"
        *whole, last = numbers(alone.text)
        print(
            "numbers of a count the cache cannot hold:",
            len(whole),
            alone.reasons,
        )
        assert whole == list(range(1, len(whole) + 1)), whole[-60:]
        # The cache is full where it ends, which may be inside its last number.
        assert str(len(whole) + 1).startswith(str(last)), (whole[-5:], last)
        assert alone.reasons == ["cache_capacity"], alone.reasons


def test_a_weight_update_leaves_the_blocks_of_the_old_weights_unread(
    deployments: Deployments,
):
    """A block in the host tier belongs to the weights that computed it.

    A prompt finds its blocks in the host tier once their device copies are
    flushed. After an update to other weights the engine keys its blocks by
    the new weights, so the same prompt finds none of them, although the new
    weights name the same model: it computes its own, which the next flush
    makes it find. The other checkpoint is another copy of the files, so the
    two weights response alike and a stale block would go unseen in the text.
    """
    other = CHECKPOINTS["qwen3-other-weights"].model
    name = "qwen3-live-weights-blocks"
    prompt = " ".join(f"item {index} of the list" for index in range(800))

    def found_in_the_host_cache(server: Server) -> int:
        """Sends the prompt on a flushed device; the host tokens it reads:
        the device holds none of its blocks after the flush.
        """  # noqa: D205
        _flush(server)
        return _cached(server.base_url, name, prompt, tokens=16)

    with _serve(deployments, name) as server:
        first = _ask(server.base_url, name, prompt, tokens=16)
        time.sleep(server.scaled(STORE_S))
        old_weights = found_in_the_host_cache(server)
        print("host tokens of the first weights:", old_weights)
        assert old_weights > 0, old_weights
        updated = admin.revision(admin.change(server, {"model": other}))
        assert updated["effect"] == "epoch", updated
        print("updated:", json.dumps(updated)[:400])
        # The blocks of the old weights are found in no tier.
        second = chat.complete(server.base_url, _request(name, prompt, 16))
        stale = cached_tokens(second)
        print("cached tokens after the update:", stale)
        assert stale == 0, second["usage"]
        assert chat.content(second) == first
        time.sleep(server.scaled(STORE_S))
        new_weights = found_in_the_host_cache(server)
        print("host tokens of the new weights:", new_weights)
        assert new_weights > 0, new_weights


def test_a_weight_update_keeps_the_stream_in_flight_going(
    deployments: Deployments,
):
    """A weight update never holds the stream in flight as long as it takes.

    A change of the model files starts a new epoch beside the serving one
    (``docs/admin.md``, Updates): the batches go on while the new checkpoint
    loads, and the stream moves to the new epoch at its switch, so the
    stream's longest silence from its last token before the update to its end
    stays below the update's duration, and the stream is whole.
    """
    other = CHECKPOINTS["qwen3-other-weights"].model
    name = "qwen3-live-weights-stream"
    with _serve(deployments, name) as server:
        stream = _start_count(server, name)
        started = time.monotonic()
        updated = admin.change(server, {"model": other})
        took = time.monotonic() - started
        assert admin.revision(updated)["effect"] == "epoch", updated.text
        stream.join()

    # The stream's silences from its last token before the update on, each
    # token's arrival its own reading.
    spans = [moment for moment in stream.arrivals if moment < started][-1:] + [
        moment for moment in stream.arrivals if moment >= started
    ]
    longest = max(
        (later - earlier for earlier, later in zip(spans, spans[1:])),
        default=0.0,
    )
    print(f"update {took:.3f} s, the stream's longest silence {longest:.3f} s")
    assert stream.error is None, f"the count failed: {stream.error!r}"
    counted = numbers(stream.text)
    assert counted == list(range(1, len(counted) + 1)), counted[-40:]
    assert len(spans) > 1, "the count ended before the update"
    assert longest < took, (
        f"the stream in flight waited {longest:.3f} s, longer than the update "
        f"took ({took:.3f} s)"
    )


def test_a_previous_epoch_in_host_storage_moves_its_weights_and_returns(
    deployments: Deployments,
):
    """``previous_epoch = "host"`` moves bytes, and a rollback brings them back.

    A target of other model files maps none of the serving epoch's weights, so
    the weights that epoch alone retains leave its GPU for host storage while
    the target serves. The target is lost on trial, and the rollback returns
    the weights and starts the epoch on them, under a stream that crosses
    both moves whole, and it responds as it did.
    """
    other = CHECKPOINTS["qwen3-other-weights"].model
    name = "qwen3-live-host-weights"
    # The target loads its checkpoint beside the serving one, and the
    # deployment's quota of the GPU holds both only past the default share.
    options = merged(
        OPTIONS,
        {
            "mem_fraction_static": 0.9,
            "update_config": {"previous_epoch": "host", "trial": HELD_TRIAL},
        },
    )
    # The weights move to host storage and back as Transfer Server copies,
    # which copy by the calibration of the case's GPU and host.
    with _serve(
        deployments,
        name,
        options=options,
        calibration=deployments.calibration(),
    ) as server:
        response = _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32)
        stream = _start_count(server, name)
        previous = admin.replica(server).epoch
        before = admin.now(server)
        with admin.changing(server, {"model": other}) as applied:
            trial = admin.wait_for_log(
                server, "update", after=before, phase="trial"
            ).fields
            assert trial["change"] == "epoch", trial

            def moved() -> bool:
                return not any(
                    sample.labels["item"] == "weights"
                    and _epochs(sample) == {previous}
                    for sample in _reservations(server)
                )

            # The weights move once the previous epoch's processes exited,
            # during the trial: its GPUs' quotas then reserve no weights of
            # the previous epoch alone, which the leader's gauges state every
            # second.
            server.wait_until(
                moved,
                ADMITTED_S,
                "the previous epoch's weights did not move",
            )
            update = _fail_the_target(server, before)
        _rolled_back(applied.result())
        print("kept:", json.dumps(update))
        # The update states the move: the bytes moved, and no host that
        # refused it.
        assert not update["host_refused"], update
        assert update["previous_epoch_kept"] == "host", update
        assert update["moved_to_host_bytes"] > 0, update
        _assert_whole(stream)
        assert _ask(server.base_url, name, RECOVERY_PROMPT, tokens=32) == (
            response
        )
        assert update["phase"] == "rolled_back", update


def test_step_changes_under_a_request_keep_its_stream_whole(
    deployments: Deployments,
):
    """Changes at a step boundary under a request leave its stream as a run
    without them.

    A scheduling limit takes effect at a scheduler's next step, each step
    reading one configuration, so every token the request computes is the
    one its stream delivers. The count crosses as many changes as fit under
    it, each one converged before the next is applied.
    """  # noqa: D205
    name = "qwen3-live-switches"
    switches = 0
    # A step change is on trial until it commits, so a trial of a second lets
    # many of them converge under one count.
    options = merged(OPTIONS, {"update_config": {"trial": STEP_TRIAL}})
    with _serve(deployments, name, options=options) as server:
        for _ in range(2):
            stream = _start_count(server, name)
            while not stream.ended:
                switches += 1
                size = 4 if switches % 2 else 8
                record = _apply(
                    server, {"scheduler_config": {"max_batch": size}}
                )
                assert record["effect"] == "step", record
            _assert_whole(stream)
    print("switches:", switches)
    assert switches >= 20, switches


#: Options each change of which takes effect at the engines' next step: what
#: every main process reads beside its batches, what a start reads, the
#: cache's switches turned off, and a lower share of the GPUs (the default
#: `mem_fraction_static` is 0.7). Each value differs from the deployment's.
STEP_OPTIONS: list[Config] = [
    {"worker_config": {"watchdog_timeout": "100s"}},
    {"worker_config": {"join_timeout": "100s"}},
    {"worker_config": {"compare_timeout": "100s"}},
    {"worker_config": {"report_period": "500ms"}},
    {"worker_config": {"copy_budget": "64MiB"}},
    {"device_config": {"queue_depth": 3}},
    {"profiling_config": {"nvtx_ranges": True}},
    {"kv_cache_config": {"host_tier": False}},
    {"kv_cache_config": {"prefix_caching": False}},
    {"mem_fraction_static": 0.6},
]


def test_step_options_change_with_no_new_process(deployments: Deployments):
    """A change of an option that takes effect at the next step starts no
    process: the replica serves the same epoch with the same processes, and
    a request streamed across the changes is whole.
    """  # noqa: D205
    name = "qwen3-live-step-options"
    with _serve(deployments, name) as server:
        epoch = admin.replica(server).epoch
        launched = admin.processes(server)
        stream = _start_count(server, name)
        for change in STEP_OPTIONS:
            record = _apply(server, change)
            assert record["effect"] == "step", (change, record)
            assert admin.replica(server).epoch == epoch, change
        _assert_whole(stream)
        assert admin.processes(server) == launched


#: The drafts a verification of the speculating deployment carries at most.
SPECULATED_DRAFTS = 3

#: The responses of each prompt a closed-loop case (a kernel generation's, the
#: speculation toggle's) serves before its first update, which every later
#: response of the prompt holds to by vLLM's near-tie rule: the serving's own
#: batch variance, which no single response stands for. Enough that a
#: token a flat position ranks in a quarter of the serving's responses (the
#: lighthouse prompt's ' John', on main and engine-half alike) is ranked by
#: one of them all but surely (0.75 ** 24 < 0.1%).
REFERENCE_RESPONSES = 24

#: The relative logit difference past which the sandbox refuses a generation
#: whatever its distributions: the documented default of
#: ``worker_config.shadow.logit_ceiling``, which a kernel generation case's
#: deployment serves by.
LOGIT_CEILING = 0.25

#: The prompts of a kernel generation case's closed loop, one request in
#: flight each, so that steps of eight rows run while the generation
#: prepares, and the tokens each response generates.
GENERATION_PROMPTS = (
    "Explain what a KV cache is in two sentences.",
    "Name three prime numbers above one hundred.",
    "Write one sentence about the sea.",
    "What is 17 times 23?",
    "Give a synonym for 'quick'.",
    "Summarize the plot of a story about a lighthouse.",
    "Translate 'good morning' into French.",
    "List two uses of a thermometer.",
)
GENERATION_TOKENS = 96

#: The ``main`` of a Qwen3.6 deployment.
QWEN36_MAIN = "fn main() {\n    qwen36::register();\n}\n"

#: A model package a kernel generation case serves: the package's name among
#: the workspace's models, and the crate name its ``main`` registers.
QWEN36 = ("qwen36", "qwen36")
FLASH_NEXT = ("qwen4-exp", "qwen4_exp")


def _model_main(crate: str, chunked: bool) -> str:
    """The ``main`` of a deployment that registers the model crate `crate`
    and, when `chunked`, also the kernel package ``chunked-rms-norm`` for
    every ``add_rms_norm`` call of the model, traversing a row in chunks of
    1024 elements: a kernel other than the base's, at a function every step
    of the model computes, verifications among them.
    """  # noqa: D205
    kernel = "    chunked_rms_norm::register(1024);\n" if chunked else ""
    return f"fn main() {{\n    {crate}::register();\n{kernel}}}\n"


#: The engine's line for a generation its shadow sandbox verified
#: (``backends/engine/src/process/mod.rs``): the largest relative difference
#: of the generation's probe-step logits from the serving generation's.
VERIFIED = re.compile(
    r"the shadow sandbox computed the generation's probe steps"
    r".*?\bverdict=(?P<verdict>\w+)"
    r".*?\bl_inf=(?P<difference>\S+)"
)

#: The ANSI escapes of a log's colored fields.
ESCAPES = re.compile(r"\x1b\[[0-9;]*m")


class _Loop:
    """A closed loop of greedy requests, one in flight per prompt, that keeps
    each prompt's responses with the tokens ranked beside every token, and
    every failure, as they happen.
    """  # noqa: D205

    def __init__(
        self, base_url: str, name: str, prompts: tuple[str, ...]
    ) -> None:
        self.base_url = base_url
        self.name = name
        self.failures: list[str] = []
        self.responses: dict[str, list[list[tuple[str, set[str]]]]] = {
            prompt: [] for prompt in prompts
        }
        self.completed = 0
        self._progress = threading.Condition()
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._run, args=(prompt,), daemon=True)
            for prompt in prompts
        ]
        for thread in self._threads:
            thread.start()

    def served(self, count: int) -> None:
        """Wait until the loop completed `count` requests, or one failed."""
        with self._progress:
            self._progress.wait_for(
                lambda: self.completed >= count or bool(self.failures)
            )

    def _run(self, prompt: str) -> None:
        request = {
            **_request(self.name, prompt, GENERATION_TOKENS),
            "logprobs": True,
            "top_logprobs": 5,
        }
        while not self._stop.is_set():
            try:
                response = chat.complete(self.base_url, request)
            except httpx.HTTPError as error:
                with self._progress:
                    self.failures.append(f"{prompt!r}: {error!r}")
                    self._progress.notify_all()
                return
            with self._progress:
                self.responses[prompt].append(chat.ranked_tokens(response))
                self.completed += 1
                self._progress.notify_all()

    def served_each(self, count: int) -> None:
        """Wait until the loop kept `count` responses of every prompt, or one
        request failed.
        """  # noqa: D205
        with self._progress:
            self._progress.wait_for(
                lambda: (
                    bool(self.failures)
                    or all(
                        len(kept) >= count for kept in self.responses.values()
                    )
                )
            )

    def counts(self) -> dict[str, int]:
        """How many responses of each prompt the loop has kept so far."""
        with self._progress:
            return {
                prompt: len(responses)
                for prompt, responses in self.responses.items()
            }

    def stop(self) -> None:
        """End the loop once every request in flight responded."""
        self._stop.set()
        for thread in self._threads:
            thread.join()


def _kernel_generation(
    deployments: Deployments,
    repository: Path,
    name: str,
    options: Config,
    model: tuple[str, str] = QWEN36,
) -> dict[str, Any]:
    """Serve the model package `model` (:data:`QWEN36`, :data:`FLASH_NEXT`)
    with `options` and, while a closed loop of greedy requests runs, apply
    the same package with the kernel package ``chunked-rms-norm`` registered
    beside the model.

    Holds what every such update states: it is a generation the engine's
    shadow sandbox verified within the deployment's shadow bounds, it
    commits, no request fails, requests keep completing on the new kernel
    after the commit, and every response kept after the update began holds,
    by vLLM's near-tie rule with its top 5 tokens, to the
    :data:`REFERENCE_RESPONSES` responses of its prompt served before it
    (:func:`chat.assert_close_to_any`). Returns the update's record.
    """  # noqa: D205
    package, crate = model
    serving = {
        "evoserve": {"path": str(packages.package_dir(repository, "evoserve"))},
        package: {"path": str(packages.package_dir(repository, package))},
    }
    with deployments.serve(
        options,
        name=name,
        dependencies=serving,
        main=_model_main(crate, chunked=False),
    ) as server:
        assert server.package is not None
        loop = _Loop(server.base_url, name, GENERATION_PROMPTS)
        # Each prompt's responses served before the update: the serving's own
        # batch variance, which every later response holds to.
        references: dict[str, int] = {}
        try:
            loop.served_each(REFERENCE_RESPONSES)
            references = loop.counts()

            # The next package: the same options, the kernel package among
            # its dependencies and registered beside the model.
            current = admin.current(server).config
            packages.write(
                server.package,
                current,
                dependencies={
                    **serving,
                    "chunked-rms-norm": {
                        "path": str(
                            packages.package_dir(repository, "chunked-rms-norm")
                        )
                    },
                },
                main=_model_main(crate, chunked=True),
            )
            record = admin.revision(admin.run(server))

            # Requests keep completing on the new kernel after the commit.
            committed = loop.completed
            loop.served(committed + len(GENERATION_PROMPTS))
        finally:
            loop.stop()
        assert server.log_path is not None
        log = ESCAPES.sub("", server.log_path.read_text(errors="replace"))

    verified = [match.groupdict() for match in VERIFIED.finditer(log)]
    (deployments.directory / "verified.json").write_text(
        json.dumps(
            {"verified": verified, "responses": loop.responses},
            default=sorted,
            indent=1,
        )
    )
    assert not loop.failures, loop.failures
    assert record["effect"] == "generation", record
    assert loop.completed >= committed + len(GENERATION_PROMPTS)

    # Every response kept after the update began is a greedy response of its
    # prompt as the serving gave them before it, up to the near-tie rule: the
    # batches a closed loop forms differ in rows, and buckets of other rows
    # reduce in another order, so the reference is the set of them.
    for prompt, responses in loop.responses.items():
        served = references[prompt]
        for index, response in enumerate(responses[served:], start=served):
            chat.assert_close_to_any(
                responses[:served], response, f"{prompt!r} {index}"
            )

    # The sandbox verified the generation once and passed it.
    assert len(verified) == 1, verified
    assert verified[0]["verdict"] in ("Strict", "Distribution"), verified
    assert float(verified[0]["difference"]) <= LOGIT_CEILING, verified
    return record


@pytest.mark.model("qwen3.6")
def test_a_speculating_deployments_kernel_generation_is_verified_and_commits(
    deployments: Deployments, repository: Path
):
    """A kernel generation of a deployment that speculates is verified in its
    shadow sandbox and commits, and the requests go on as they would.

    Qwen3.6 serves as its model package with its multi-token-prediction head
    speculating three drafts, so every step past a prompt is a verification
    whose rows each take the request's token and its drafts. While a closed
    loop of greedy requests runs, the package gains the kernel package
    ``chunked-rms-norm``, which covers the base's ``add_rms_norm`` for every
    call of the model. The sandbox computes its probe steps with the
    generation within the deployment's shadow bounds; the update commits,
    no request fails, requests keep completing on the new kernel, and every
    response of a prompt kept across and after the switch holds by vLLM's
    near-tie rule to the responses of its prompt served before the update.
    """  # noqa: D205
    name = "qwen36-live-speculating"
    options = merged(
        OPTIONS,
        {
            "model": CHECKPOINTS["qwen3.6"].model,
            "served_model_name": name,
            "speculative_config": {"num_draft_tokens": SPECULATED_DRAFTS},
        },
    )
    _kernel_generation(deployments, repository, name, options)


@pytest.mark.model("qwen3.6")
def test_a_recurrent_deployments_kernel_generation_is_verified_and_commits(
    deployments: Deployments, repository: Path
):
    """A kernel generation of a deployment that keeps a recurrent state and
    speculates nothing is verified in its shadow sandbox and commits, and the
    requests go on as they would.

    Qwen3.6 serves as its model package without drafts. While a closed loop
    of greedy requests runs, the package gains the kernel package
    ``chunked-rms-norm``. The sandbox advances the recurrent states of its
    own probe requests through its prompts and decodes with the generation,
    within the deployment's shadow bounds; the update commits, no request fails,
    requests keep completing on the new kernel, and every response kept
    after the update began holds by vLLM's near-tie rule to the responses of
    its prompt served before it.
    """  # noqa: D205
    name = "qwen36-live-recurrent"
    options = merged(
        OPTIONS,
        {
            "model": CHECKPOINTS["qwen3.6"].model,
            "served_model_name": name,
        },
    )
    _kernel_generation(deployments, repository, name, options)


@pytest.mark.model("qwen4_exp")
def test_a_kernel_generation_of_a_model_that_opens_with_device_kernels_commits(
    deployments: Deployments, repository: Path
):
    """A kernel generation of a deployment whose model's opening launches
    device kernels is verified in its shadow sandbox and commits, and the
    requests go on as they would.

    Qwen3.8 Flash Next serves in NVFP4 as its model package: opening it
    launches kernels that write tables its load allocates, which the
    sandbox's model of the generation computes with as the serving model
    does. While a closed loop of greedy requests runs, the package gains the
    kernel package ``chunked-rms-norm``, a generation of other modules, whose
    model the sandbox opens over the serving weights; the sandbox passes it
    within the deployment's shadow bounds, the update commits, no request
    fails, requests keep completing on the new kernel, and every response
    kept after the update began holds by vLLM's near-tie rule to the
    responses of its prompt served before it.

    The checkpoint's weights take about 120 GB of a GB200's memory: the
    deployment holds 0.85 of it and sizes its arena from what the weights
    leave, which holds two requests of 8192 positions at once,
    rather than the fixed arena of the module's other deployments.
    """  # noqa: D205
    name = "flash-next-live-kernels"
    sized = {
        key: value for key, value in OPTIONS.items() if key != "kv_cache_config"
    }
    options = merged(
        sized,
        {
            "model": CHECKPOINTS["qwen3.8-flash-next-nvfp4"].model,
            "served_model_name": name,
            "max_model_len": 8192,
            "mem_fraction_static": 0.85,
        },
    )
    _kernel_generation(deployments, repository, name, options, FLASH_NEXT)


@pytest.mark.model("qwen3.6")
def test_speculation_turns_on_and_off_in_place_under_requests(
    deployments: Deployments, repository: Path
):
    """A deployment turns speculation on and off in place, and every request
    is served.

    Qwen3.6 serves as its model package without drafts: its request slots
    hold one next token a row, and its arena lays out no token pages, the
    pages a strided step keeps the recurrent state after each of its tokens
    in. While a closed loop of greedy requests runs, the package states
    ``speculative_config.num_draft_tokens`` 3: a generation inside the
    serving engine, whose verifications continue from four tokens a row. Its
    shape holds a slot future of its own and token pages of its own, made
    beside the serving shape and handed each slot's next token at the switch.
    It commits, and the package then states no drafts again, a generation
    that commits as well and releases those pages. No request fails,
    requests keep completing after each commit, and a switch changes no
    response beyond the serving's own batch variance: every response kept
    after the first update began holds, by vLLM's near-tie rule with its top
    5 tokens, to some response of its prompt served before the update
    (:data:`REFERENCE_RESPONSES` of each, :func:`chat.assert_close_to_any`).
    Where it first differs from all of them, some such response with the
    same prefix ranks its token among its 5, and it ranks that response's
    token among its own.

    The reference is that set rather than the prompt's first response because
    greedy responses of one prompt differ with the batch they are served in,
    without any update, on main and engine-half alike: over 100 s of this
    closed loop at 0 drafts with no update, 14.6% (main) and 13.9%
    (engine-half) of the responses differ from their prompt's first, and
    over the positions they share the 5 ranked tokens' log probabilities
    move by up to 2.0 and 2.1 nats (the 99th percentile 1.375 on both; the
    chosen token's by at most 0.40). At a flat position (the lighthouse
    prompt's token 27, six names within 0.8 nats) a token's membership in
    the top 5 changes from response to response, so a single response
    cannot stand for the serving's variance there.
    """  # noqa: D205
    name = "qwen36-live-drafts"
    serving = {
        "evoserve": {"path": str(packages.package_dir(repository, "evoserve"))},
        "qwen36": {"path": str(packages.package_dir(repository, "qwen36"))},
    }
    options = merged(
        OPTIONS,
        {"model": CHECKPOINTS["qwen3.6"].model, "served_model_name": name},
    )
    with deployments.serve(
        options, name=name, dependencies=serving, main=QWEN36_MAIN
    ) as server:
        assert server.package is not None
        loop = _Loop(server.base_url, name, GENERATION_PROMPTS)
        # Each prompt's responses served before the first update: the
        # serving's own batch variance, which every later response holds to.
        references: dict[str, int] = {}
        try:
            loop.served_each(REFERENCE_RESPONSES)
            references = loop.counts()
            for drafts in (SPECULATED_DRAFTS, 0):
                current = admin.current(server).config
                packages.write(
                    server.package,
                    merged(
                        current,
                        {"speculative_config": {"num_draft_tokens": drafts}},
                    ),
                    dependencies=serving,
                    main=QWEN36_MAIN,
                )
                record = admin.revision(admin.run(server))
                assert record["effect"] == "generation", (drafts, record)
                assert not loop.failures, (drafts, loop.failures)

                # Requests keep completing under the committed count.
                committed = loop.completed
                loop.served(committed + len(GENERATION_PROMPTS))
        finally:
            loop.stop()

    assert not loop.failures, loop.failures
    for prompt, responses in loop.responses.items():
        served = references[prompt]
        for index, response in enumerate(responses[served:], start=served):
            chat.assert_close_to_any(
                responses[:served], response, f"{prompt!r} {index}"
            )
