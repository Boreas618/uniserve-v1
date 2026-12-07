"""A deployment's schedule package.

Each case serves a deployment crate whose ``main`` is the one of
``tests/deployments/<package>``, registering the schedule package of
``packages/`` at ``schedule``, with the base's built-in model package
computing the model, and shows the package's decision from outside, through
what the HTTP responds and the observation store (``/admin/query``) state:

- **shortest-first.** One request runs alone (``max_running_requests = 1``)
  while prompts of several lengths arrive longest first; they complete
  shortest first.
- **priority.** The same, with prompts of one length and the priorities
  ``3, 1, 2, 0`` arriving in that order; they complete in priority order.
- **deadline.** One request runs alone while requests of the priorities
  ``1`` (a deadline of half a second), ``2`` (ten minutes) and ``0`` (none)
  wait behind it: the first is rejected with ``503 request_rejected`` while
  the running request still generates, and the others complete.
- **chunked-prefill.** A request decodes while a prompt of several thousand
  tokens arrives, with a chunk of 256 tokens: the decode keeps generating
  through the prompt's prefill, a token for each of its chunks.
- **prefill-share.** The same with a step budget of 1024 tokens and a chunk
  of the whole budget, of which the package gives prompts a quarter: a token
  of the decode for each quarter of a budget the prompt took.
- **cache-aware.** Two data-parallel replicas; a prompt responded once is
  asked again several times, one at a time, and every repetition is routed
  to the replica whose prefix cache holds it, reading it from there.
- **disaggregation.** Two data-parallel replicas: replica 0 computes every
  prompt and replica 1 imports and decodes every request.
- **pd-schedule and chunk.** Two data-parallel replicas routed by
  ``pd-schedule``, with the controller ``chunk``, both reading the
  latencies the requests make against targets out of reach: the routing
  schedule publishes its count of prefill groups as a gauge, the controller
  reads a p99 time to first token over its target and doubles the prefill
  chunk, a revision it submits, and every request is responded to.
- **speculation.** Qwen3.6-35B-A3B with its multi-token-prediction drafter:
  a request whose drafts the target keeps accepting is granted more drafts
  per verification than the one draft every request starts with.
- **reclaim.** A KV cache too small for the requests that arrive together:
  the cached blocks of a completed request are given up before any request,
  and the requests given up are the lowest priority; every response agrees
  with the greedy response the request gets alone by vLLM's near-tie rule.

- **a trap.** A deployment whose schedule is the built-in one wrapped so
  that an instance of its module traps in a step, after its first, that
  holds a request of priority ``-3`` at sixteen generated tokens: the
  scheduler serves a fresh instance of the module, the requests in flight go
  on with their contexts as they were, none is preempted, resumed or
  computed again, and every response agrees with the greedy response the
  request gets alone by vLLM's near-tie rule.
- **a refused value.** A deployment served by the built-in schedule is
  updated to a module whose schedule asks one token more than a request has
  pending for the requests of priority ``-2``, a program that converges at
  once; then requests arrive, one of that priority: the scheduler refuses
  every answer that names it, counting each refusal, the requests make no
  progress until the starvation bound makes the stall the package's fault,
  the built-in schedule serves on, and every request is responded to.

Each case records what it observed as the junit property ``observed``.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from hlse_testing import admin, chat, packages
from hlse_testing.assets import CHECKPOINTS
from hlse_testing.deployments import Deployments
from hlse_testing.packages import merged
from hlse_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
]

#: The deployments' served model name.
NAME = "schedule-package"

#: How long the observation store may take to report what a phase did, in
#: seconds: sixty report periods (``worker_config.report_period``).
REPORTED_S = 60

Record = Callable[[str, object], None]


def crate(repository: Path, name: str) -> dict[str, Any]:
    """The ``dependencies`` and ``main`` of a deployment crate whose schedule
    is the policy `name` from ``packages/schedules``, and the ``main`` of
    ``tests/deployments/<name>``, which registers it.
    """  # noqa: D205
    main = repository / "tests" / "deployments" / name / "src" / "main.rs"
    return {
        "dependencies": {
            "hlse": {"path": str(repository / "sdk" / "hlse")},
            "schedules": {
                "path": str(packages.package_dir(repository, "schedules"))
            },
        },
        "main": main.read_text(),
    }


def deployment(
    checkpoint: str = "qwen3-dense", **options: Any
) -> dict[str, Any]:
    """The options of a deployment of `checkpoint`, with `options` over
    them.
    """  # noqa: D205
    return merged(
        {
            "model": CHECKPOINTS[checkpoint].model,
            "served_model_name": NAME,
            "max_model_len": 16384,
            # A few graph buckets: what a case shows is a schedule's
            # decision, which every bucket size serves alike.
            "cuda_graph_config": {
                "prefill_token_sizes": [1024],
                "decode_batch_sizes": [1, 2, 4, 8],
            },
        },
        options,
    )


def ask(
    base_url: str, prompt: str, max_tokens: int, **fields: Any
) -> dict[str, Any]:
    """The greedy response to `prompt`, exactly `max_tokens` tokens long."""
    return chat.complete(
        base_url,
        chat.body(
            NAME,
            prompt,
            max_tokens,
            **chat.GREEDY,
            **chat.NO_THINKING,
            ignore_eos=True,
            **fields,
        ),
    )


class Stream:
    """A streamed greedy response read on a thread: the monotonic time each
    of its tokens arrived.
    """  # noqa: D205

    def __init__(self, base_url: str, prompt: str, max_tokens: int) -> None:
        self.arrivals: list[float] = []
        self.usage: dict[str, Any] | None = None
        self.failure: str | None = None
        self.sent = time.monotonic()
        self._first = threading.Event()
        request = chat.stream_options(
            chat.body(
                NAME,
                prompt,
                max_tokens,
                **chat.GREEDY,
                **chat.NO_THINKING,
                ignore_eos=True,
                logprobs=True,
            )
        )
        self._thread = threading.Thread(
            target=self._read, args=(base_url, request), daemon=True
        )
        self._thread.start()

    def _read(self, base_url: str, request: dict[str, Any]) -> None:
        try:
            with httpx.stream(
                "POST",
                f"{base_url}/v1/chat/completions",
                json=request,
                timeout=chat.COMPLETION_S,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    tokens, usage, done = chat.stream_tokens(line)
                    now = time.monotonic()
                    self.arrivals.extend(now for _ in tokens)
                    if tokens:
                        self._first.set()
                    if usage is not None:
                        self.usage = usage
                    if done:
                        break
        except httpx.HTTPError as error:
            self.failure = repr(error)
        finally:
            self._first.set()

    def first_token(self) -> float:
        """When the first token arrived, once it did."""
        self._first.wait(chat.COMPLETION_S)
        assert self.failure is None, self.failure
        assert self.arrivals, "the stream ended with no token"
        return self.arrivals[0]

    def join(self) -> None:
        """Wait for the response's end."""
        self._thread.join(chat.COMPLETION_S)
        assert self.failure is None, self.failure


def responded_in_order(
    base_url: str, requests: list[tuple[str, dict[str, Any]]]
) -> list[str]:
    """Send `requests`, each a label and the fields of a short greedy response
    (its ``prompt`` among them), one after another, and return the labels in
    the order their responses completed.
    """  # noqa: D205
    order: list[str] = []
    failures: list[str] = []
    lock = threading.Lock()

    def send(label: str, fields: dict[str, Any]) -> None:
        fields = dict(fields)
        try:
            ask(base_url, fields.pop("prompt"), 8, **fields)
        except httpx.HTTPError as error:
            with lock:
                failures.append(f"{label}: {error!r}")
            return
        with lock:
            order.append(label)

    threads = []
    for label, fields in requests:
        thread = threading.Thread(
            target=send, args=(label, fields), daemon=True
        )
        thread.start()
        threads.append(thread)
        # Each arrives after the one before it.
        time.sleep(0.2)
    for thread in threads:
        thread.join(chat.COMPLETION_S)
    assert not failures, failures
    return order


def holding(base_url: str) -> Stream:
    """A request that generates for several seconds, once it generates: the
    request that runs while others arrive and wait.
    """  # noqa: D205
    stream = Stream(
        base_url, "Count from one upwards, one number per line.", 256
    )
    stream.first_token()
    return stream


def test_shortest_first_admits_the_shortest_waiting_prompt_first(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """Prompts that wait together are admitted shortest first, whatever
    their arrival order: with one request running at a time, they complete
    in the order of their lengths.
    """  # noqa: D205
    lengths = [120, 60, 30, 5]
    config = deployment(max_running_requests=1)
    with deployments.serve(
        config, name="shortest-first", **crate(repository, "shortest-first")
    ) as server:
        holder = holding(server.base_url)
        order = responded_in_order(
            server.base_url,
            [
                (str(records), {"prompt": chat.long_prompt(records)})
                for records in lengths
            ],
        )
        holder.join()

    record_property(
        "observed", json.dumps({"arrived": lengths, "completed": order})
    )
    assert [int(label) for label in order] == sorted(lengths)


def test_priority_serves_waiting_requests_in_priority_order(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """Requests that wait together are served by their stated priority,
    lower first, whatever their arrival order.
    """  # noqa: D205
    priorities = [3, 1, 2, 0]
    config = deployment(max_running_requests=1)
    with deployments.serve(
        config, name="priority", **crate(repository, "priority")
    ) as server:
        holder = holding(server.base_url)
        order = responded_in_order(
            server.base_url,
            [
                (
                    str(priority),
                    {
                        "prompt": f"Name a colour. ({priority})",
                        "priority": priority,
                    },
                )
                for priority in priorities
            ],
        )
        holder.join()

    record_property(
        "observed", json.dumps({"arrived": priorities, "completed": order})
    )
    assert [int(label) for label in order] == sorted(priorities)


def test_deadline_rejects_a_waiting_request_past_its_deadline(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """A request that waits behind a running one until its wait and its
    estimated prefill pass its priority's deadline is rejected with
    ``503 request_rejected`` while it still waits; the running request and
    the waiting requests whose priority bounds them by no deadline or by one
    they meet complete.
    """  # noqa: D205
    # `tests/deployments/deadline`: priority 1 within half a second, priority
    # 2 within ten minutes, priority 0 unbounded.
    priorities = {"expired": 1, "within": 2, "unbounded": 0}
    config = deployment(max_running_requests=1)
    with deployments.serve(
        config, name="deadline", **crate(repository, "deadline")
    ) as server:
        # Several seconds of decoding, which the others wait behind.
        holder = Stream(
            server.base_url,
            "Count from one upwards, one number per line.",
            1024,
        )
        holder.first_token()

        responses: dict[str, tuple[httpx.Response, float]] = {}

        def send(label: str) -> None:
            request = chat.body(
                NAME,
                f"Name a colour. ({label})",
                8,
                **chat.GREEDY,
                **chat.NO_THINKING,
                ignore_eos=True,
                priority=priorities[label],
            )
            response = httpx.post(
                f"{server.base_url}/v1/chat/completions",
                json=request,
                timeout=chat.COMPLETION_S,
            )
            responses[label] = (response, time.monotonic())

        threads = [
            threading.Thread(target=send, args=(label,), daemon=True)
            for label in priorities
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(chat.COMPLETION_S)
        holder.join()

    expired, rejected_at = responses["expired"]
    record_property(
        "observed",
        json.dumps(
            {
                label: {"status": response.status_code, "body": response.text}
                for label, (response, _) in responses.items()
            }
            | {"holder": holder.usage}
        ),
    )
    assert expired.status_code == 503, expired.text
    assert expired.json()["error"]["code"] == "request_rejected", expired.text
    # Rejected while it waited, not once the running request let it in.
    assert rejected_at < holder.arrivals[-1]
    for label in ("within", "unbounded"):
        response, _ = responses[label]
        assert response.status_code == 200, (label, response.text)
        assert response.json()["usage"]["completion_tokens"] == 8, label
    assert holder.usage is not None
    assert holder.usage["completion_tokens"] == 1024, holder.usage


def decoded_during_prefill(server: Server, records: int) -> dict[str, Any]:
    """How many tokens a decoding request generated while a prompt of
    `records` records (:func:`hlse_testing.chat.long_prompt`) waited for
    its first token, and the prompt's length in tokens.
    """  # noqa: D205
    decoding = Stream(
        server.base_url, "Count from one upwards, one number per line.", 2048
    )
    decoding.first_token()
    # The decode is under way, a token a step.
    while len(decoding.arrivals) < 8:
        time.sleep(0.05)

    prompt = Stream(server.base_url, chat.long_prompt(records), 4)
    sent = prompt.sent
    first = prompt.first_token()
    prompt.join()
    during = sum(1 for arrival in decoding.arrivals if sent < arrival < first)
    decoding.join()

    assert prompt.usage is not None
    return {
        "prompt_tokens": prompt.usage["prompt_tokens"],
        "decoded_during_prefill": during,
    }


def test_chunked_prefill_computes_a_long_prompt_a_chunk_a_step(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """A prompt of several thousand tokens prefills 256 tokens a step beside
    a decode, which generates a token at each of those steps.
    """  # noqa: D205
    chunk = 256
    config = deployment(
        scheduler_config={"chunked_prefill_size": chunk},
    )
    with deployments.serve(
        config, name="chunked-prefill", **crate(repository, "chunked-prefill")
    ) as server:
        observed = decoded_during_prefill(server, 250)

    record_property("observed", json.dumps({"chunk": chunk, **observed}))
    steps = math.ceil(observed["prompt_tokens"] / chunk)
    # The steps of the prompt's chunks, less the one that samples its first
    # token and one of slack for the decode's step in flight at its arrival.
    assert observed["decoded_during_prefill"] >= steps - 2, observed


def test_prefill_share_bounds_prompts_to_a_quarter_of_a_step(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """With a step budget of 1024 tokens and a chunk bound of the whole
    budget, which binds no prompt, a long prompt prefills a quarter of the
    budget a step beside a decode.
    """  # noqa: D205
    budget = 1024
    config = deployment(
        max_num_batched_tokens=budget,
        # A chunk bound may not pass the largest bucket the budget captures.
        scheduler_config={"chunked_prefill_size": budget},
    )
    with deployments.serve(
        config, name="prefill-share", **crate(repository, "prefill-share")
    ) as server:
        observed = decoded_during_prefill(server, 250)

    record_property("observed", json.dumps({"budget": budget, **observed}))
    share = math.ceil(observed["prompt_tokens"] / (budget // 4))
    whole = math.ceil(observed["prompt_tokens"] / budget)
    assert observed["decoded_during_prefill"] >= share - 2, observed
    assert observed["decoded_during_prefill"] > whole + 1, observed


#: The two replicas, by the ``replica`` label of their rows: each an engine
#: of its own whose one scheduler is labelled ``scheduler="0"``.
REPLICAS = ("0", "1")


def per_scheduler(server: Server, name: str) -> dict[str, float]:
    """The counter `name` of each replica's scheduler."""
    return {
        replica: admin.counter(server, name, replica=replica)
        for replica in REPLICAS
    }


def reported(
    server: Server, name: str, before: dict[str, float], total: int
) -> dict[str, float]:
    """What each replica's counter `name` added since `before`, once the
    reports count `total` of them.
    """  # noqa: D205
    grown: dict[str, float] = {}

    def counted() -> bool:
        now = per_scheduler(server, name)
        grown.update({key: now[key] - before[key] for key in now})
        return sum(grown.values()) >= total

    server.wait_until(counted, REPORTED_S, f"{name} did not count {total}")
    return grown


def two_replicas() -> dict[str, Any]:
    """Two data-parallel replicas of one GPU each."""
    return {
        "data_parallel_size": 2,
        "worker_groups": [
            {
                "id": f"model-{replica}",
                "ranks": [f"cuda:{replica}"],
                "queue_depth": 2,
                "blocks": {"model": {}},
            }
            for replica in (0, 1)
        ],
    }


ADMITTED = "hlse_scheduler_admitted_requests_total"


@pytest.mark.gpus(2)
def test_cache_aware_routes_a_repeated_prompt_to_the_replica_that_holds_it(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """A prompt asked again goes to the replica whose prefix cache holds it,
    every time, and reads its prefix from there.
    """  # noqa: D205
    prompt = chat.long_prompt(60)
    repeats = 6
    config = merged(deployment(), two_replicas())
    with deployments.serve(
        config, name="cache-aware", **crate(repository, "cache-aware")
    ) as server:
        before = per_scheduler(server, ADMITTED)
        ask(server.base_url, prompt, 4)
        first = reported(server, ADMITTED, before, 1)
        holder = max(first, key=first.__getitem__)

        before = per_scheduler(server, ADMITTED)
        cached = [
            ask(server.base_url, prompt, 4)["usage"]["prompt_tokens_details"][
                "cached_tokens"
            ]
            for _ in range(repeats)
        ]
        routed = reported(server, ADMITTED, before, repeats)

    record_property(
        "observed",
        json.dumps(
            {"holder": holder, "routed": routed, "cached_tokens": cached}
        ),
    )
    assert routed[holder] == repeats, routed
    assert all(tokens > 0 for tokens in cached), cached


IMPORTS = "hlse_request_imports_total"


@pytest.mark.gpus(2)
def test_disaggregation_prefills_on_one_replica_and_decodes_on_the_other(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """Of two replicas, the first computes every prompt and the second
    imports every request from it and decodes it.
    """  # noqa: D205
    prompts = [
        "Name the planets of the solar system in order from the sun.",
        "Write a haiku about a lighthouse in winter.",
        chat.long_prompt(40),
    ]
    config = merged(deployment(), two_replicas())
    with deployments.serve(
        config,
        name="disaggregation",
        **crate(repository, "disaggregation"),
        calibration=deployments.calibration(),
    ) as server:
        before = per_scheduler(server, IMPORTS)
        responses = [
            chat.content(ask(server.base_url, prompt, 32)) for prompt in prompts
        ]
        imported = reported(server, IMPORTS, before, len(prompts))

    record_property(
        "observed", json.dumps({"imported": imported, "responses": responses})
    )
    assert imported == {"0": 0, "1": len(prompts)}, imported
    assert all(responses), responses


#: The gauge ``pd-schedule`` publishes its count of prefill groups as.
PREFILL_GROUPS = "prefill_groups"

#: How long the controller ``chunk`` may take to read the latencies of the
#: requests and its revision to end, in seconds: a few of its ten-second
#: periods and an update's convergence.
REVISED_S = 120


@pytest.mark.gpus(2)
def test_pd_schedule_and_chunk_read_the_deployments_latencies(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """The routing schedule ``pd-schedule`` publishes its count of prefill
    groups, which is one of two, and the controller ``chunk`` reads the p99
    time to first token of the requests, over its target of a millisecond,
    and doubles the prefill chunk of 512 tokens to the step's budget of
    1024, a revision it submits that converges; every request is responded
    to.
    """  # noqa: D205
    name = "pd-schedule"
    main = repository / "tests" / "deployments" / name / "src" / "main.rs"
    config = merged(
        deployment(
            max_num_batched_tokens=1024,
            scheduler_config={"chunked_prefill_size": 512},
        ),
        two_replicas(),
    )
    with deployments.serve(
        config,
        name=name,
        dependencies={
            "hlse": {"path": str(repository / "sdk" / "hlse")},
            "schedules": {
                "path": str(packages.package_dir(repository, "schedules"))
            },
            "controllers": {
                "path": str(packages.package_dir(repository, "controllers"))
            },
        },
        main=main.read_text(),
        calibration=deployments.calibration(),
    ) as server:
        start = admin.now(server)
        responses: list[str] = []
        revisions: list[admin.Event] = []
        deadline = time.monotonic() + server.scaled(REVISED_S)
        # Requests go on until the controller's revision ended: each of its
        # readings is of the last ten seconds' latencies.
        while not revisions:
            assert time.monotonic() < deadline, (
                f"no revision of chunk ended within {REVISED_S} s "
                f"after {len(responses)} responses"
            )
            responses.append(
                chat.content(ask(server.base_url, chat.long_prompt(20), 32))
            )
            revisions = admin.events(
                server, "revision", after=start, submitter="chunk"
            )
        groups = admin.gauge(server, PREFILL_GROUPS, after=start)

    [revision] = revisions[:1]
    record_property(
        "observed",
        json.dumps(
            {
                "responses": len(responses),
                "prefill_groups": [sample.value for sample in groups],
                "revision": {
                    key: revision.fields.get(key)
                    for key in ("changes", "effect", "result", "reason")
                },
            }
        ),
    )
    assert all(responses), responses
    assert [sample.value for sample in groups] == [1.0], groups
    assert revision.fields["result"] == "converged", revision.fields
    assert "chunked_prefill_size" in json.dumps(revision.fields["changes"]), (
        revision.fields
    )


@pytest.mark.model("qwen3.6")
def test_speculation_grants_drafts_by_their_measured_acceptance(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """A request whose drafts the target accepts is granted more drafts per
    verification than the one draft its first verification carries.
    """  # noqa: D205
    drafts = 4
    config = deployment(
        checkpoint="qwen3.6",
        speculative_config={"num_draft_tokens": drafts},
    )
    rows = "hlse_spec_verify_rows_total"
    carried = "hlse_spec_verify_draft_tokens_total"
    with deployments.serve(
        config, name="speculation", **crate(repository, "speculation")
    ) as server:
        before = (admin.counter(server, rows), admin.counter(server, carried))
        # A continuation the drafter predicts well: the same line repeated.
        ask(
            server.base_url,
            "Write the line 'the quick brown fox jumps over the lazy dog' "
            "forty times, one per line.",
            512,
        )

        def counted() -> bool:
            return admin.counter(server, rows) > before[0] + 32

        server.wait_until(counted, REPORTED_S, "no verification was reported")
        verified = admin.counter(server, rows) - before[0]
        granted = admin.counter(server, carried) - before[1]

    per_row = granted / verified
    record_property(
        "observed",
        json.dumps(
            {"rows": verified, "draft_tokens": granted, "per_row": per_row}
        ),
    )
    assert 1.0 < per_row <= drafts, per_row


PREEMPTED = "hlse_scheduler_preempted_requests_total"


#: The tokens each request of the reclaim case generates.
OUTPUT_TOKENS = 2048

#: The candidates each response ranks at every position, which the near-tie
#: rule reads.
RANKED: dict[str, Any] = {"logprobs": True, "top_logprobs": 5}


def test_reclaim_gives_up_cached_blocks_before_requests_lowest_priority_first(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """In a KV cache too small for the requests that arrive together, the
    cached blocks of a completed request are given up first and then the
    lowest-priority request; every response agrees with the one it gets
    alone by vLLM's near-tie rule, as a preempted request computes its
    tokens again in other batches.
    """  # noqa: D205
    # A prompt that shares no page with the four below, which are prefixes
    # of one another's records.
    cached = "Recite the records backwards. " + chat.long_prompt(60)
    # Four prompts the cache admits together beside the cached one, whose
    # responds grow past what it holds: their decodes run it short.
    prompts = [
        chat.long_prompt(records) + f" ({index})"
        for index, records in enumerate((20, 20, 20, 20))
    ]
    priorities = [0, 0, 9, 0]
    config = deployment(
        # Room for the cached prompt and the four prompts, not for their
        # responds, and no host tier to keep the blocks a shortage gives up:
        # 1 GiB holds 4096 tokens of Qwen3-32B at 256 KiB each.
        kv_cache_config={"arena_bytes": 1 << 30, "host_tier": False},
    )
    with deployments.serve(
        config, name="reclaim", **crate(repository, "reclaim"), host_gib=None
    ) as server:
        alone = [
            chat.ranked_tokens(
                ask(server.base_url, prompt, OUTPUT_TOKENS, **RANKED)
            )
            for prompt in prompts
        ]
        # The blocks the responses alone left cached are revoked: the cached
        # prompt's are then the only blocks no request holds.
        admin.flush(server)
        ask(server.base_url, cached, 4)
        reread = ask(server.base_url, cached, 4)["usage"][
            "prompt_tokens_details"
        ]
        assert reread["cached_tokens"] > 0, reread

        before = admin.counter(server, PREEMPTED)
        together: dict[int, list[tuple[str, set[str]]]] = {}
        finished: list[int] = []

        def send(index: int) -> None:
            response = ask(
                server.base_url,
                prompts[index],
                OUTPUT_TOKENS,
                priority=priorities[index],
                **RANKED,
            )
            together[index] = chat.ranked_tokens(response)
            finished.append(index)

        threads = [
            threading.Thread(target=send, args=(index,), daemon=True)
            for index in range(len(prompts))
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(chat.COMPLETION_S)
        preempted = admin.counter(server, PREEMPTED) - before
        after = ask(server.base_url, cached, 4)["usage"][
            "prompt_tokens_details"
        ]

    record_property(
        "observed",
        json.dumps(
            {
                "preempted": preempted,
                "finished": finished,
                "cached_before": reread["cached_tokens"],
                "cached_after": after["cached_tokens"],
            }
        ),
    )
    assert after["cached_tokens"] == 0, after
    assert preempted >= 1, preempted
    assert finished[-1] == priorities.index(9), finished
    for index, expected in enumerate(alone):
        chat.assert_logprobs_close(
            expected, together[index], f"prompt {index} under preemption"
        )


#: A schedule that serves requests by arrival, each its pending tokens, but
#: asks one token more than pending of a request of priority -2: an answer
#: the scheduler refuses at every step that lends such a request.
EXCESS_MAIN = """
use std::num::NonZeroU32;

use hlse::decision::{Candidates, Pick};
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{
    Batch, Block, Budget, Group, Schedule, Shortage, Victim,
};

struct Excess;

impl hlse::Checkpointable for Excess {}

impl Schedule for Excess {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        let (picks, groups): (Vec<Pick<'s, Group>>, Vec<Group>) =
            groups.split().into_iter().unzip();
        let mut batches: Vec<Batch<'s>> =
            picks.into_iter().map(Batch::new).collect();
        let (mut tokens, mut left) = (budget.tokens, budget.requests);
        for (pick, request) in requests.split() {
            let pending = request.pending();
            let take = match request.priority() {
                -2 => pending + 1,
                _ => pending.min(tokens),
            };
            let Some(take) = NonZeroU32::new(take) else {
                continue;
            };
            if pending == 0 || take.get() > tokens || left == 0 {
                continue;
            }
            let group = request.group().unwrap_or(0);
            let Some(index) = groups.iter().position(|lent| lent.id() == group)
            else {
                continue;
            };
            batches[index].push(pick, take);
            tokens -= take.get();
            left -= 1;
        }
        batches
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        _shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        let blocks = blocks
            .split()
            .into_iter()
            .map(|(block, _)| Victim::Block(block));
        let running = requests
            .split()
            .into_iter()
            .map(|(request, _)| Victim::Request(request));
        blocks.chain(running).collect()
    }

    fn reject<'s>(
        &mut self,
        _requests: Candidates<'s, Request>,
    ) -> Vec<Pick<'s, Request>> {
        Vec::new()
    }
}

fn main() {
    register::policy::schedule(Excess);
}
"""


#: The prompts of the refused-value case, sent together; the first is asked
#: at priority -2, which the updated schedule over-asks.
REFUSED_PROMPTS = [
    "Count to five.",
    "Name three colors.",
    "Spell the word cat.",
]

#: The scheduler's count of answers the interface refused.
REFUSALS = "hlse_schedule_refusals_total"

#: A refusal as the scheduler states its fault, its tokens, request and
#: pending tokens captured, and the stall that follows.
REFUSED = re.compile(
    r"the schedule faulted .*the schedule returned (\d+) tokens of request "
    r"(\d+), which has (\d+) pending"
)
STALLED = re.compile(
    r"the schedule faulted .*the schedule stalled ready request \d+"
)
TAKEN_OVER = "built-in `arrival` takes over"

#: The escapes of a colored log line.
COLORS = re.compile(r"\x1b\[[0-9;]*m")


def test_a_schedule_whose_answers_are_refused_gives_way_to_the_built_in_one(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """An update to a schedule that asks one token more than a request of
    priority -2 has pending is a program and converges at once. Once such a
    request arrives, every answer that names it is refused and counted, the
    step forms nothing, and the stall the starvation bound then states is
    the package's fault: the built-in schedule the deployment's covered
    serves on, and every request is responded to.
    """  # noqa: D205
    # The deployment starts on the built-in schedule, registered by its
    # module, which the update replaces.
    dependencies = {
        "hlse": {"path": str(repository / "sdk" / "hlse")},
        "schedules": {
            "path": str(packages.package_dir(repository, "schedules"))
        },
    }
    responses: dict[int, str] = {}
    failures: list[str] = []

    with deployments.serve(
        deployment(),
        name="refused",
        dependencies=dependencies,
        main="fn main() {\n    schedules::arrival::register();\n}\n",
    ) as server:
        assert server.package is not None
        (server.package / "src" / "main.rs").write_text(EXCESS_MAIN)
        applied = admin.revision(admin.change(server, {}))
        before = admin.counter(server, REFUSALS)

        def send(index: int) -> None:
            try:
                response = ask(
                    server.base_url,
                    REFUSED_PROMPTS[index],
                    8,
                    priority=-2 if index == 0 else 0,
                )
                responses[index] = chat.content(response)
            except httpx.HTTPError as error:
                failures.append(f"{index}: {error!r}")

        threads = [
            threading.Thread(target=send, args=(index,), daemon=True)
            for index in range(len(REFUSED_PROMPTS))
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(chat.COMPLETION_S)

        def counted() -> bool:
            return admin.counter(server, REFUSALS) > before

        server.wait_until(counted, REPORTED_S, "no refusal was reported")
        refusals = admin.counter(server, REFUSALS) - before
        log = COLORS.sub("", Path(server.log_path).read_text(errors="replace"))

    refused = [match.groups() for match in REFUSED.finditer(log)]
    record_property(
        "observed",
        json.dumps(
            {
                "effect": applied["effect"],
                "refusals": refusals,
                "refused": refused[:4],
                "stalled": len(STALLED.findall(log)),
                "taken_over": log.count(TAKEN_OVER),
                "responded": sorted(responses),
                "failures": failures,
            }
        ),
    )
    # A schedule's edit is host code alone: no trial.
    assert applied["effect"] == "program", applied
    assert not failures, failures
    assert sorted(responses) == list(range(len(REFUSED_PROMPTS))), responses
    # Each refusal names the over-asked request: one token beyond pending.
    assert refusals >= 1, refusals
    assert refused, "no refusal was logged"
    assert all(
        int(tokens) == int(pending) + 1 for tokens, _, pending in refused
    )
    # The stall is the package's fault, and the built-in schedule serves on.
    assert STALLED.search(log), "no stall was logged"
    assert log.count(TAKEN_OVER) == 1, log.count(TAKEN_OVER)


#: The built-in schedule, whose instance traps in a step after its first
#: that holds a running request of priority -3 at sixteen generated tokens.
#: The fresh instance the scheduler serves next computes that step: its
#: count of steps starts over.
TRAP_MAIN = """
use schedules::arrival::Arrival;
use hlse::decision::{Candidates, Pick};
use hlse::register;
use hlse::request::Request;
use hlse::schedule::{
    Batch, Block, Budget, Group, Schedule, Shortage, Victim,
};

#[derive(Default)]
struct Trapping {
    arrival: Arrival,
    picks: u32,
}

impl hlse::Checkpointable for Trapping {}

impl Schedule for Trapping {
    fn pick<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        groups: Candidates<'s, Group>,
        budget: Budget,
    ) -> Vec<Batch<'s>> {
        let marked = requests.iter().any(|request| {
            request.group().is_some()
                && request.priority() == -3
                && request.generated() == 16
        });
        if self.picks > 0 && marked {
            panic!("a step after {} holds the marked request", self.picks);
        }
        self.picks += 1;
        self.arrival.pick(requests, groups, budget)
    }

    fn preempt<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
        blocks: Candidates<'s, Block>,
        shortage: Shortage,
    ) -> Vec<Victim<'s>> {
        self.arrival.preempt(requests, blocks, shortage)
    }

    fn reject<'s>(
        &mut self,
        requests: Candidates<'s, Request>,
    ) -> Vec<Pick<'s, Request>> {
        self.arrival.reject(requests)
    }
}

fn main() {
    register::policy::schedule(Trapping::default());
}
"""

#: The prompts the trap case sends together: the first is the marked one.
TRAP_PROMPTS = (
    "Count from one upwards, one number per line.",
    "Name the planets of the solar system in order from the sun.",
    "Explain in two sentences why the sky is blue.",
    "Write one sentence about the sea.",
)

#: The tokens each response of the trap case generates.
TRAP_OUTPUT_TOKENS = 48

#: The counters of a request's contexts computed again: the positions a
#: resumed request reached and the positions it computed again.
RESUMED = "hlse_request_resumed_tokens_total"
RECOMPUTED = "hlse_request_recomputed_tokens_total"


def test_a_schedule_that_traps_is_served_again_and_its_requests_go_on(
    deployments: Deployments, repository: Path, record_property: Record
) -> None:
    """A schedule whose instance traps while requests run is served again
    in a fresh instance; the requests go on without computing again.

    Each response agrees with the one its prompt gets alone by vLLM's
    near-tie rule, not token for token: served together, the prompts decode
    in batches of another size than alone, whose kernels may order a
    near-tie otherwise, and no engine promises batch invariance.
    """  # noqa: D205
    dependencies = {
        "hlse": {"path": str(repository / "sdk" / "hlse")},
        "schedules": {
            "path": str(packages.package_dir(repository, "schedules"))
        },
    }
    with deployments.serve(
        deployment(),
        name="trap",
        dependencies=dependencies,
        main=TRAP_MAIN,
    ) as server:
        before = {
            name: admin.counter(server, name)
            for name in (PREEMPTED, RESUMED, RECOMPUTED)
        }
        together: dict[int, list[tuple[str, set[str]]]] = {}
        failures: list[str] = []

        def send(index: int) -> None:
            try:
                response = ask(
                    server.base_url,
                    TRAP_PROMPTS[index],
                    TRAP_OUTPUT_TOKENS,
                    priority=-3 if index == 0 else 0,
                    **RANKED,
                )
                together[index] = chat.ranked_tokens(response)
            except httpx.HTTPError as error:
                failures.append(f"{index}: {error!r}")

        threads = [
            threading.Thread(target=send, args=(index,), daemon=True)
            for index in range(len(TRAP_PROMPTS))
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(chat.COMPLETION_S)
        admin.flush(server)
        after = {
            name: admin.counter(server, name) - before[name] for name in before
        }
        log = Path(server.log_path).read_text(errors="replace")

        # The responses each prompt gets alone, marked as none: no step of
        # theirs traps.
        alone = [
            chat.ranked_tokens(
                ask(server.base_url, prompt, TRAP_OUTPUT_TOKENS, **RANKED)
            )
            for prompt in TRAP_PROMPTS
        ]

    record_property(
        "observed",
        json.dumps(
            {
                "faulted": log.count("the schedule faulted"),
                "counters": after,
                "failures": failures,
            }
        ),
    )
    assert not failures, failures
    assert log.count("the schedule faulted") == 1, log.count(
        "the schedule faulted"
    )
    assert after == {PREEMPTED: 0, RESUMED: 0, RECOMPUTED: 0}, after
    for index, expected in enumerate(alone):
        chat.assert_logprobs_close(
            expected, together[index], f"prompt {index} beside the trap"
        )
