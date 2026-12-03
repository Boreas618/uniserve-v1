"""The deployment as a worker of NVIDIA Dynamo, against Dynamo's own services.

Qwen3-30B-A3B serves as a deployment crate whose ``main`` registers the model
package ``packages/models/qwen3`` and calls ``dynamo::register_with``: its
controller registers the deployment in Dynamo's discovery through a real etcd
(``--etcd``) and applies the decisions of Dynamo's planner, which the case
publishes through Dynamo's own virtual connector, and Dynamo's frontend
(``python -m dynamo.frontend`` of ``--dynamo-python``) discovers it. Without
either option the cases are skipped.

- **Serving.** A chat completion through the frontend, whole and streamed,
  is computed by the worker: the frontend sends it on the worker's request
  plane, which acknowledges the frame there, and the worker dials the
  frontend's response server (pinned, and listed in the worker's egress) and
  streams the response over that connection.
- **Registration.** The worker's instance (``v1/instances/<ns>/backend/
  generate/<id>``, its request plane at the deployment's listener) and its
  model card (``v1/mdc/...``, with the checkpoint's files and their BLAKE3
  checksums) are held by one etcd lease whose id is the instance id, and the
  frontend lists the served model.
- **Keep-alive.** The lease outlives its time to live several times over.
- **Planner.** A decision that asks for the replicas the deployment serves is
  acknowledged (``scaled_decision_id``); on two GPUs, a decision for two
  decode workers becomes the deployment's ``data_parallel_size`` through an
  update and is acknowledged once it serves; the worker's lease holds
  throughout the update's preparation, and its card then states two ranks.
- **Cancellation.** A client that closes a streamed completion midway
  cancels it in the worker: the frontend sends ``kill`` or ``stop`` on the
  response connection, and the request ends as aborted and holds nothing.
- **Retirement.** As the deployment stops, the worker deletes its instance
  and then revokes its lease, which removes its card: discovery forgets it at
  once, not when its lease would have lapsed.
- **Event plane.** A worker that states an event port registers its rank's
  event channels (``kv-events``, ``kv_metrics``) and its KV event source
  under its lease, and Dynamo's own KV router (``KvRouter`` of
  ``--dynamo-python``), having routed a token request to it, scores the
  worker by the request's blocks its events stated stored on the device.

Each case registers in a namespace of its own, so cases that share the etcd
read none of each other's records.
"""

from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import time
import urllib.request
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import blake3
import pytest
from evoserve_testing import admin, packages
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments, free_port
from evoserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
]

#: The deployment's served model name.
NAME = "qwen3-dynamo"

#: The worker's lease's time to live, in seconds: short, so that the case
#: sees it renewed several times over and sees a retirement come well before
#: the lease would lapse.
LEASE_TTL_S = 15

#: The tokens of one KV page the card states (``kv_cache_config.block_size``).
BLOCK_SIZE = 64

#: How long Dynamo's frontend may take to list a registered model, in
#: seconds: it fetches and verifies the card's files first.
DISCOVERED_S = 120

#: The question the chat cases ask through Dynamo's frontend, and the
#: tokens its answer may take: Qwen3 reasons briefly before it answers (about
#: 120 tokens greedy), so the bound leaves it room to end its answer.
QUESTION = "What is the capital of France? Answer with one word."
MAX_TOKENS = 512

#: How long one chat completion through the frontend may take, in seconds.
ANSWERED_S = 120

#: The question the cancellation case asks: an answer far longer than the
#: chunks its client reads before it goes away.
LONG_QUESTION = (
    "Write a detailed essay of two thousand words on the history of Paris."
)
LONG_TOKENS = 4000
READ_CHUNKS = 8

#: How long a planner decision that changes the replicas may take to be
#: acknowledged, in seconds: an update that loads the model on the new
#: replica's GPU.
SCALED_S = 1200

#: The card's checked files, as Dynamo's ``ModelDeploymentCard`` names them:
#: each field, its file type and the checkpoint's file.
CARD_FILES = (
    ("model_info", "hf_config_json", "config.json"),
    ("tokenizer", "hf_tokenizer_json", "tokenizer.json"),
    ("prompt_formatter", "hf_tokenizer_config_json", "tokenizer_config.json"),
    ("gen_config", "hf_generation_config_json", "generation_config.json"),
)

#: The deployment's ``main``: the model package and the Dynamo worker, whose
#: settings the case formats in.
MAIN = """
const FILES: &str = r#"{files}"#;

fn main() {
    qwen3::register();
    let mut settings =
        dynamo::Settings::new("{etcd}", "{address}", {block_size});
    settings.namespace = "{namespace}".to_owned();
    settings.served_model_name = Some("{name}".to_owned());
    settings.lease_ttl = evoserve::time::Duration::from_secs({ttl});
    settings.files = serde_json::from_str(FILES).expect("a JSON object");
    settings.events = {events};
    dynamo::register_with(settings);
}
"""

#: Publishes planner decisions through Dynamo's virtual connector, as
#: Dynamo's planner does, and waits for each to be acknowledged: argv is the
#: namespace, the decode workers of each decision (comma-separated) and the
#: seconds each may take. Prints one JSON line a decision. The decisions'
#: keys are held by the connector's runtime, so it runs until the last is
#: acknowledged or its wait ends.
PLANNER = """
import asyncio, json, sys, time
from dynamo._core import DistributedRuntime, VirtualConnectorCoordinator

async def main(namespace, decodes, wait_s):
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "etcd", "tcp", event_plane="zmq"
    )
    try:
        planner = VirtualConnectorCoordinator(runtime, namespace, 1, wait_s, 5)
        await planner.async_init()
        for decode in decodes:
            await planner.update_scaling_decision(None, decode)
            decision = planner.read_state()
            ended = time.monotonic() + wait_s
            acknowledged = await planner.is_scaling_ready()
            while not acknowledged and time.monotonic() < ended:
                await asyncio.sleep(1)
                acknowledged = await planner.is_scaling_ready()
            print(json.dumps({
                "decision_id": decision.decision_id,
                "num_decode_workers": decision.num_decode_workers,
                "acknowledged": acknowledged,
            }), flush=True)
    finally:
        runtime.shutdown()

asyncio.run(main(
    sys.argv[1], [int(n) for n in sys.argv[2].split(",")], int(sys.argv[3])
))
"""

#: Routes one token request through Dynamo's KV router and waits for the
#: router to score a worker by the request's blocks: argv is the namespace,
#: the block size, the model's name, the request's tokens (comma-separated)
#: and the seconds the scoring may take. Prints the router's overlap scores
#: before and after the request as one JSON line.
ROUTER = """
import asyncio, json, sys, time
from dynamo._core import DistributedRuntime, KvRouter, KvRouterConfig

async def main(namespace, block_size, model, tokens, wait_s, joined_s):
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "etcd", "tcp", event_plane="zmq"
    )
    try:
        endpoint = runtime.endpoint(f"{namespace}.backend.generate")
        router = KvRouter(endpoint, block_size, KvRouterConfig())
        before = await router.get_overlap_scores(tokens)
        # The router's subscriber is admitted at the worker's next flush, at
        # most a report period (1 s) after it dials; ZMQ delivers a
        # subscriber only what is published after it joined.
        await asyncio.sleep(joined_s)
        stream = await router.generate(
            tokens,
            model,
            stop_conditions={"max_tokens": 2},
            sampling_options={"temperature": 0.0},
        )
        async for _ in stream:
            pass
        ended = time.monotonic() + wait_s
        after = await router.get_overlap_scores(tokens)
        while (
            not any(w["device_blocks"] for w in after["workers"])
            and time.monotonic() < ended
        ):
            await asyncio.sleep(0.5)
            after = await router.get_overlap_scores(tokens)
        print(json.dumps({"before": before, "after": after}), flush=True)
    finally:
        runtime.shutdown()

asyncio.run(main(
    sys.argv[1], int(sys.argv[2]), sys.argv[3],
    [int(t) for t in sys.argv[4].split(",")], float(sys.argv[5]),
    float(sys.argv[6]),
))
"""

#: The full KV pages of the token request the event-plane case routes, and
#: the request's tokens: those pages and a partial one.
ROUTED_PAGES = 4
ROUTED_TOKENS = list(range(1000, 1000 + ROUTED_PAGES * BLOCK_SIZE + 5))

#: How long the router may take to score the worker once the request ended,
#: in seconds.
SCORED_S = 60

#: How long the router waits for its subscriber to join the worker's KV
#: events publisher before it routes, in seconds: two report periods.
JOINED_S = 2


class Etcd:
    """etcd's v3 JSON gateway at ``host:port``: keys and values cross it in
    base64, 64-bit integers as decimal strings.
    """  # noqa: D205

    def __init__(self, endpoint: str) -> None:
        self.url = f"http://{endpoint}"

    def call(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """The gateway's answer to `body` at `path`."""
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read())

    def range(self, prefix: str) -> dict[str, tuple[Any, int]]:
        """Every key under `prefix`, with its value read as JSON and the
        lease that holds it (0 for none).
        """  # noqa: D205
        end = prefix[:-1] + chr(ord(prefix[-1]) + 1)
        answer = self.call(
            "/v3/kv/range",
            {"key": encode(prefix), "range_end": encode(end)},
        )
        return {
            decode(pair["key"]): (
                json.loads(decode(pair.get("value", ""))),
                int(pair.get("lease", 0)),
            )
            for pair in answer.get("kvs", [])
        }

    def revision(self) -> int:
        """The store's revision now."""
        answer = self.call("/v3/kv/range", {"key": encode("\0")})
        return int(answer["header"]["revision"])

    def remaining_s(self, lease: int) -> int:
        """The seconds lease `lease` has left; -1 once it is gone."""
        answer = self.call("/v3/lease/timetolive", {"ID": str(lease)})
        return int(answer["TTL"])

    def deletions(self, prefix: str, since: int) -> list[tuple[int, str]]:
        """The deletions of keys under `prefix` after revision `since`, as
        ``(revision, key)``, in the order etcd applied them.
        """  # noqa: D205
        end = prefix[:-1] + chr(ord(prefix[-1]) + 1)
        create = {
            "create_request": {
                "key": encode(prefix),
                "range_end": encode(end),
                "start_revision": str(since + 1),
            }
        }
        request = urllib.request.Request(
            self.url + "/v3/watch",
            data=json.dumps(create).encode(),
            headers={"content-type": "application/json"},
        )
        # The watch streams one JSON object a batch and never ends: the
        # history up to now arrives in the first batches.
        deleted: list[tuple[int, str]] = []
        with urllib.request.urlopen(request, timeout=10) as stream:
            try:
                for line in stream:
                    result = json.loads(line)["result"]
                    for event in result.get("events", []):
                        if event.get("type") == "DELETE":
                            kv = event["kv"]
                            deleted.append(
                                (int(kv["mod_revision"]), decode(kv["key"]))
                            )
                    if not result.get("created") and deleted:
                        break
            except TimeoutError:
                pass
        return deleted


def encode(text: str) -> str:
    """`text` in base64, as the gateway carries bytes."""
    return base64.b64encode(text.encode()).decode()


def decode(text: str) -> str:
    """The text of the gateway's base64 `text`."""
    return base64.b64decode(text).decode()


def card_files() -> dict[str, Any]:
    """The card's checked files (:data:`CARD_FILES`): each the checkpoint's
    file by its path, with its BLAKE3 checksum and size, which Dynamo's
    frontend verifies before it reads the file.
    """  # noqa: D205
    files: dict[str, Any] = {}
    for field, kind, name in CARD_FILES:
        path = CHECKPOINTS["qwen3"].file(name).resolve()
        content = path.read_bytes()
        files[field] = {
            kind: {
                "path": str(path),
                "checksum": f"blake3:{blake3.blake3(content).hexdigest()}",
                "size": len(content),
            }
        }
    return files


@contextmanager
def frontend(
    dynamo_python: Path,
    etcd: str,
    namespace: str,
    log: Path,
    responses: str,
) -> Iterator[str]:
    """Dynamo's frontend over `etcd`, discovering the models of
    `namespace`, until the block ends; its HTTP base URL. Its TCP response
    server, which workers dial back with each response stream, listens at
    `responses` (``host:port``), which the worker's egress lists.
    """  # noqa: D205
    port = free_port()
    host, _, response_port = responses.rpartition(":")
    environment = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ["HOME"],
        "ETCD_ENDPOINTS": f"http://{etcd}",
        "DYN_DISCOVERY_BACKEND": "etcd",
        "DYN_REQUEST_PLANE": "tcp",
        "DYN_TCP_RESPONSE_STREAM_HOST": host,
        "DYN_TCP_RESPONSE_STREAM_PORT": response_port,
    }
    with log.open("wb") as output:
        process = subprocess.Popen(
            [
                str(dynamo_python),
                "-m",
                "dynamo.frontend",
                "--http-host",
                "127.0.0.1",
                "--http-port",
                str(port),
                "--namespace",
                namespace,
            ],
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def chat(base_url: str, stream: bool) -> tuple[str, str | None]:
    """The text and finish reason of a chat completion through the
    frontend at `base_url` of :data:`QUESTION`, greedy, streamed or not.
    """  # noqa: D205
    body = {
        "model": NAME,
        "messages": [{"role": "user", "content": QUESTION}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "stream": stream,
    }
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=ANSWERED_S) as response:
        if not stream:
            choice = json.loads(response.read())["choices"][0]
            message = choice["message"]
            text = (message.get("reasoning_content") or "") + (
                message.get("content") or ""
            )
            return text, choice["finish_reason"]
        text, reason = "", None
        for line in response:
            data = line.decode().strip().removeprefix("data:").strip()
            if not data or data == "[DONE]":
                continue
            for choice in json.loads(data).get("choices", []):
                delta = choice.get("delta", {})
                text += (delta.get("reasoning_content") or "") + (
                    delta.get("content") or ""
                )
                reason = choice.get("finish_reason") or reason
        return text, reason


def listed(base_url: str) -> list[str]:
    """The models a frontend lists; none while it does not answer."""
    try:
        with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5) as r:
            return [model["id"] for model in json.loads(r.read())["data"]]
    except OSError:
        return []


def plan(
    dynamo_python: Path,
    etcd: str,
    namespace: str,
    decodes: list[int],
    wait_s: float,
) -> list[dict[str, Any]]:
    """Each decision of `decodes` decode workers as Dynamo's planner
    publishes it (:data:`PLANNER`), and whether it was acknowledged within
    `wait_s` seconds.
    """  # noqa: D205
    environment = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ["HOME"],
        "ETCD_ENDPOINTS": f"http://{etcd}",
        "DYN_DISCOVERY_BACKEND": "etcd",
    }
    ran = subprocess.run(
        [
            str(dynamo_python),
            "-c",
            PLANNER,
            namespace,
            ",".join(str(decode) for decode in decodes),
            str(round(wait_s)),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=wait_s * len(decodes) + 120,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr[-4000:]
    return [json.loads(line) for line in ran.stdout.splitlines() if line]


@contextmanager
def worker(
    deployments: Deployments,
    repository: Path,
    etcd: str,
    namespace: str,
    responses: str | None = None,
    events: int | None = None,
) -> Iterator[tuple[Server, str]]:
    """The deployment registered as a Dynamo worker in `namespace` of
    `etcd`, until the block ends, and the address frontends reach its request
    plane at: its client listener, at a port the case chooses, since the
    address is part of its ``main``. Its egress lists `etcd` and, when given,
    `responses`, the frontend's response server it dials each response
    stream to. With `events`, the worker publishes its event plane at that
    port, and the deployment states ``kv_events_config.endpoint`` (an SGLang
    publisher at a port of its own), so that its scheduler states its pages.
    """  # noqa: D205
    port = free_port()
    address = f"127.0.0.1:{port}"
    main = (
        MAIN.replace("{files}", json.dumps(card_files()))
        .replace("{etcd}", etcd)
        .replace("{address}", address)
        .replace("{block_size}", str(BLOCK_SIZE))
        .replace("{namespace}", namespace)
        .replace("{name}", NAME)
        .replace("{ttl}", str(LEASE_TTL_S))
        .replace("{events}", "None" if events is None else f"Some({events})")
    )
    config = {
        "model": CHECKPOINTS["qwen3"].model,
        "served_model_name": NAME,
        "max_model_len": 4096,
        "admin_config": {"host": "127.0.0.1", "port": port},
        "server_config": {
            "egress": [etcd, *([responses] if responses else [])]
        },
        "kv_cache_config": {"block_size": BLOCK_SIZE},
    }
    if events is not None:
        config["kv_events_config"] = {"endpoint": f"tcp://*:{free_port()}"}
    with deployments.serve(
        config,
        name="dynamo",
        dependencies={
            "evoserve": {"path": str(repository / "sdk" / "evoserve")},
            "qwen3": {"path": str(packages.package_dir(repository, "qwen3"))},
            "dynamo": {"path": str(packages.package_dir(repository, "dynamo"))},
            "serde_json": "1",
        },
        main=main,
    ) as server:
        yield server, address


def registered(
    etcd: Etcd, namespace: str
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """The one instance and the one card registered in `namespace`, and
    the lease that holds them both.
    """  # noqa: D205
    instances = etcd.range(f"v1/instances/{namespace}/")
    cards = etcd.range(f"v1/mdc/{namespace}/")
    assert len(instances) == 1, instances
    assert len(cards) == 1, cards
    ((instance, instance_lease),) = instances.values()
    ((card, card_lease),) = cards.values()
    assert instance_lease == card_lease != 0, (instance_lease, card_lease)
    return instance, card, instance_lease


def test_the_worker_registers_stays_registered_and_leaves_discovery(
    deployments: Deployments,
    repository: Path,
    etcd: str,
    dynamo_python: Path,
    tmp_path: Path,
) -> None:
    """The deployment registers its instance and card under one lease, the
    frontend lists it, the lease outlives its time to live, a planner
    decision for the replicas it serves is acknowledged, and as it stops it
    leaves discovery before its lease would lapse.
    """  # noqa: D205
    namespace = f"dynamo-{uuid.uuid4().hex[:8]}"
    store = Etcd(etcd)
    log = tmp_path / "frontend.log"
    responses = f"127.0.0.1:{free_port()}"
    with (
        frontend(dynamo_python, etcd, namespace, log, responses) as url,
        worker(deployments, repository, etcd, namespace, responses) as (
            server,
            address,
        ),
    ):
        server.wait_until(
            lambda: store.range(f"v1/instances/{namespace}/"),
            30,
            "the worker registered no instance",
        )
        instance, card, lease = registered(store, namespace)
        ident = instance["instance_id"]
        assert ident == lease
        assert instance["transport"] == {
            "tcp": f"{address}/{ident:x}/{namespace}/backend/generate"
        }
        assert instance["request_plane_codec"] == "json"
        stated = card["card_json"]
        assert stated["display_name"] == NAME
        assert stated["kv_cache_block_size"] == BLOCK_SIZE
        assert stated["context_length"] == 4096
        assert stated["worker_type"] == "aggregated"
        assert stated["runtime_config"]["data_parallel_size"] == 1
        assert stated["tokenizer"] == card_files()["tokenizer"]

        # Dynamo's frontend verifies the card's files and lists the model.
        server.wait_until(
            lambda: NAME in listed(url),
            DISCOVERED_S,
            f"the frontend did not list {NAME}",
        )

        # A chat completion through the frontend is computed by the worker
        # and its response stream returns over the connection the worker
        # dials back, whole and streamed alike: the same greedy answer,
        # which names the capital and ends with the model's end of turn.
        whole, whole_reason = chat(url, stream=False)
        streamed, streamed_reason = chat(url, stream=True)
        assert "Paris" in whole, whole
        assert streamed == whole, (streamed, whole)
        assert whole_reason == streamed_reason == "stop", (
            whole_reason,
            streamed_reason,
        )

        # The lease is renewed past its time to live, several times over.
        time.sleep(server.scaled(3 * LEASE_TTL_S))
        assert registered(store, namespace)[2] == lease
        assert store.remaining_s(lease) > 0

        # A decision for the replicas the deployment serves is acknowledged
        # as it stands.
        wait_s = server.scaled(60)
        (decision,) = plan(dynamo_python, etcd, namespace, [1], wait_s)
        assert decision["acknowledged"], decision
        assert admin.current(server).config.get("data_parallel_size", 1) == 1

        before_stop = store.revision()
        stopped_at = time.monotonic()
        server.stop()
        stopped_s = time.monotonic() - stopped_at

    # The worker deleted its instance, then revoked its lease, which deleted
    # its card at a later revision; it was gone before the lease could lapse.
    deleted = store.deletions("v1/", before_stop)
    keys = [key for _, key in deleted]
    instance_key = f"v1/instances/{namespace}/backend/generate/{ident:x}"
    card_key = f"v1/mdc/{namespace}/backend/generate/{ident:x}"
    assert instance_key in keys and card_key in keys, deleted
    revisions = {key: revision for revision, key in deleted}
    assert revisions[instance_key] < revisions[card_key], deleted
    assert store.remaining_s(lease) == -1
    assert stopped_s < LEASE_TTL_S, stopped_s


def in_flight(server: Server) -> float:
    """The requests in flight on the deployment's replicas, as the leader
    last sampled them.
    """  # noqa: D205
    return sum(
        sample.value
        for sample in admin.gauge(
            server, "evoserve_requests_in_flight", sampled=True
        )
    )


def test_a_client_that_goes_away_cancels_its_request_in_the_worker(
    deployments: Deployments,
    repository: Path,
    etcd: str,
    dynamo_python: Path,
    tmp_path: Path,
) -> None:
    """A client that closes a streamed chat completion through the frontend
    midway cancels the request in the worker: the frontend sends its
    cancellation on the response connection, the request ends there as
    aborted, holds nothing in the deployment any more, and the worker serves
    the next request.
    """  # noqa: D205
    namespace = f"dynamo-{uuid.uuid4().hex[:8]}"
    responses = f"127.0.0.1:{free_port()}"
    log = tmp_path / "frontend.log"
    with (
        frontend(dynamo_python, etcd, namespace, log, responses) as url,
        worker(deployments, repository, etcd, namespace, responses) as (
            server,
            _,
        ),
    ):
        server.wait_until(
            lambda: NAME in listed(url),
            DISCOVERED_S,
            f"the frontend did not list {NAME}",
        )
        assert (
            admin.counter(
                server, "evoserve_requests_total", finish_reason="abort"
            )
            == 0
        )

        # A long answer, streamed: the client reads its first chunks, then
        # goes away while the worker still generates.
        body = {
            "model": NAME,
            "messages": [{"role": "user", "content": LONG_QUESTION}],
            "max_tokens": LONG_TOKENS,
            "temperature": 0,
            "stream": True,
        }
        request = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        response = urllib.request.urlopen(request, timeout=ANSWERED_S)
        chunks = 0
        for line in response:
            if line.startswith(b"data:"):
                chunks += 1
            if chunks == READ_CHUNKS:
                break
        response.close()
        assert chunks == READ_CHUNKS

        # The worker ends the request as aborted, long before its bound, and
        # holds nothing of it.
        server.wait_until(
            lambda: (
                admin.counter(
                    server, "evoserve_requests_total", finish_reason="abort"
                )
                == 1
            ),
            server.scaled(30),
            "the worker did not end the request as aborted",
        )
        server.wait_until(
            lambda: in_flight(server) == 0,
            server.scaled(30),
            "the cancelled request is still in flight",
        )
        assert (
            admin.counter(
                server, "evoserve_requests_total", finish_reason="length"
            )
            == 0
        )

        # The worker serves the next request whole.
        whole, reason = chat(url, stream=False)
        assert "Paris" in whole, whole
        assert reason == "stop", reason


@pytest.mark.gpus(2)
def test_a_planner_decision_becomes_the_deployments_replicas(
    deployments: Deployments,
    repository: Path,
    etcd: str,
    dynamo_python: Path,
) -> None:
    """A decision of Dynamo's planner for two decode workers updates the
    deployment of one replica to two (``data_parallel_size``), and is
    acknowledged once the two serve.
    """  # noqa: D205
    namespace = f"dynamo-{uuid.uuid4().hex[:8]}"
    store = Etcd(etcd)
    with worker(deployments, repository, etcd, namespace) as (server, _):
        server.wait_until(
            lambda: store.range(f"v1/instances/{namespace}/"),
            30,
            "the worker registered no instance",
        )
        _, _, lease = registered(store, namespace)

        # The update prepares the second replica for minutes: the worker
        # keeps its registration throughout, under the one lease.
        held: list[int | None] = []
        with ThreadPoolExecutor(max_workers=1) as planner:
            planned = planner.submit(
                plan,
                dynamo_python,
                etcd,
                namespace,
                [2],
                server.scaled(SCALED_S),
            )
            while not planned.done():
                instances = store.range(f"v1/instances/{namespace}/")
                held.append(
                    next(iter(instances.values()))[1] if instances else None
                )
                time.sleep(1)
            (decision,) = planned.result()
        assert decision["acknowledged"], decision
        assert set(held) == {lease}, sorted(set(held), key=str)

        current = admin.current(server)
        assert current.config["data_parallel_size"] == 2, current
        # The card states the two ranks the deployment serves now, under the
        # same lease.
        server.wait_until(
            lambda: (
                registered(store, namespace)[1]["card_json"]["runtime_config"][
                    "data_parallel_size"
                ]
                == 2
            ),
            server.scaled(30),
            "the card did not state the two ranks",
        )
        assert registered(store, namespace)[2] == lease


def test_dynamos_kv_router_scores_the_worker_by_its_kv_events(
    deployments: Deployments,
    repository: Path,
    etcd: str,
    dynamo_python: Path,
) -> None:
    """The worker registers its rank's event channels and KV event source
    under its lease, and Dynamo's KV router, having routed a token request to
    it, scores it by the request's full pages, which its events stated
    stored on the device.
    """  # noqa: D205
    namespace = f"dynamo-{uuid.uuid4().hex[:8]}"
    store = Etcd(etcd)
    events = free_port()
    # The router's TCP response server, which the worker dials back with the
    # routed request's response stream: pinned, and listed in its egress.
    responses = f"127.0.0.1:{free_port()}"
    response_host, _, response_port = responses.rpartition(":")
    with worker(
        deployments, repository, etcd, namespace, responses, events=events
    ) as (
        server,
        _,
    ):
        # The scheduler flushes at its first pass, so the records stand
        # before any request.
        def channels() -> dict[str, tuple[Any, int]]:
            return store.range(
                f"v1/event_channels/namespace/{namespace}/component/backend/"
            )

        server.wait_until(
            lambda: len(channels()) == 2,
            server.scaled(60),
            "the worker registered no event channels",
        )
        _, _, lease = registered(store, namespace)
        published = {
            record["topic"]: (record, held)
            for record, held in channels().values()
        }
        assert set(published) == {"kv-events", "kv_metrics"}, published
        for record, held in published.values():
            assert held == lease, (record, held)
            assert record["type"] == "EventChannel"
            assert record["transport"] == {
                "kind": "Zmq",
                "config": {"endpoint": f"tcp://127.0.0.1:{events}"},
            }
        sources = store.range(
            f"v1/event_sources/namespace/{namespace}/component/backend/"
        )
        ((source, held),) = sources.values()
        assert held == lease
        publisher = published["kv-events"][0]["instance_id"]
        assert source["publisher_id"] == publisher
        assert source["metadata"]["worker"] == {
            "worker_id": lease,
            "dp_rank": 0,
        }
        assert source["metadata"]["publisher_id"] == publisher

        wait_s = server.scaled(SCORED_S)
        ran = subprocess.run(
            [
                str(dynamo_python),
                "-c",
                ROUTER,
                namespace,
                str(BLOCK_SIZE),
                NAME,
                ",".join(str(token) for token in ROUTED_TOKENS),
                str(wait_s),
                str(server.scaled(JOINED_S)),
            ],
            env={
                "PATH": os.environ["PATH"],
                "HOME": os.environ["HOME"],
                "ETCD_ENDPOINTS": f"http://{etcd}",
                "DYN_DISCOVERY_BACKEND": "etcd",
                "DYN_REQUEST_PLANE": "tcp",
                "DYN_TCP_RESPONSE_STREAM_HOST": response_host,
                "DYN_TCP_RESPONSE_STREAM_PORT": response_port,
            },
            capture_output=True,
            text=True,
            timeout=wait_s + 180,
            check=False,
        )
        assert ran.returncode == 0, ran.stderr[-4000:]
        (line,) = [line for line in ran.stdout.splitlines() if line]
        scores = json.loads(line)

    # Before the request the router held no block of it; after it, the
    # worker's rank holds its full pages on the device.
    assert not any(w["device_blocks"] for w in scores["before"]["workers"]), (
        scores
    )
    scored = [
        (w["worker_id"], w["dp_rank"], w["device_blocks"])
        for w in scores["after"]["workers"]
        if w["device_blocks"]
    ]
    assert scored == [(lease, 0, ROUTED_PAGES)], scores
