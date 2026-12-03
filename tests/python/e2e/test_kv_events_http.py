"""KV events: the schedulers publish their pages as SGLang's publisher does.

Qwen3-30B-A3B serves on one GPU with ``kv_events_config`` naming a wildcard
endpoint, a replay endpoint, a topic and the batches kept for replay. A libzmq
SUB socket dials the scheduler's PUB socket and a DEALER socket its replay
ROUTER socket, as ``sgl-router`` and Dynamo's SGLang adapter do:

- **Published.** A completion's prompt pages reach the subscriber as
  ``BlockStored`` events of the device (``GPU``), in batches under the stated
  topic numbered without gaps, each ``[ts, events, rank]`` in MessagePack: every
  page's hash is the SHA-256 chain of its tokens from its parent's, as SGLang
  hashes it, and its parent is the page before it.
- **Replayed.** A replay request from sequence 0 is answered with the kept
  batches in order, every batch the subscriber received among them under
  its sequence number, then the end marker, at the scheduler's next flush:
  the deployment serves no request meanwhile, so the flush is the one each
  report period closes.

The subscriber dials with libzmq's defaults and the case completes once its
handshake succeeded, which needs no event: the publisher greets a subscriber
at each flush, at least once a report period.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any

import msgpack
import pytest
import zmq
from evoserve_testing import chat, packages
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments, free_port
from zmq.utils.monitor import recv_monitor_message

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
]

#: The deployment's served model name.
NAME = "qwen3-kv-events"

#: The tokens of one KV page, ``kv_cache_config.block_size``.
BLOCK_SIZE = 16

#: The topic the batches are published under.
TOPIC = b"kv"

#: The batches each publisher keeps for replay.
BUFFER_STEPS = 64

#: The prompt the case completes: ten records of about 19 tokens, several
#: full pages.
PROMPT = chat.long_prompt(10)

#: The full pages the prompt fills at least.
PAGES = 8

#: How long a batch may take to reach the subscriber, in milliseconds.
RECEIVED_MS = 60_000

#: The replay's end marker: the largest sequence number.
END = 2**64 - 1

MAIN = """
fn main() {
    qwen3::register();
}
"""


def chain(parent: bytes | None, tokens: list[int]) -> bytes:
    """The SHA-256 digest of a page after the page of digest `parent`."""
    hasher = hashlib.sha256()
    if parent is not None:
        hasher.update(parent)
    for token in tokens:
        hasher.update(struct.pack("<I", token))
    return hasher.digest()


def block_hash(digest: bytes) -> int:
    """SGLang's block hash of `digest`: its first eight bytes, signed."""
    return struct.unpack("<q", digest[:8])[0]


def received(socket: zmq.Socket, timeout_ms: int) -> list[bytes] | None:
    """The next message `socket` receives within `timeout_ms`, or none."""
    if socket.poll(timeout_ms) == 0:
        return None
    return socket.recv_multipart()


def subscriber(
    context: zmq.Context, endpoint: str, timeout_ms: int
) -> zmq.Socket:
    """A SUB socket of :data:`TOPIC` dialing `endpoint` with libzmq's
    defaults, once its handshake with the publisher succeeded within
    `timeout_ms`: a batch published from then on reaches it.
    """  # noqa: D205
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, TOPIC)
    monitor = socket.get_monitor_socket(zmq.EVENT_HANDSHAKE_SUCCEEDED)
    try:
        socket.connect(endpoint)
        assert monitor.poll(timeout_ms), "the publisher greeted no subscriber"
        assert (
            recv_monitor_message(monitor)["event"]
            == zmq.EVENT_HANDSHAKE_SUCCEEDED
        )
    finally:
        socket.disable_monitor()
        monitor.close(linger=0)
    return socket


def test_the_scheduler_publishes_and_replays_its_pages_as_sglang_does(
    deployments: Deployments, repository: Path
) -> None:
    """A completion's pages are published as SGLang's ``BlockStored``
    batches and replayed on request.
    """  # noqa: D205
    publish, replay = free_port(), free_port()
    config = {
        "model": CHECKPOINTS["qwen3"].model,
        "served_model_name": NAME,
        "max_model_len": 4096,
        "kv_cache_config": {"block_size": BLOCK_SIZE},
        "kv_events_config": {
            "endpoint": f"tcp://*:{publish}",
            "replay_endpoint": f"tcp://*:{replay}",
            "topic": TOPIC.decode(),
            "buffer_steps": BUFFER_STEPS,
        },
    }
    context = zmq.Context()
    try:
        with deployments.serve(
            config,
            name="kv-events",
            dependencies={
                "evoserve": {"path": str(repository / "sdk" / "evoserve")},
                "qwen3": {
                    "path": str(packages.package_dir(repository, "qwen3"))
                },
            },
            main=MAIN,
        ) as server:
            sub = subscriber(
                context,
                f"tcp://127.0.0.1:{publish}",
                round(server.scaled(RECEIVED_MS)),
            )
            chat.complete(
                server.base_url,
                chat.body(NAME, PROMPT, 8, temperature=0),
            )

            # Every batch of the completion's steps, until none arrives for
            # a while: the first within the bound.
            batches: list[list[bytes]] = []
            message = received(sub, round(server.scaled(RECEIVED_MS)))
            while message is not None:
                batches.append(message)
                message = received(sub, 2_000)
            assert batches, "the subscriber received no batch"

            # The batches are numbered on from those the publisher sent
            # before the subscriber joined, if any.
            first = struct.unpack(">Q", batches[0][1])[0]
            stored: list[dict[str, Any]] = []
            for index, (topic, number, payload) in enumerate(batches):
                assert topic == TOPIC
                assert struct.unpack(">Q", number)[0] == first + index
                stamp, events, rank = msgpack.unpackb(payload)
                assert isinstance(stamp, float) and rank == 0
                stored += [e for e in events if e["type"] == "BlockStored"]
            assert stored, batches

            # Each stored page chains from the one before it, as SGLang
            # hashes pages, from a first page with no parent.
            digests: dict[int, bytes] = {}
            for event in stored:
                assert event["medium"] == "GPU", event
                assert event["block_size"] == BLOCK_SIZE, event
                assert len(event["token_ids"]) == BLOCK_SIZE, event
                (hash_,) = event["block_hashes"]
                parent = event["parent_block_hash"]
                before = None if parent is None else digests[parent]
                digest = chain(before, event["token_ids"])
                assert block_hash(digest) == hash_, event
                digests[hash_] = digest
            assert stored[0]["parent_block_hash"] is None
            assert len(stored) >= PAGES, stored

            # A replay request from 0 is answered with the kept batches, those
            # the subscriber received among them, at the scheduler's next
            # flush, then the end marker.
            dealer = context.socket(zmq.DEALER)
            dealer.connect(f"tcp://127.0.0.1:{replay}")
            dealer.send_multipart([b"", struct.pack(">Q", 0)])
            replayed: list[tuple[int, bytes]] = []
            while True:
                answer = received(dealer, round(server.scaled(RECEIVED_MS)))
                assert answer is not None, f"replay ended after {replayed}"
                empty, number, payload = answer
                assert empty == b""
                sequence = struct.unpack(">Q", number)[0]
                if sequence == END:
                    assert payload == b""
                    break
                replayed.append((sequence, payload))
            numbers = [sequence for sequence, _ in replayed]
            assert numbers == list(range(numbers[0], numbers[0] + len(numbers)))
            assert numbers[0] <= first, numbers
            assert replayed[first - numbers[0] :][: len(batches)] == [
                (first + index, payload)
                for index, (_, _, payload) in enumerate(batches)
            ]
    finally:
        context.destroy(linger=0)
