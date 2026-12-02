"""KV events: the schedulers publish their pages as SGLang's publisher does.

Qwen3-30B-A3B serves on one GPU with ``kv_events_config`` naming a wildcard
endpoint, a replay endpoint, a topic and the batches kept for replay. A libzmq
SUB socket dials the scheduler's PUB socket and a DEALER socket its replay
ROUTER socket, as ``sgl-router`` and Dynamo's SGLang adapter do:

- **Published.** A completion's prompt pages reach the subscriber as
  ``BlockStored`` events of the device (``GPU``), in batches under the stated
  topic numbered from 0, each ``[ts, events, rank]`` in MessagePack: every
  page's hash is the SHA-256 chain of its tokens from its parent's, as SGLang
  hashes it, and its parent is the page before it.
- **Replayed.** A replay request from sequence 0 is answered with every
  batch the subscriber received, under their sequence numbers, then the end
  marker; the answer comes at the scheduler's next pass that states events.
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

#: The prompts the case completes: long enough for several full pages each.
PROMPTS = [
    "Describe, in a paragraph, how a lighthouse keeper spends a winter night "
    "on a remote island, from dusk until the first ferry arrives.",
    "List the planets of the solar system in order from the sun, with one "
    "fact about each, and say which of them have rings.",
]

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


def subscriber(context: zmq.Context, endpoint: str) -> zmq.Socket:
    """A SUB socket of :data:`TOPIC` dialing `endpoint`; it waits for its
    peer's greeting however long the deployment takes to send it.
    """  # noqa: D205
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.HANDSHAKE_IVL, 0)
    socket.setsockopt(zmq.SUBSCRIBE, TOPIC)
    socket.connect(endpoint)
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
            sub = subscriber(context, f"tcp://127.0.0.1:{publish}")
            chat.complete(
                server.base_url,
                chat.body(NAME, PROMPTS[0], 8, temperature=0),
            )

            # Every batch of the completion's steps, until none arrives for
            # a while: the first within the bound.
            batches: list[list[bytes]] = []
            message = received(sub, round(server.scaled(RECEIVED_MS)))
            while message is not None:
                batches.append(message)
                message = received(sub, 2_000)
            assert batches, "the subscriber received no batch"

            stored: list[dict[str, Any]] = []
            for sequence, (topic, number, payload) in enumerate(batches):
                assert topic == TOPIC
                assert struct.unpack(">Q", number)[0] == sequence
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
            assert len(stored) >= 3, stored

            # A replay request from 0 is answered with the batches the
            # subscriber received, at the scheduler's next pass that states
            # events, then the end marker.
            dealer = context.socket(zmq.DEALER)
            dealer.setsockopt(zmq.HANDSHAKE_IVL, 0)
            dealer.connect(f"tcp://127.0.0.1:{replay}")
            dealer.send_multipart([b"", struct.pack(">Q", 0)])
            chat.complete(
                server.base_url,
                chat.body(NAME, PROMPTS[1], 8, temperature=0),
            )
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
            assert replayed[: len(batches)] == [
                (sequence, payload)
                for sequence, (_, _, payload) in enumerate(batches)
            ]
    finally:
        context.destroy(linger=0)
