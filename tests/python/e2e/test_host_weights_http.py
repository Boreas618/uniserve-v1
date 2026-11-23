"""A block that keeps its weights in host storage (``weights = "host"``).

Qwen3-32B (``Qwen3ForCausalLM``, 64 dense layers) serves on one GPU twice:
with every weight in device storage, and with its ``model`` block placed
with ``weights = "host"``. The second keeps the matrices of its layer stack
(``model.layers``) in host storage and streams each layer into one of a few
device slots ahead of its use (``docs/configuration.md``, the block table),
so it computes with the same bytes in the same kernels: each prompt's greedy
response, and the most likely tokens ranked at every position, are held to
the first deployment's by vLLM's near-tie rule. Its weights take less of
the GPU's quota (``evoserve_gpu_reserved_bytes`` of the ``weights`` item)
by at least the bytes of those matrices, as the checkpoint's headers state
them, and by no more than each matrix rounded up to the device's allocation
granularity. Both deployments' responses are written to the case's
directory (``responses.json``).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest
from evoserve_testing import admin, chat, client
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3-dense"),
]

CHECKPOINT = "qwen3-dense"
SERVED_MODEL = "qwen3-host-weights"
MAX_TOKENS = 48
TOP = 5
PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Explain in two sentences why the sky is blue.",
    chat.long_prompt(12),
)

#: The device's allocation granularity, which a weight of its own
#: allocation takes its length rounded up to (``docs/architecture.md``).
GRANULARITY = 2 << 20

#: The line the rank logs once its layer stack lies in host storage
#: (``backends/engine/src/memory/offload.rs``).
OFFLOADED = "the rank keeps its layer stack's weights in host storage"


def _options(weights: str) -> dict[str, Any]:
    """The options of a one-GPU deployment of the checkpoint whose ``model``
    block keeps its weights in `weights` storage; both deployments capture
    the same graphs.
    """  # noqa: D205
    group = {
        "id": "model",
        "ranks": ["cuda:0"],
        "queue_depth": 2,
        "blocks": {"model": {"weights": weights}},
    }
    return {
        "model": CHECKPOINTS[CHECKPOINT].model,
        "served_model_name": SERVED_MODEL,
        "max_model_len": 4096,
        "cuda_graph_config": {
            "prefill_token_sizes": [1024],
            "decode_batch_sizes": [1, 2, 4],
        },
        **client.layout([group]),
    }


def _responses(base_url: str) -> tuple[list[Any], dict[str, Any]]:
    """Each prompt's greedy tokens with the tokens ranked beside them, and
    the response to the first prompt with its prompt positions scored.
    """  # noqa: D205
    ranked = [
        chat.ranked_tokens(
            chat.complete(
                base_url,
                chat.body(
                    SERVED_MODEL,
                    prompt,
                    MAX_TOKENS,
                    **chat.GREEDY,
                    **chat.NO_THINKING,
                    logprobs=True,
                    top_logprobs=TOP,
                ),
            )
        )
        for prompt in PROMPTS
    ]
    scored = chat.complete(
        base_url,
        chat.body(
            SERVED_MODEL,
            PROMPTS[0],
            MAX_TOKENS,
            **chat.GREEDY,
            **chat.NO_THINKING,
            logprobs=True,
            top_logprobs=TOP,
            prompt_logprobs=TOP,
        ),
    )
    return ranked, scored


def _prompt_ranked(response: dict[str, Any]) -> list[tuple[str, set[str]]]:
    """Each scored prompt position's most likely token with the tokens
    ranked beside it.
    """  # noqa: D205
    ranked = []
    for position in response["prompt_logprobs"]:
        if not position:
            continue
        likeliest = max(position, key=position.__getitem__)
        ranked.append((likeliest, set(position)))
    return ranked


def _weights_bytes(server: Server) -> int:
    """The bytes the GPU's quota reserves for the deployment's weights."""
    samples = admin.gauge(server, "evoserve_gpu_reserved_bytes", item="weights")
    assert samples, "the deployment reports no reservation of its weights"
    return sum(int(sample.value) for sample in samples)


def _header(path: Path) -> dict[str, Any]:
    """The tensors a safetensors file's header states, by name."""
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(length))
    header.pop("__metadata__", None)
    return header


def _stack_matrices() -> list[int]:
    """The bytes of each matrix of the checkpoint's layer stack: every
    tensor of two axes under ``model.layers``, as the checkpoint's headers
    state it.
    """  # noqa: D205
    checkpoint = CHECKPOINTS[CHECKPOINT]
    index_file = checkpoint.file("model.safetensors.index.json")
    index = json.loads(index_file.read_text())
    lengths = []
    for name in sorted(set(index["weight_map"].values())):
        for tensor, entry in _header(checkpoint.file(name)).items():
            if tensor.startswith("model.layers.") and len(entry["shape"]) == 2:
                start, end = entry["data_offsets"]
                lengths.append(end - start)
    return lengths


def test_a_block_with_host_weights_responds_as_with_device_weights(
    deployments: Deployments,
):
    with deployments.serve(_options("device"), name="device") as server:
        device, device_scored = _responses(server.base_url)
        device_weights = _weights_bytes(server)

    with deployments.serve(_options("host"), name="host") as server:
        host, host_scored = _responses(server.base_url)
        host_weights = _weights_bytes(server)
        log = Path(server.log_path).read_text(errors="replace")

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                "device": {"responses": device, "scored": device_scored},
                "host": {"responses": host, "scored": host_scored},
                "weights_bytes": {
                    "device": device_weights,
                    "host": host_weights,
                },
            },
            default=sorted,
            indent=1,
        )
    )

    # The rank served its layer stack from host storage.
    assert OFFLOADED in log
    for index, (expected, actual) in enumerate(zip(device, host, strict=True)):
        chat.assert_logprobs_close(expected, actual, f"prompt {index}")
    chat.assert_logprobs_close(
        _prompt_ranked(device_scored), _prompt_ranked(host_scored), "the prompt"
    )

    # The GPU holds the stack's matrices no more: the device deployment held
    # each in an allocation of its own (or fused with the others of its
    # layer), at most a granularity's bytes more than the matrix.
    matrices = _stack_matrices()
    released = device_weights - host_weights
    rounded = sum(matrices) + len(matrices) * GRANULARITY
    assert sum(matrices) <= released <= rounded, (released, sum(matrices))
