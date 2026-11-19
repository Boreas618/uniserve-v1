"""An API endpoint as a package (``specs/design.md`` §4.2, §14.2 stage 7).

The base keeps connections and HTTP; an endpoint is a ``Handler`` the
deployment's module registers at its path: ``accept`` turns an HTTP request
into a new request, which the base records and computes as any chat request,
and ``respond`` turns the completion so far into the response body so far,
which the base streams.

Qwen3-32B serves on one GPU as the package ``packages/qwen3`` with the endpoint
of ``tests/deployments/qwen3-echo``: ``POST /v1/echo`` takes a prompt as plain
text and responds with the model's greedy completion of it, ended by a
newline.

- **A registered path is served by its handler.** Each prompt's response at
  ``/v1/echo`` is the greedy completion ``/v1/chat/completions`` returns for
  the same request, followed by a newline, and it arrives in several chunks,
  as the request generates.
- **The handler's refusal is the client's error.** An empty prompt, which
  ``accept`` refuses, is answered 400 with the handler's message, and a path
  no handler covers is not found.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from uniserve_testing import chat
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.deployments import Deployments

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.gpus(1),
    pytest.mark.model("qwen3-dense"),
]

#: The served model name, which the endpoint's requests state.
SERVED_MODEL = "qwen3-handler"

#: The deployment's options.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3-dense"].model,
    "served_model_name": SERVED_MODEL,
    "max_model_len": 4096,
    "cuda_graph_config": {
        "prefill_token_sizes": [512, 2048],
        "decode_batch_sizes": [1, 8, 32],
    },
}

#: The tokens the endpoint generates at most (the crate's `MAX_TOKENS`).
MAX_TOKENS = 32

PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Write a haiku about a lighthouse in winter.",
    'Quote one line of a poem, in "double quotes".',
)


def dependencies(repository: Path) -> dict[str, Any]:
    """The ``[dependencies]`` of the deployment: the interface crate and the
    Qwen3 package.
    """  # noqa: D205
    return {
        "uniserve": {"path": str(repository / "crates" / "uniserve")},
        "qwen3": {"path": str(repository / "packages" / "qwen3")},
    }


def completed(base_url: str, prompt: str) -> str:
    """The greedy completion of `prompt` at the chat endpoint, as the
    endpoint's handler asks for it.
    """  # noqa: D205
    response = chat.complete(
        base_url,
        chat.body(
            SERVED_MODEL,
            prompt,
            MAX_TOKENS,
            **chat.GREEDY,
            **chat.NO_THINKING,
        ),
    )
    return response["choices"][0]["message"]["content"]


def echoed(base_url: str, prompt: str) -> tuple[str, int]:
    """The response of ``/v1/echo`` to `prompt` and the chunks it arrived in."""
    chunks: list[bytes] = []
    with httpx.stream(
        "POST",
        f"{base_url}/v1/echo",
        content=prompt.encode(),
        timeout=chat.COMPLETION_S,
    ) as response:
        response.raise_for_status()
        for chunk in response.iter_raw():
            if chunk:
                chunks.append(chunk)
    return b"".join(chunks).decode(), len(chunks)


def test_a_path_the_deployment_registers_is_served_by_its_handler(
    deployments: Deployments, repository: Path
) -> None:
    main = repository / "tests" / "deployments" / "qwen3-echo" / "src"
    with deployments.serve(
        OPTIONS,
        name="handler",
        dependencies=dependencies(repository),
        main=(main / "main.rs").read_text(),
    ) as server:
        responses = [echoed(server.base_url, prompt) for prompt in PROMPTS]
        references = [completed(server.base_url, prompt) for prompt in PROMPTS]

        refused = httpx.post(
            f"{server.base_url}/v1/echo", content=b"", timeout=60.0
        )
        unknown = httpx.post(
            f"{server.base_url}/v1/unknown", content=b"x", timeout=60.0
        )

    (deployments.directory / "responses.txt").write_text(
        "".join(f"{text!r} in {count} chunks\n" for text, count in responses)
    )
    for prompt, (text, count), reference in zip(
        PROMPTS, responses, references, strict=True
    ):
        assert text == f"{reference}\n", prompt
        assert count > 1, (prompt, count)
    assert refused.status_code == 400, refused.text
    assert "states no prompt" in refused.text, refused.text
    assert unknown.status_code == 404, unknown.text
