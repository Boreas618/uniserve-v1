"""The Qwen3 model served by a module and by the built-in package.

``specs/design.md`` §14.2, stage 3.

Qwen3-32B (``Qwen3ForCausalLM``) and Qwen3-30B-A3B (``Qwen3MoeForCausalLM``,
every layer routed over 128 experts) serve as the model package
``packages/qwen3``: the deployment is a crate that depends on the interface
crate and on the package, and whose ``main`` registers it. A request keeps
the package's one context, every layer's keys and values. Each checkpoint's
greedy responds, and the most likely tokens the package ranks at every
position of a scored prompt (``prompt_logprobs``, which a prefill that
scores its prompt computes through the package's ``compute_logits``), are
held to the built-in package's on the same GPU and buckets by vLLM's
near-tie rule. Both deployments' responses are written to the case's
directory (``responses.json``).

Qwen3-30B-A3B is held to the built-in package the same way in each parallel
shape the built-in package serves it in on two GPUs: a tensor split of two
ranks (each rank's share of the heads, the vocabulary and every expert's
width, its context laid out by its share of the key/value heads), and two
one-rank schedulers whose experts are split between them
(``data_parallel_size`` 2 with ``moe_config.expert_parallel``: each rank
holds half the experts, and the ranks exchange every token's routes), and a
Ulysses sequence split of two members (each computes its half of a batch's
rows and attends half of the heads of every row, its context holding its
share of the key/value heads), in both of its projection forms.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from uniserve_testing import chat, client
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.deployments import Deployments

pytestmark = [pytest.mark.e2e, pytest.mark.gpu]

SERVED_MODEL = "qwen3-package"
MAX_TOKENS = 48
PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Explain in two sentences why the sky is blue.",
    chat.long_prompt(12),
    chat.long_prompt(25),
)

# The `main` of a deployment that serves the package.
MAIN = "fn main() {\n    qwen3::register();\n}\n"

# The line the engine writes when a rank serves the deployment's model
# package (`crates/engine/src/package/mod.rs`).
SERVED = "the deployment's model package serves the checkpoint's architecture"

# The prompt the scoring compares, and the tokens ranked at each position.
SCORED_PROMPT = PROMPTS[2]
TOP = 5

Ranked = list[list[tuple[str, set[str]]]]


def _options(checkpoint: str) -> dict[str, Any]:
    """The options of every deployment of `checkpoint`: each captures the
    same graphs, so the package and the built-in package compute every request
    in the same buckets.
    """  # noqa: D205
    return {
        "model": CHECKPOINTS[checkpoint].model,
        "served_model_name": SERVED_MODEL,
        "max_model_len": 4096,
        "cuda_graph_config": {
            "prefill_token_sizes": [1024],
            "decode_batch_sizes": [1, 2, 4, 8],
        },
    }


def _dependencies(repository: Path) -> dict[str, Any]:
    """The ``[dependencies]`` of a deployment of the interface crate and the
    Qwen3 package.
    """  # noqa: D205
    return {
        "uniserve": {"path": str(repository / "sdk" / "uniserve")},
        "qwen3": {"path": str(repository / "packages" / "models" / "qwen3")},
    }


def _responses(base_url: str) -> tuple[Ranked, dict[str, Any]]:
    """Each prompt's greedy tokens with the tokens ranked beside them, and
    the response to :data:`SCORED_PROMPT` with its prompt positions scored.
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
            SCORED_PROMPT,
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
    ranked beside it: a position states its token's and its most likely
    tokens' log-probabilities by token.
    """  # noqa: D205
    ranked = []
    for position in response["prompt_logprobs"]:
        if not position:
            continue
        likeliest = max(position, key=position.__getitem__)
        ranked.append((likeliest, set(position)))
    return ranked


@pytest.mark.parametrize(
    "checkpoint",
    [
        pytest.param("qwen3-dense", marks=pytest.mark.model("qwen3-dense")),
        pytest.param("qwen3", marks=pytest.mark.model("qwen3")),
    ],
)
def test_the_qwen3_package_responds_as_the_built_in_package(
    deployments: Deployments, repository: Path, checkpoint: str
):
    options = _options(checkpoint)
    with deployments.serve(options, name="built-in") as server:
        builtin, builtin_scored = _responses(server.base_url)

    with deployments.serve(
        options,
        name="package",
        dependencies=_dependencies(repository),
        main=MAIN,
    ) as server:
        responses, scored = _responses(server.base_url)
        log = Path(server.log_path).read_text(errors="replace")

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                "built-in": {"responses": builtin, "scored": builtin_scored},
                "package": {"responses": responses, "scored": scored},
            },
            default=sorted,
            indent=1,
        )
    )
    # The rank served the package's model, built from the crate.
    assert SERVED in log
    for index, (expected, actual) in enumerate(
        zip(builtin, responses, strict=True)
    ):
        chat.assert_logprobs_close(expected, actual, f"prompt {index}")
    chat.assert_logprobs_close(
        _prompt_ranked(builtin_scored), _prompt_ranked(scored), "the prompt"
    )
    chat.assert_logprobs_close(
        chat.ranked_tokens(builtin_scored),
        chat.ranked_tokens(scored),
        "the scored response",
    )


def _sequence(split: dict[str, Any]) -> dict[str, Any]:
    """The options of one worker group of two GPUs whose model block is
    split along its sequence as `split` states (``sequence_parallel``).
    """  # noqa: D205
    group = {
        "id": "model",
        "ranks": ["cuda:0", "cuda:1"],
        "blocks": {"model": {"ranks": [0, 1], "sequence_parallel": split}},
        "queue_depth": 2,
    }
    return client.layout([group])


# The parallel shapes of two GPUs the built-in package serves Qwen3-30B-A3B in,
# as deployment options.
SPLITS = {
    "tensor": {"tensor_parallel_size": 2},
    "experts": {
        "data_parallel_size": 2,
        "moe_config": {"expert_parallel": True},
    },
    # A Ulysses sequence split of two members: each holds half of a batch's
    # rows and attends half of the heads of every row, reaching them by
    # gathering the members' rows or by exchanging their projections.
    "sequence-gather": _sequence({"kind": "ulysses", "ulysses_degree": 2}),
    "sequence-exchange": _sequence(
        {"kind": "ulysses", "ulysses_degree": 2, "projection": "exchange"}
    ),
}


@pytest.mark.model("qwen3")
@pytest.mark.gpus(2)
@pytest.mark.parametrize("split", sorted(SPLITS))
def test_the_qwen3_package_responds_as_the_built_in_package_in_a_split(
    deployments: Deployments, repository: Path, split: str
):
    options = {**_options("qwen3"), **SPLITS[split]}
    with deployments.serve(options, name="built-in") as server:
        builtin, builtin_scored = _responses(server.base_url)

    with deployments.serve(
        options,
        name="package",
        dependencies=_dependencies(repository),
        main=MAIN,
    ) as server:
        responses, scored = _responses(server.base_url)
        log = Path(server.log_path).read_text(errors="replace")

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                "built-in": {"responses": builtin, "scored": builtin_scored},
                "package": {"responses": responses, "scored": scored},
            },
            default=sorted,
            indent=1,
        )
    )
    # Both ranks served the package's model, each at its place in the mesh.
    assert log.count(SERVED) >= 2, log.count(SERVED)
    for index, (expected, actual) in enumerate(
        zip(builtin, responses, strict=True)
    ):
        chat.assert_logprobs_close(expected, actual, f"prompt {index}")
    chat.assert_logprobs_close(
        _prompt_ranked(builtin_scored), _prompt_ranked(scored), "the prompt"
    )
    chat.assert_logprobs_close(
        chat.ranked_tokens(builtin_scored),
        chat.ranked_tokens(scored),
        "the scored response",
    )
