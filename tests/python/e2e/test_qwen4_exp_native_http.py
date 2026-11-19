"""Qwen3.8 Flash Next served by its native family, its answers recorded.

``specs/design.md`` §14.2, stage 3.

The NVFP4 export of Qwen3.8 Flash Next (``Qwen4ExpForConditionalGeneration``:
gated delta networks and indexed attention, routed experts over four
hyper-connected residual streams, and a PLE layer whose n-gram embedding
passes through a convolution of taps three tokens apart) serves greedy chat
requests without speculation through the family ``models::qwen4_exp``, on
one GPU. Each prompt's greedy tokens with the tokens ranked beside them, and
the answer to a prompt whose positions are scored (``prompt_logprobs``), are
written to the case's directory (``answers.json``, ``{"native": {"answers",
"scored"}}``): the reference a model package of the family is held to by
vLLM's near-tie rule, served with the same options (:func:`options`), so
both compute every request in the same buckets.

A greedy answer that lists the planets names the first of them, and one that
explains the colour of the sky names its scattering: the recorded answers
are the model's, not those of a forward that computes something else.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from uniserve_testing import chat
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.deployments import Deployments

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen4_exp")]

CHECKPOINT = "qwen3.8-flash-next-nvfp4"
SERVED_MODEL = "qwen4-exp"
MAX_TOKENS = 48
PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Explain in two sentences why the sky is blue.",
    chat.long_prompt(12),
    chat.long_prompt(25),
)

# The prompt the scoring records, and the tokens ranked at each position.
SCORED_PROMPT = PROMPTS[2]
TOP = 5

Ranked = list[tuple[str, set[str]]]


def options() -> dict[str, Any]:
    """The options of every deployment of the checkpoint the answers are
    compared across: one context length and the same captured graphs, and
    no speculation (``num_draft_tokens`` unset).

    The checkpoint's weights take about 131 GB of a GB200's 199 GB, beyond
    the default share of 0.7; a share of 0.95 leaves the rank's request
    slots, graph pools and KV cache about 58 GB.
    """  # noqa: D205
    return {
        "model": CHECKPOINTS[CHECKPOINT].model,
        "served_model_name": SERVED_MODEL,
        "max_model_len": 4096,
        "mem_fraction_static": 0.95,
        "cuda_graph_config": {
            "prefill_token_sizes": [1024],
            "decode_batch_sizes": [1, 2, 4, 8],
        },
    }


def answers(base_url: str) -> tuple[list[Ranked], dict[str, Any]]:
    """Each prompt's greedy tokens with the tokens ranked beside them, and
    the answer to :data:`SCORED_PROMPT` with its prompt positions scored.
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


def _text(ranked: Ranked) -> str:
    """The text of an answer's tokens."""
    return "".join(token for token, _ in ranked)


def test_the_native_family_answers_greedy_chat_requests(
    deployments: Deployments,
):
    with deployments.serve(options(), name="native") as server:
        native, scored = answers(server.base_url)

    (deployments.directory / "answers.json").write_text(
        json.dumps(
            {"native": {"answers": native, "scored": scored}},
            default=sorted,
            indent=1,
        )
    )
    for index, ranked in enumerate(native):
        assert ranked, f"prompt {index}: an answer of no tokens"
        for position, (token, top) in enumerate(ranked):
            assert token in top, (
                f"prompt {index}: greedy token {position} {token!r} is not "
                f"among its ranked tokens {sorted(top)}"
            )
    assert "Mercury" in _text(native[0]), _text(native[0])
    assert "scatter" in _text(native[1]).lower(), _text(native[1])

    # Every prompt position after the first is scored, and the scored
    # answer is the greedy answer to the same prompt up to a near tie.
    positions = scored["prompt_logprobs"]
    assert len(positions) == scored["usage"]["prompt_tokens"]
    assert all(positions[1:]), "a prompt position without its scores"
    chat.assert_logprobs_close(
        native[2], chat.ranked_tokens(scored), "the scored answer"
    )
