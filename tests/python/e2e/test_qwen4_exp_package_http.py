"""Qwen3.8 Flash Next served by a module and by the built-in package.

The NVFP4 export of Qwen3.8 Flash Next (``Qwen4ExpForConditionalGeneration``:
gated delta networks and indexed attention, routed experts over four
hyper-connected residual streams, and a PLE layer whose n-gram embedding
passes through a convolution of taps three tokens apart) serves greedy chat
requests without speculation on one GPU, first through the built-in package
``models::qwen4_exp`` and then as the model package ``packages/qwen4-exp``
(a deployment crate that depends on the interface crate and the package, and
whose ``main`` registers it), with the same options (:func:`options`), so
both compute every request in the same buckets. The package declares the
family's contexts: every attention layer's keys and values with their index
keys (one compressed key a group of tokens), and the recurrent state of the
gated delta layers, the indexer's ring of recent raw keys and the PLE
layer's convolution window. Each prompt's greedy tokens with the tokens
ranked beside them, and the response to a prompt whose positions are scored
(``prompt_logprobs``), are held to the built-in package's by vLLM's near-tie
rule and written to the case's directory (``responses.json``,
``{"built-in" | "package": {"responses", "scored"}}``).

A greedy response that lists the planets names the first of them, and one that
explains the colour of the sky names its scattering: the recorded responses
are the model's, not those of a forward that computes something else.

On two GPUs the same comparison runs in each parallel shape of two ranks the
built-in package serves the checkpoint in (:data:`SPLITS`): a tensor split, in
which each rank holds its share of the vocabulary, of the attention and
gated delta heads, of the shared expert, of the n-gram table's shards and of
every expert's intermediate width, and an expert union of two one-rank
schedulers, whose ranks each hold half of every layer's NVFP4 experts and
exchange each token's routes in one launch.

On four GPUs the built-in package serves the checkpoint in tensor splits of
one, two and four ranks (:data:`TENSOR_SPLITS`). At four, each rank holds 160
of every expert's 640 columns, which the NVFP4 routed products' layouts pad
with zeros to 192; each split's responses are held to the unsplit one's and
the two-rank split's by the near-tie rule (``tensor-<ranks>`` in the case's
``responses.json``).

With the drafter (``speculative_config.num_draft_tokens``, three drafts a
step, accepted where the model's own greedy choice equals them), a request
with no prompt left verifies its token and the drafts in one step of four
positions a row: the gated delta layers, the PLE window and every indexer's
ring keep their state after each position on that position's page, and the
commit makes the last standing one's live. Speculation must not change what
the model computes: on one GPU, whose layers are the generic modules, the
package's greedy responses and prompt scores with the drafter are held to its
own without by the near-tie rule, and the verifications accept drafts
(``drafts`` in the case's ``responses.json`` with the verifications and the
drafts they accepted).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from evoserve_testing import admin, chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments
from evoserve_testing.servers import Server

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

# The `main` of a deployment that serves the package.
MAIN = "fn main() {\n    qwen4_exp::register();\n}\n"

# The line the engine writes when a rank serves the deployment's model
# package (`backends/engine/src/package/mod.rs`).
SERVED = "the deployment's model package serves the checkpoint's architecture"

# The prompt the scoring records, and the tokens ranked at each position.
SCORED_PROMPT = PROMPTS[2]
TOP = 5

Ranked = list[tuple[str, set[str]]]


def options() -> dict[str, Any]:
    """The options of every deployment of the checkpoint the responses are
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


def responses(base_url: str) -> tuple[list[Ranked], dict[str, Any]]:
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


def _dependencies(repository: Path) -> dict[str, Any]:
    """The ``[dependencies]`` of a deployment of the interface crate and the
    Qwen3.8 Flash Next package.
    """  # noqa: D205
    return {
        "evoserve": {"path": str(repository / "sdk" / "evoserve")},
        "qwen4-exp": {
            "path": str(repository / "packages" / "models" / "qwen4-exp")
        },
    }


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


def _text(ranked: Ranked) -> str:
    """The text of a response's tokens."""
    return "".join(token for token, _ in ranked)


def _compare(
    deployments: Deployments, repository: Path, served: dict[str, Any]
) -> None:
    """Serves ``served`` through the built-in package and then through the
    package, records both responses in the case's directory and holds the
    package's to the built-in package's by the near-tie rule.
    """  # noqa: D205
    with deployments.serve(served, name="built-in") as server:
        builtin, builtin_scored = responses(server.base_url)

    with deployments.serve(
        served,
        name="package",
        dependencies=_dependencies(repository),
        main=MAIN,
    ) as server:
        package, scored = responses(server.base_url)
        log = Path(server.log_path).read_text(errors="replace")

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                "built-in": {"responses": builtin, "scored": builtin_scored},
                "package": {"responses": package, "scored": scored},
            },
            default=sorted,
            indent=1,
        )
    )
    # The builtin responses are the model's: the planets in order, the sky's
    # colour by scattering.
    assert "Mercury" in _text(builtin[0]), _text(builtin[0])
    assert "scatter" in _text(builtin[1]).lower(), _text(builtin[1])

    # Every rank served the package's model, built from the crate, and its
    # responds and prompt scores are the built-in package's up to a near tie.
    ranks = served.get("tensor_parallel_size", 1) * served.get(
        "data_parallel_size", 1
    )
    assert log.count(SERVED) >= ranks, log.count(SERVED)
    for index, (expected, actual) in enumerate(
        zip(builtin, package, strict=True)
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


def test_the_qwen4_exp_package_responds_as_the_built_in_package(
    deployments: Deployments, repository: Path
):
    _compare(deployments, repository, options())


# The parallel shapes of two GPUs the built-in package serves the checkpoint in,
# as deployment options.
SPLITS = {
    "tensor": {"tensor_parallel_size": 2},
    "experts": {
        "data_parallel_size": 2,
        "moe_config": {"expert_parallel": True},
    },
}


@pytest.mark.gpus(2)
@pytest.mark.parametrize("split", sorted(SPLITS, reverse=True))
def test_the_qwen4_exp_package_responds_as_the_built_in_package_in_a_split(
    deployments: Deployments, repository: Path, split: str
):
    _compare(deployments, repository, {**options(), **SPLITS[split]})


# The tensor splits the built-in package serves the checkpoint in on four
# GPUs, by their ranks, with no expert parallelism: every rank holds its
# share of every expert's width.
TENSOR_SPLITS = (1, 2, 4)


@pytest.mark.gpus(4)
def test_the_qwen4_exp_tensor_split_of_four_responds_as_fewer_ranks(
    deployments: Deployments,
):
    served = {}
    for ranks in TENSOR_SPLITS:
        config = {**options(), "tensor_parallel_size": ranks}
        with deployments.serve(config, name=f"tensor-{ranks}") as server:
            served[ranks] = responses(server.base_url)

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                f"tensor-{ranks}": {"responses": ranked, "scored": scored}
                for ranks, (ranked, scored) in served.items()
            },
            default=sorted,
            indent=1,
        )
    )
    four, four_scored = served[4]
    assert "Mercury" in _text(four[0]), _text(four[0])
    assert "scatter" in _text(four[1]).lower(), _text(four[1])

    for ranks in TENSOR_SPLITS[:-1]:
        expected, expected_scored = served[ranks]
        context = f"tensor split of 4 against {ranks}"
        for index, (reference, actual) in enumerate(
            zip(expected, four, strict=True)
        ):
            chat.assert_logprobs_close(
                reference, actual, f"{context}, prompt {index}"
            )
        chat.assert_logprobs_close(
            _prompt_ranked(expected_scored),
            _prompt_ranked(four_scored),
            f"{context}, the prompt",
        )
        chat.assert_logprobs_close(
            chat.ranked_tokens(expected_scored),
            chat.ranked_tokens(four_scored),
            f"{context}, the scored response",
        )


#: The drafts a verification carries: the drafter's chain of the deployment
#: compared against vLLM (three drafts a step, as vLLM's MTP recipe states).
DRAFTS = 3

#: The verifications that carried drafts, and the drafts they accepted.
VERIFICATIONS = "evoserve_spec_verify_rows_total"
ACCEPTED = "evoserve_spec_verify_accepted_tokens_total"

#: Seconds to wait for the first report that counts a verification.
REPORTED_S = 120.0


def _accepted(server: Server) -> dict[str, float]:
    """The verifications that carried drafts and the drafts they accepted,
    once the reports of every step of the responses arrived.
    """  # noqa: D205
    server.wait_until(
        lambda: admin.counter(server, VERIFICATIONS) > 0,
        REPORTED_S,
        "no verification that carried drafts was reported",
    )
    return admin.settled(
        server,
        lambda: {
            "verifications": admin.counter(server, VERIFICATIONS),
            "accepted": admin.counter(server, ACCEPTED),
        },
        "the verifications and their accepted drafts",
    )


def test_the_qwen4_exp_drafter_leaves_the_greedy_responses_unchanged(
    deployments: Deployments, repository: Path
):
    served = {}
    drafted = {**options(), "speculative_config": {"num_draft_tokens": DRAFTS}}
    for name, config in (("plain", options()), ("drafts", drafted)):
        with deployments.serve(
            config,
            name=name,
            dependencies=_dependencies(repository),
            main=MAIN,
        ) as server:
            served[name] = responses(server.base_url)
            if name == "drafts":
                accepted = _accepted(server)

    (deployments.directory / "responses.json").write_text(
        json.dumps(
            {
                **{
                    name: {"responses": ranked, "scored": scored}
                    for name, (ranked, scored) in served.items()
                },
                "drafts": accepted,
            },
            default=sorted,
            indent=1,
        )
    )
    (plain, plain_scored), (drafts, drafts_scored) = (
        served["plain"],
        served["drafts"],
    )
    assert "Mercury" in _text(drafts[0]), _text(drafts[0])
    assert "scatter" in _text(drafts[1]).lower(), _text(drafts[1])

    for index, (expected, actual) in enumerate(zip(plain, drafts, strict=True)):
        chat.assert_logprobs_close(expected, actual, f"drafts, prompt {index}")
    chat.assert_logprobs_close(
        _prompt_ranked(plain_scored),
        _prompt_ranked(drafts_scored),
        "drafts, the prompt",
    )
    chat.assert_logprobs_close(
        chat.ranked_tokens(plain_scored),
        chat.ranked_tokens(drafts_scored),
        "drafts, the scored response",
    )

    # The drafter proposes what the model then chooses often enough that the
    # verifications accept drafts.
    assert accepted["verifications"] > 0, accepted
    assert accepted["accepted"] > 0, accepted
