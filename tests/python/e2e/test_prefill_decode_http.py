"""A prefill replica hands each request off to a decode replica.

Qwen3 is served by a deployment of two replicas, two schedulers of one GPU
each, whose schedule is the package ``disaggregation`` (``packages/``): with
two replicas it computes each prompt on replica ``0``, which samples its
first token, and the request's tokens on replica ``1``, which continues the
request from that token (``docs/configuration.md``, Schedule). Once the
prefill replica's call that sampled the first
token is output, its buffer pool lends the request's pages and the request
migrates with the lend; the decode replica's buffer pool imports every lent
page into blocks of its own, by a task of the Transfer Server, and the
request decodes there. Each case compares the greedy tokens of fixed prompts,
one of several pages with a partial last one, with an undivided deployment's
on one GPU: a prefill replica generates the first token alone, so the tokens
after it are the decode replica's, computed over the pages it imported, whose
first call decodes the first token as the undivided deployment does. Each
case also reads the decode replica's import counters in the observation store
(``/admin/query``) once a report counts an import for every request it
responded and states nothing running or waiting: no import failed.

The one-host case places both replicas on the module's two GPUs. The two-host
case places the decode replica on the first GPU of the run's second host
(``--peer-host``, ``hlse_testing.plugin``): the package lists this host,
the leader, and the second host by their host names
(:func:`hlse_testing.deployments.two_hosts`), and the second host's
daemon serves the same package there and joins the leader
(:meth:`hlse_testing.deployments.Deployments.follower`), at a Build
Server there that installs the tree's packages from this repository's path,
which the second host must mount at the same path. Its Transfer Server reads
the prefill replica's pages through the NIXL package each host has installed
(``docs/configuration.md``, ``storage_config``).

The spanning case serves replicas of two tensor-parallel ranks each, one rank
on each host, and changes epoch before it asks its prompts. Two ranks reduce
in another order than one GPU does, which may break a near tie, so its
responses are held to the undivided deployment's by the rule of vLLM's
``check_logprobs_close`` (:func:`hlse_testing.chat.assert_logprobs_close`)
instead of to equal tokens: the tokens are equal, or at their first difference
each side's token is among the other side's five most likely tokens. The cases
whose replicas are one GPU each compute as the undivided deployment does, and
their tokens are equal.

The switch case serves the one-host deployment while its prompts are asked
one round after another: the deployment's module changes to one that
registers the built-in schedule ``arrival``, which hands nothing off,
and back to ``disaggregation``, each a generation of the serving engines,
and the deployment changes epoch by a build option that keeps its layout
and weights (:func:`hlse_testing.updates.epoch_change`), its target
engines started beside the serving ones; every round responds to the
undivided deployment's tokens and no import fails.

The hybrid case serves Qwen3.6-35B-A3B, whose gated delta layers keep a
recurrent state beside the attention layers' pages, in the same two replicas:
the import brings the state with the pages, and the request continues from the
lend's tokens (``docs/configuration.md``, the handoff), so the decode replica
computes none of the prompt: its batches compute one position for each token
it decodes and no more. Its responses are held to an undivided deployment's by
vLLM's near-tie rule, since the prefill replica computes a prompt's tail past
its last block boundary in a chunk of its own.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest
from hlse_testing import admin, chat, client, handoffs, updates
from hlse_testing.assets import CHECKPOINTS
from hlse_testing.deployments import Deployments, two_hosts
from hlse_testing.packages import merged
from hlse_testing.remote import RemoteHost
from hlse_testing.servers import Server

# The module's cases share two GPUs: the undivided reference serves on the
# first, and the one-host deployment of a prefill and a decode replica on
# both.
pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.model("qwen3"),
    pytest.mark.gpus(2),
]

SERVED_MODEL = "qwen3-prefill-decode"
MAX_TOKENS = 48
PROMPTS = (
    "Name the planets of the solar system in order from the sun.",
    "Write a haiku about a lighthouse in winter.",
    "Explain in two sentences why the sky is blue.",
    # A prompt of several blocks, whose last block is partial.
    chat.long_prompt(40),
)

# Every deployment of the module serves these options, the graphs every
# handoff case captures (`hlse_testing.handoffs.GRAPHS`) among them.
OPTIONS: dict[str, Any] = {
    "model": CHECKPOINTS["qwen3"].model,
    "served_model_name": SERVED_MODEL,
    **handoffs.GRAPHS,
}

# Each prompt's greedy tokens, each by its token id beside the candidates its
# request ranked, none unless it asked for them
# (`hlse_testing.chat.ranked_tokens`).
Decoded = list[list[tuple[str, set[str]]]]

# Candidates each generated position reports for the comparison by vLLM's
# rule.
TOP_LOGPROBS = 5


def _split(decode_host: str | None) -> dict[str, Any]:
    """Two replicas of one GPU each: the prefill replica on this host's first
    GPU and the decode replica on the next one, or on `decode_host`'s first.
    """  # noqa: D205
    decode = "cuda:1" if decode_host is None else f"{decode_host}/cuda:0"
    layout = client.layout(
        [
            {
                "id": "model-0",
                "ranks": ["cuda:0"],
                "queue_depth": 2,
                "blocks": {"model": {}},
            },
            {
                "id": "model-1",
                "ranks": [decode],
                "queue_depth": 2,
                "blocks": {"model": {}},
            },
        ],
    )
    return merged(layout, {"data_parallel_size": 2})


def _spanning(peer: str) -> dict[str, Any]:
    """Two replicas of two tensor-parallel ranks each, each replica's ranks
    on this host and on `peer`: the prefill replica on each host's first GPU,
    the decode replica on each host's second. The ranks on `peer` are a peer
    process's, whose units the scheduler node states at its own host.
    """  # noqa: D205
    layout = client.layout(
        [
            {
                "id": f"model-{index}",
                "ranks": [f"cuda:{index}", f"{peer}/cuda:{index}"],
                "queue_depth": 2,
                "blocks": {"model": {"tensor_parallel_size": 2}},
            }
            for index in range(2)
        ],
    )
    return merged(layout, {"data_parallel_size": 2})


# How long the targets of an epoch change of another layout may take to grow
# their caches once the serving epoch's storage is released, in seconds.
GROWN_S = 120


def _device_pages(server: Server, after: int | None = None) -> dict[str, float]:
    """Each replica's device KV pages, as its latest report among those
    after the moment `after` of the daemon's clock states them.
    """  # noqa: D205
    return {
        replica: max(
            (
                sample.value
                for sample in admin.gauge(
                    server,
                    "hlse_kv_cache_pages",
                    after=after,
                    replica=replica,
                    tier="device",
                )
            ),
            default=0.0,
        )
        for replica in ("0", "1")
    }


def _halve_slots(server: Server) -> None:
    """Changes the deployment's epoch to half its request slots, another
    layout, whose regions are its own (``EngineConfig::layout``): its target
    engines open their caches with the room the serving epoch gives them and
    create the rest of their segments once its storage is released. Returns
    once each replica's cache grew back to the pages it held before, so that
    the requests after it find their room, whose units lie in segments
    created after the target opened.
    """  # noqa: D205
    server.wait_until(
        lambda: all(_device_pages(server).values()),
        handoffs.REPORTED_S,
        "the replicas' caches were not reported",
    )
    before = _device_pages(server)
    slots = admin.current(server).config.get("max_running_requests", 128)
    admin.revision(admin.change(server, {"max_running_requests": slots // 2}))
    switched = admin.now(server)
    server.wait_until(
        lambda: all(
            _device_pages(server, switched)[replica] >= pages
            for replica, pages in before.items()
        ),
        GROWN_S,
        f"the target's caches did not grow back to {before} pages",
    )


def _decoded(base_url: str, top_logprobs: int | None = None) -> Decoded:
    """The tokens each prompt decodes to greedily, each by its token id; with
    `top_logprobs`, each beside that many of its position's most likely
    tokens, by their token ids.
    """  # noqa: D205
    ranked = {} if top_logprobs is None else {"top_logprobs": top_logprobs}
    return [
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
                    return_tokens_as_token_ids=True,
                    **ranked,
                ),
            )
        )
        for prompt in PROMPTS
    ]


@pytest.fixture(scope="module")
def reference(module_deployments: Deployments) -> Decoded:
    """Each prompt's greedy tokens on an undivided deployment of one GPU."""
    with module_deployments.serve(OPTIONS, name="undivided") as server:
        return _decoded(server.base_url)


@pytest.fixture(scope="module")
def ranked_reference(module_deployments: Deployments) -> Decoded:
    """Each prompt's greedy tokens on an undivided deployment of one GPU,
    with the tokens ranked beside them: what a case whose replicas compute
    in another reduction order is held to.
    """  # noqa: D205
    with module_deployments.serve(OPTIONS, name="undivided-ranked") as server:
        return _decoded(server.base_url, TOP_LOGPROBS)


def test_a_prefill_replica_hands_requests_off_to_a_decode_replica_on_one_host(
    repository: Path,
    deployments: Deployments,
    reference: Decoded,
):
    with deployments.serve(
        merged(OPTIONS, _split(None)),
        calibration=deployments.calibration(),
        **handoffs.schedule(repository),
    ) as server:
        decoded = _decoded(server.base_url)
        failed = handoffs.failed_imports(server, len(PROMPTS))

    # A failed import leaves its request to compute its prompt on the decode
    # replica, whose tokens then differ: the imports are checked first, so a
    # failure names its cause.
    assert failed == 0, "an import failed"
    assert decoded == reference


def test_a_prefill_replica_hands_requests_off_to_a_decode_replica_across_hosts(
    repository: Path,
    deployments: Deployments,
    peer_host: RemoteHost,
    reference: Decoded,
):
    # The decode replica's Transfer Server reads the prefill replica's pages
    # on this host through NIXL: each host's Storage Server of a deployment
    # over two hosts times those READs in its host's own calibration.
    with (
        deployments.serve(
            merged(OPTIONS, _split(peer_host.name), two_hosts(peer_host)),
            serving=False,
            **handoffs.schedule(repository),
        ) as server,
        deployments.follower(peer_host, server),
    ):
        decoded = _decoded(server.base_url)
        failed = handoffs.failed_imports(server, len(PROMPTS))

    # A failed import leaves its request to compute its prompt on the decode
    # replica, whose tokens then differ: the imports are checked first, so a
    # failure names its cause.
    assert failed == 0, "an import failed"
    assert decoded == reference


def test_replicas_over_two_hosts_import_from_the_segments_their_caches_grew(
    repository: Path,
    deployments: Deployments,
    peer_host: RemoteHost,
    ranked_reference: Decoded,
):
    """The epoch change of
    :func:`test_handoffs_import_from_the_segments_an_epoch_s_cache_grew`, of
    replicas whose ranks span this host and the second one: the scheduler
    node of each replica states where its peer's ranks keep their units at
    its own host's Storage Server, and states it again as their segments
    change, so every handoff after the change imports its pages from both
    hosts' ranks: no import fails, and the responses are the undivided
    deployment's.

    Each replica computes on two tensor-parallel ranks and the undivided
    deployment on one GPU, so the responses agree by the rule of vLLM's
    ``check_logprobs_close``
    (:func:`hlse_testing.chat.assert_logprobs_close`): the tokens are equal,
    or at their first difference each side's token is among the other side's
    five most likely tokens, as a change in reduction order may break a near
    tie. The sequences are not compared past that position, and two outputs
    that agree on every position both reached have the same length.
    """  # noqa: D205
    with (
        deployments.serve(
            merged(OPTIONS, _spanning(peer_host.name), two_hosts(peer_host)),
            serving=False,
            **handoffs.schedule(repository),
        ) as server,
        deployments.follower(peer_host, server),
    ):
        _halve_slots(server)
        decoded = _decoded(server.base_url, TOP_LOGPROBS)
        failed = handoffs.failed_imports(server, len(PROMPTS))

    assert failed == 0, "an import failed"
    pairs = zip(ranked_reference, decoded, strict=True)
    for index, (expected, actual) in enumerate(pairs):
        context = f"prompt {index}"
        chat.assert_logprobs_close(expected, actual, context)
        tokens = [token for token, _ in actual]
        wanted = [token for token, _ in expected]
        if tokens[: len(wanted)] == wanted[: len(tokens)]:
            # No position differs, so neither output may stop before the other.
            assert len(tokens) == len(wanted), (
                f"{context}: {len(tokens)} tokens, one GPU {len(wanted)}"
            )


def test_requests_transfer_through_schedule_changes_and_an_epoch_change(
    repository: Path,
    deployments: Deployments,
    reference: Decoded,
):
    """While the prompts are asked one after another, the deployment's
    schedule changes from ``disaggregation`` to the built-in one and back,
    each a generation of the serving engines, and the deployment changes
    epoch by its media pool's depth, which keeps the layout: every request
    responds to the undivided deployment's tokens, whether it was transferred or
    computed where it arrived, and no import fails.
    """  # noqa: D205
    # The epoch change's target engines start beside the serving ones on the
    # same GPUs: a cache of a bounded size leaves them room, and changes no
    # token. 3 GiB hold 32768 tokens of 96 KiB.
    bounded = {"kv_cache_config": {"arena_bytes": 3 << 30}}
    with deployments.serve(
        merged(OPTIONS, _split(None), bounded),
        calibration=deployments.calibration(),
        **handoffs.schedule(repository),
    ) as server:
        responded: list[Decoded] = []
        done = threading.Event()

        def ask() -> None:
            while not done.is_set():
                responded.append(_decoded(server.base_url))

        asking = threading.Thread(target=ask)
        asking.start()
        try:
            assert server.package is not None
            main = server.package / "src" / "main.rs"
            for registered in (handoffs.UNDIVIDED, handoffs.DISAGGREGATED):
                main.write_text(registered)
                admin.revision(admin.change(server, {}))
            epoch = updates.epoch_change(1)
            admin.revision(admin.change(server, epoch))
        finally:
            done.set()
            asking.join()
        failed = admin.counter(server, handoffs.FAILED_IMPORTS)

    assert responded, "no round of the prompts was responded to"
    assert failed == 0, "an import failed"
    for decoded in responded:
        assert decoded == reference


def test_handoffs_import_from_the_segments_an_epoch_s_cache_grew(
    repository: Path,
    deployments: Deployments,
    reference: Decoded,
):
    """An epoch change of another layout, half the request slots, opens KV
    regions of its own (``EngineConfig::layout``): each target engine starts
    beside a serving one whose cache takes its GPU's quota, opens its cache
    with the room the serving epoch gives it, and creates the rest of its
    segments once the serving epoch's storage is released (``docs/admin.md``,
    the epoch update's room). Each rank states where its units lie at its
    Storage Server as its segments change, so every handoff after the change,
    whose pages lie in segments created after the target opened, imports
    them: no import fails, and the responses are the undivided deployment's.
    """  # noqa: D205
    with deployments.serve(
        merged(OPTIONS, _split(None)),
        calibration=deployments.calibration(),
        **handoffs.schedule(repository),
    ) as server:
        _halve_slots(server)
        decoded = _decoded(server.base_url)
        failed = handoffs.failed_imports(server, len(PROMPTS))

    assert failed == 0, "an import failed"
    assert decoded == reference


def test_requests_right_after_an_epoch_change_of_another_layout_all_finish(
    repository: Path,
    deployments: Deployments,
    reference: Decoded,
):
    """The epoch change of
    :func:`test_handoffs_import_from_the_segments_an_epoch_s_cache_grew`,
    whose prompts are asked as soon as it converged, while the targets'
    caches still grow into the memory the serving epoch released: a prompt
    the cache does not hold yet, which its full capacity holds, waits for the
    room rather than ending, so every request finishes with the undivided
    deployment's tokens and no import fails.
    """  # noqa: D205
    with deployments.serve(
        merged(OPTIONS, _split(None)),
        calibration=deployments.calibration(),
        **handoffs.schedule(repository),
    ) as server:
        slots = admin.current(server).config.get("max_running_requests", 128)
        admin.revision(
            admin.change(server, {"max_running_requests": slots // 2})
        )
        decoded = _decoded(server.base_url)
        failed = handoffs.failed_imports(server, len(PROMPTS))

    assert failed == 0, "an import failed"
    assert decoded == reference


@pytest.mark.model("qwen3.6")
def test_a_hybrid_model_is_transferred_without_computing_its_prompt(
    repository: Path,
    deployments: Deployments,
):
    with deployments.serve(
        handoffs.HYBRID_OPTIONS, name="hybrid-undivided"
    ) as server:
        reference = handoffs.hybrid_ranked(server.base_url)

    with deployments.serve(
        merged(handoffs.HYBRID_OPTIONS, _split(None)),
        name="hybrid-split",
        calibration=deployments.calibration(),
        **handoffs.schedule(repository),
    ) as server:
        handoffs.assert_transferred_without_prompt(server, reference)


def test_streaming_kv_follow_transfers_multi_chunk_prompt_bit_exact(
    repository: Path,
    deployments: Deployments,
):
    """Multi-chunk prefill (`prompt_tokens > chunked_prefill_size`) streams each
    committed KV block to the decode replica as it commits; the final handoff
    imports only the uncommitted tail, and decode matches an undivided reference
    bit-for-bit with zero failed imports.
    """  # noqa: D205
    multi_chunk_prompt = chat.long_prompt(160)
    chunked_options = merged(
        OPTIONS, {"scheduler_config": {"chunked_prefill_size": 256}}
    )

    def _run_long(base_url: str) -> list[tuple[str, set[str]]]:
        return chat.ranked_tokens(
            chat.complete(
                base_url,
                chat.body(
                    SERVED_MODEL,
                    multi_chunk_prompt,
                    MAX_TOKENS,
                    **chat.GREEDY,
                    **chat.NO_THINKING,
                    logprobs=True,
                    return_tokens_as_token_ids=True,
                ),
            )
        )

    with deployments.serve(chunked_options, name="undivided-chunked") as server:
        ref = _run_long(server.base_url)

    with deployments.serve(
        merged(chunked_options, _split(None)),
        name="split-streaming-follow",
        calibration=deployments.calibration(),
        **handoffs.schedule(repository),
    ) as server:
        got = _run_long(server.base_url)
        failed = handoffs.failed_imports(server, 1)

    assert failed == 0, "an import failed during streaming KV follow"
    assert got == ref
