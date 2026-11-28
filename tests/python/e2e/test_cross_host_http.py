"""A worker group over two hosts starts whole and survives a lost rank.

A tensor group of two ranks over two hosts starts with the KV cache its GPUs'
quotas hold: once warm, each rank gives back the cache segments its warm
process leaves no room for, the second host's included, before any rank
reserves its warm process in its quota, and the deployment serves.

Qwen3 is served by a tensor group of two ranks: rank 0 on this host, whose main
process holds the scheduler, and rank 1 on a second host, whose main process is
a peer that registers with the scheduler node over the peer channel and runs
every batch the scheduler sends it (`docs/architecture.md`, The channel). The
deployment keeps a standby (``worker_config.standby``): once it serves, the
daemon's failure-domain rules start a second main process on each host, one
standby epoch over the same two hosts, which parks.

While a long greedy count streams, the second host's serving main process is
killed. Its connection's close ends the scheduler node's process too, the
domain's standbys are promoted together, and the request continues on the
promoted epoch: it migrates after every token it generated, and the client
reads one uninterrupted stream, which matches the count asked again afterwards.

The second host is the run's peer host (``--peer-host``,
:mod:`evoserve_testing.remote`); without one the test is skipped. The
deployment's package lists both hosts by their host names, this host first
(:func:`evoserve_testing.deployments.two_hosts`), so the leader accepts the
second host's daemon at its join port, and the second host's daemon serves
the same package there and joins it (``Deployments.follower``). The case
needs one free GPU on each host: the leased one here and the first of the
second host, whose deployment's daemon is told apart from other processes of
the user there by the runtime directory it serves under.
"""

from __future__ import annotations

import httpx
import pytest
from evoserve_testing import admin, chat
from evoserve_testing.assets import CHECKPOINTS
from evoserve_testing.deployments import Deployments, Follower, two_hosts
from evoserve_testing.packages import merged
from evoserve_testing.remote import RemoteHost

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

NAME = "qwen3-cross-host"
# Tokens the client reads before the second host's rank is killed.
EARLY_TOKENS = 64

#: The count, greedy and with each token's logprob, whose tokens a stream
#: and a later response compare.
COUNT = chat.body(
    NAME,
    "Count from 1 to 5000, separated by commas and spaces. "
    "Write only the numbers.",
    16384,
    logprobs=True,
    return_tokens_as_token_ids=True,
    **chat.GREEDY,
    **chat.NO_THINKING,
)

#: The command line of a main process, which the second host's daemon starts
#: as the ``engine`` command of its own image.
ENGINE_COMMAND = "engine --launch"

#: How long the standby epoch over both hosts takes to park, in seconds
#: (scaled): it starts as the deployment's engines did, but maps the weights
#: the serving epoch holds instead of loading them, and captures the same few
#: graphs.
STANDBY_S = 1800.0

#: How long the stream may wait for its next line, in seconds (scaled):
#: across the kill, until the promoted standbys serve the migrated request.
KILL_GAP_S = 1800.0


def _kill_serving_peer(host: RemoteHost, follower: Follower) -> None:
    """Kill the second host's serving main process: the oldest main process
    the deployment's daemon there started, since the standby beside it
    started after it served.

    The leader's admin API lists its own node's processes alone, so the
    process is named by its command line on the second host, among the
    children of the daemon that serves the package under `follower`'s
    runtime directory: other processes of the user there are not the case's.
    """  # noqa: D205
    daemon = host.run(
        "pgrep", "--oldest", "--full", f"serve {follower.runtime}/"
    ).split()[0]
    host.run(
        "pkill",
        "-KILL",
        "--oldest",
        "--parent",
        daemon,
        "--full",
        ENGINE_COMMAND,
    )


#: A short greedy count, whose numbers a served group writes.
SHORT_COUNT = chat.body(
    NAME,
    "Count from 1 to 20, separated by commas and spaces. "
    "Write only the numbers.",
    256,
    **chat.GREEDY,
    **chat.NO_THINKING,
)


def test_a_group_over_two_hosts_starts_with_its_whole_cache(
    deployments: Deployments, peer_host: RemoteHost
):
    config = merged(
        two_hosts(peer_host),
        {
            "model": CHECKPOINTS["qwen3"].model,
            "served_model_name": NAME,
            # Rank 0 on this host and rank 1 on the second, the KV cache as
            # large as each GPU's quota holds: no arena is stated.
            "tensor_parallel_size": 2,
            "device_config": {"worker_hosts": [peer_host.name]},
            "chat_config": {"reasoning_parser": "none"},
        },
    )
    with (
        deployments.serve(config, serving=False) as server,
        deployments.follower(peer_host, server),
    ):
        response = chat.complete(
            server.base_url, SHORT_COUNT, server.scaled(chat.COMPLETION_S)
        )

    numbers = [part.strip() for part in chat.content(response).split(",")]
    assert numbers[:20] == [str(number) for number in range(1, 21)], response


def test_a_group_over_two_hosts_promotes_its_standby_when_a_hosts_rank_is_lost(
    deployments: Deployments, peer_host: RemoteHost
):
    config = merged(
        two_hosts(peer_host),
        {
            "model": CHECKPOINTS["qwen3"].model,
            "served_model_name": NAME,
            # Rank 0 on this host and rank 1 on the second: the shorthand
            # spreads the group's ranks over this host and the hosts after
            # it in equal blocks.
            "tensor_parallel_size": 2,
            "device_config": {"worker_hosts": [peer_host.name]},
            # Few captured graphs, so that the standby epoch parks soon, and
            # a small KV cache.
            "kv_cache_config": {"arena_bytes": 3 << 30},
            "chat_config": {"reasoning_parser": "none"},
            "cuda_graph_config": {
                "prefill_token_sizes": [512],
                "decode_batch_sizes": [1, 2, 4, 8],
            },
            "worker_config": {"standby": True},
        },
    )
    streamed: list[str] = []
    usage = None
    with (
        deployments.serve(config, serving=False) as server,
        deployments.follower(peer_host, server, killed=True) as follower,
    ):
        # The standby epoch over both hosts parked with its graphs: the
        # leader states its launch generations once it parked.
        server.wait_until(
            lambda: admin.replica(server).standby,
            STANDBY_S,
            "the deployment reported no parked standby",
        )
        before = admin.replica(server)
        with httpx.stream(
            "POST",
            f"{server.base_url}/v1/chat/completions",
            json=chat.stream_options(COUNT),
            timeout=server.scaled(KILL_GAP_S),
        ) as response:
            response.raise_for_status()
            killed = False
            for line in response.iter_lines():
                tokens, line_usage, done = chat.stream_tokens(line)
                if done:
                    break
                streamed.extend(tokens)
                usage = line_usage or usage
                if not killed and len(streamed) >= EARLY_TOKENS:
                    _kill_serving_peer(peer_host, follower)
                    killed = True
        response = chat.complete(
            server.base_url, COUNT, server.scaled(chat.COMPLETION_S)
        )
        reference = [
            entry["token"]
            for entry in response["choices"][0]["logprobs"]["content"]
        ]
        after = admin.replica(server, after=admin.now(server))

    # The domain's standby epoch serves now, rather than an engine launched
    # anew, and the request continued on it where the kill stopped it.
    assert after.generation == before.standby[0], (before, after)
    assert streamed == reference
    assert usage == response["usage"]
