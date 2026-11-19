"""The host tier keeps a prompt's KV blocks across a restart of the engine.

Qwen3 responds to a long prompt twice, the engine process is replaced, and
the prompt is asked once more. Every full block the first response fills is
committed under its key, and the scheduler's write policy stores it to the
host tier (``specs/buffer-pool.md`` §13, ``specs/scheduler-design.md``
§4.4): a host block of the deployment's buffer pool, which the daemon serves
on a thread of its own, so it outlives the engine process. The second
response pins the blocks on the device, and the prompt tokens it states as
cached are the prompt's reuse limit (:mod:`uniserve_testing.caching`). The
next engine's admission finds every one of them in the buffer pool: it
reuses as many tokens as the second response did, and both compute the last
tokens over the same cached keys and values, so they decode the same greedy
tokens.

- An engine process killed is replaced by the daemon, and the replacement
  loads the prompt's blocks.
- An engine that stops at an epoch change, the prompt responded with one
  token, ends with the step that fills its blocks, and no batch follows it:
  the copies its stores need are sent to the executor in a batch of their
  own (``specs/buffer-pool.md`` §10), and the copies still in flight when it
  drains are given their grace time (§20). The next epoch's engine, whose
  device regions hold no block, loads them all the same: it reuses as many
  tokens as the same prompt asked again on it, once its own response put
  every block on the device.
"""

from __future__ import annotations

import os
import signal

import pytest
from uniserve_testing import admin, chat, updates
from uniserve_testing.assets import CHECKPOINTS
from uniserve_testing.caching import cached_tokens
from uniserve_testing.deployments import Deployments
from uniserve_testing.packages import merged
from uniserve_testing.servers import Server

pytestmark = [pytest.mark.e2e, pytest.mark.gpu, pytest.mark.model("qwen3")]

#: The deployment each case starts, and the model name it serves: the
#: live-update profile (:data:`uniserve_testing.updates.PROFILE`), whose few
#: graphs start an epoch's engine in about a minute and whose device cache
#: leaves room for an epoch change's target beside the serving engine.
SERVED_MODEL = "qwen3-host-kv-cache"
MAX_TOKENS = 32
# About five thousand tokens of records, then a question about them.
PROMPT = chat.long_prompt(260)
#: How long the daemon takes to serve again once an engine process was
#: killed, in seconds: a new process loads the checkpoint and captures its
#: graphs.
RELAUNCH_S = 600


def _ask(base_url: str, prompt: str, max_tokens: int) -> dict:
    """The greedy response to `prompt` of at most `max_tokens` tokens, each
    reported by its token id, so that two responses compare token for token.
    """  # noqa: D205
    return chat.complete(
        base_url,
        chat.body(
            SERVED_MODEL,
            prompt,
            max_tokens,
            **chat.GREEDY,
            logprobs=True,
            return_tokens_as_token_ids=True,
        ),
    )


def _replace_the_engine(server: Server) -> None:
    """Kill the engine process that serves and return once the daemon serves
    the deployment from the process it started in its place.
    """  # noqa: D205
    killed = admin.serving_engine(server)["pid"]
    os.kill(killed, signal.SIGKILL)

    def replaced() -> bool:
        try:
            serving = admin.serving_engine(server)
        except (AssertionError, ValueError):
            return False
        return (
            serving["pid"] != killed
            and admin.replica(server).state == "serving"
        )

    server.wait_until(replaced, RELAUNCH_S, "no engine replaced the killed one")


def test_a_replaced_engine_loads_a_prompts_blocks_from_the_host_tier(
    deployments: Deployments,
):
    config = merged(
        updates.PROFILE,
        {
            "model": CHECKPOINTS["qwen3"].model,
            "served_model_name": SERVED_MODEL,
        },
    )
    with deployments.serve(config, name=SERVED_MODEL) as server:
        cold = _ask(server.base_url, PROMPT, MAX_TOKENS)
        warm = _ask(server.base_url, PROMPT, MAX_TOKENS)
        _replace_the_engine(server)
        loaded = _ask(server.base_url, PROMPT, MAX_TOKENS)

    # Cold, nothing is cached; warm, every reusable block is pinned on the
    # device; replaced, every one is found in the buffer pool.
    reusable = cached_tokens(warm)
    assert reusable > 0, warm["usage"]
    assert cached_tokens(cold) == 0, cold["usage"]
    assert cached_tokens(loaded) == reusable, loaded["usage"]
    assert chat.ranked_tokens(loaded)
    assert chat.ranked_tokens(loaded) == chat.ranked_tokens(warm)


def test_a_stopping_engine_stores_its_last_blocks_to_the_host_tier(
    deployments: Deployments,
):
    config = merged(
        updates.PROFILE,
        {
            "model": CHECKPOINTS["qwen3"].model,
            "served_model_name": SERVED_MODEL,
        },
    )
    with deployments.serve(config, name=SERVED_MODEL) as server:
        first = _ask(server.base_url, PROMPT, 1)
        # The serving engine drains and stops as the next epoch serves.
        changed = admin.revision(admin.change(server, updates.epoch_change(1)))
        assert changed["effect"] == "epoch", changed
        loaded = _ask(server.base_url, PROMPT, 1)
        # The prompt asked again finds every block on the device, which the
        # loaded response either loaded or computed: its cached tokens are
        # the prompt's reuse limit.
        repeated = _ask(server.base_url, PROMPT, 1)

    reusable = cached_tokens(repeated)
    assert reusable > 0, repeated["usage"]
    assert cached_tokens(first) == 0, first["usage"]
    assert cached_tokens(loaded) == reusable, loaded["usage"]
    assert chat.ranked_tokens(loaded) == chat.ranked_tokens(first)
