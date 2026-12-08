"""Subprocess helper commands executed inside Dynamo's Python environment.

Extracted from inline strings in ``test_dynamo_worker_http.py`` so static
linting and formatting check them directly.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time


async def _run_planner(
    namespace: str, decodes: list[int], wait_s: float
) -> None:
    from dynamo._core import DistributedRuntime, VirtualConnectorCoordinator

    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "etcd", "tcp", event_plane="zmq"
    )
    try:
        planner = VirtualConnectorCoordinator(runtime, namespace, 1, wait_s, 5)
        await planner.async_init()
        for decode in decodes:
            await planner.update_scaling_decision(None, decode)
            decision = planner.read_state()
            ended = time.monotonic() + wait_s
            acknowledged = await planner.is_scaling_ready()
            while not acknowledged and time.monotonic() < ended:
                await asyncio.sleep(1)
                acknowledged = await planner.is_scaling_ready()
            print(
                json.dumps(
                    {
                        "decision_id": decision.decision_id,
                        "num_decode_workers": decision.num_decode_workers,
                        "acknowledged": acknowledged,
                    }
                ),
                flush=True,
            )
    finally:
        runtime.shutdown()


async def _run_router(
    namespace: str,
    block_size: int,
    model: str,
    tokens: list[int],
    wait_s: float,
    joined_s: float,
) -> None:
    from dynamo._core import DistributedRuntime, KvRouter, KvRouterConfig

    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "etcd", "tcp", event_plane="zmq"
    )
    try:
        endpoint = runtime.endpoint(f"{namespace}.backend.generate")
        router = KvRouter(endpoint, block_size, KvRouterConfig())
        before = await router.get_overlap_scores(tokens)
        # The router's subscriber is admitted at the worker's next flush, at
        # most a report period (1 s) after it dials; ZMQ delivers a subscriber
        # only what is published after it joined.
        await asyncio.sleep(joined_s)
        stream = await router.generate(
            tokens,
            model,
            stop_conditions={"max_tokens": 2},
            sampling_options={"temperature": 0.0},
        )
        async for _ in stream:
            pass
        ended = time.monotonic() + wait_s
        after = await router.get_overlap_scores(tokens)
        while (
            not any(w["device_blocks"] for w in after["workers"])
            and time.monotonic() < ended
        ):
            await asyncio.sleep(0.5)
            after = await router.get_overlap_scores(tokens)
        print(json.dumps({"before": before, "after": after}), flush=True)
    finally:
        runtime.shutdown()


def main(argv: list[str]) -> int:
    """Dispatch ``planner`` or ``router`` helper command."""
    mode = argv[0]
    if mode == "planner":
        asyncio.run(
            _run_planner(
                argv[1],
                [int(n) for n in argv[2].split(",")],
                int(argv[3]),
            )
        )
        return 0
    if mode == "router":
        asyncio.run(
            _run_router(
                argv[1],
                int(argv[2]),
                argv[3],
                [int(t) for t in argv[4].split(",")],
                float(argv[5]),
                float(argv[6]),
            )
        )
        return 0
    raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
