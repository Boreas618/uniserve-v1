"""The ``layout`` controller selects parallel layouts by running concurrency.

The deployment serves ``tests/deployments/layout``, which registers
``controllers::layout`` over two parallel layouts ``(TP=2, DP=1)`` and
``(TP=1, DP=2)`` and one running-request boundary ``[4.0]`` (dividing load into
range ``0`` below 4 running requests and range ``1`` at 4 or more).

Because ``controllers::layout`` reads and modifies ``tensor_parallel_size`` and
``data_parallel_size``, the deployment describes its layout with those two
options and switches via ordinary zero-downtime epoch updates while the daemon
persists the controller's ``hlse::Checkpointable`` soft state across every
epoch replacement.

Acceptance flow:

1. At low concurrency (range ``0``, 1 active request), the controller measures
   the initial layout, explores the unmeasured layout once, and publishes
   ``hlse_layout_tokens_per_second`` gauges for both ``(2, 1)`` and ``(1, 2)``
   at ``range="0"``.
2. When concurrency crosses the boundary into range ``1`` (6 concurrent
   requests), the controller measures the serving layout, explores the other
   layout once, converges the epoch update with zero interrupted requests, and
   publishes ``hlse_layout_tokens_per_second`` gauges for both layouts at
   ``range="1"``.
3. When concurrency returns to range ``0`` a second time, the controller
   reuses its persisted records directly (at most one switch to the already
   measured winner, never re-exploring either layout).
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from hlse_testing import admin, chat, packages
from hlse_testing.assets import CHECKPOINTS
from hlse_testing.deployments import Deployments
from hlse_testing.packages import Config, merged
from hlse_testing.servers import Server

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.gpu,
    pytest.mark.gpus(2),
    pytest.mark.model("qwen3"),
]

#: Served model name for the layout controller E2E deployment.
NAME = "layout-controller"

#: Gauge metric emitted by ``controllers::layout`` per ``(tp, dp, range)``.
THROUGHPUT_GAUGE = "hlse_layout_tokens_per_second"

#: Maximum time to wait for one exploration/measurement phase (scaled), in s.
PHASE_S = 600.0

#: Observation window after returning to range 0 to verify no re-exploration.
SETTLE_S = 25.0

#: Prompt kept running across controller windows and epoch switches.
STREAM_PROMPT = (
    "Count from 1 to 800, separated by commas and spaces. "
    "Write only the numbers."
)

Record = Callable[[str, object], None]


def _layout_crate(repository: Path) -> dict[str, Any]:
    """Build the deployment crate spec for ``tests/deployments/layout``."""
    main = repository / "tests" / "deployments" / "layout" / "src" / "main.rs"
    return {
        "dependencies": {
            "hlse": {"path": str(repository / "sdk" / "hlse")},
            "controllers": {
                "path": str(packages.package_dir(repository, "controllers"))
            },
        },
        "main": main.read_text(),
    }


def _options() -> Config:
    """Initial ``(TP=2, DP=1)`` deployment options for the 2-GPU test."""
    return {
        "model": CHECKPOINTS["qwen3"].model,
        "served_model_name": NAME,
        "tensor_parallel_size": 2,
        "data_parallel_size": 1,
        "max_model_len": 16384,
        "kv_cache_config": {"arena_bytes": 3 << 30},
        "chat_config": {"reasoning_parser": "none"},
        "update_config": {"trial": "5s"},
        "cuda_graph_config": {
            "prefill_token_sizes": [512],
            "decode_batch_sizes": [1, 2, 4, 8],
        },
    }


def _measured_layouts(
    server: Server, *, after: int, range_index: int
) -> dict[tuple[str, str], float]:
    """Return ``{(tp, dp): throughput}`` recorded for ``range_index``."""
    samples = admin.gauge(
        server,
        THROUGHPUT_GAUGE,
        after=after,
        range=str(range_index),
    )
    found: dict[tuple[str, str], float] = {}
    for sample in samples:
        tp = sample.labels.get("tensor_parallel_size")
        dp = sample.labels.get("data_parallel_size")
        if tp is not None and dp is not None:
            found[(tp, dp)] = sample.value
    return found


def _layout_revisions(server: Server, *, after: int) -> list[admin.Event]:
    """Return all converged revisions submitted by ``layout`` after `after`."""
    return [
        event
        for event in admin.events(
            server, "revision", after=after, submitter="layout"
        )
        if event.fields.get("result") == "converged"
    ]


class _LoadDriver:
    """Maintains a fixed number of concurrent chat completions until stopped.

    Every request must succeed cleanly across controller-driven epoch switches;
    any HTTP or transport failure is captured and raised when the phase ends.
    """

    def __init__(self, server: Server, concurrency: int) -> None:
        self._server = server
        self._concurrency = concurrency
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.completed = 0
        self.errors: list[str] = []
        self._pool = ThreadPoolExecutor(max_workers=concurrency)
        self._futures = [
            self._pool.submit(self._worker) for _ in range(concurrency)
        ]

    def _worker(self) -> None:
        body = chat.body(
            NAME,
            STREAM_PROMPT,
            256,
            temperature=0,
            **chat.NO_THINKING,
        )
        timeout = self._server.scaled(chat.COMPLETION_S)
        while not self._stop.is_set():
            try:
                response = chat.complete(self._server.base_url, body, timeout)
                content = chat.content(response)
                if not content:
                    with self._lock:
                        self.errors.append("empty completion response")
                else:
                    with self._lock:
                        self.completed += 1
            except Exception as exc:  # noqa: BLE001
                if self._stop.is_set():
                    break
                with self._lock:
                    self.errors.append(f"{type(exc).__name__}: {exc}")
                return

    def stop(self) -> None:
        self._stop.set()
        for future in self._futures:
            future.result()
        self._pool.shutdown(wait=True)
        assert not self.errors, (
            f"requests failed during layout switch: {self.errors}"
        )
        assert self.completed > 0, "load driver completed no requests"


def _wait_both_measured(
    server: Server,
    *,
    after: int,
    range_index: int,
    driver: _LoadDriver,
) -> dict[tuple[str, str], float]:
    """Wait until both ``(2, 1)`` and ``(1, 2)`` have gauges in range."""
    expected = {("2", "1"), ("1", "2")}
    deadline = time.monotonic() + server.scaled(PHASE_S)
    while True:
        assert not driver.errors, (
            f"request failed while measuring range {range_index}: "
            f"{driver.errors}"
        )
        try:
            measured = _measured_layouts(
                server, after=after, range_index=range_index
            )
        except TimeoutError:
            measured = {}
        if expected.issubset(measured):
            return measured
        assert time.monotonic() < deadline, (
            f"layout controller did not measure both {sorted(expected)} in "
            f"range {range_index} within {PHASE_S}s; saw {measured}"
        )
        time.sleep(2.0)


def test_layout_controller_explores_switches_and_reuses_persisted_records(
    deployments: Deployments,
    repository: Path,
    record_property: Record,
) -> None:
    """Layout controller explores unmeasured ``(tp, dp)`` pairs once per
    concurrency range, switches without interrupting active requests, publishes
    ``hlse_layout_tokens_per_second`` gauges, and reuses persisted records when
    load returns to a previously measured range.
    """  # noqa: D205
    config = merged(_options())
    with deployments.serve(
        config,
        name="layout",
        **_layout_crate(repository),
    ) as server:
        start = admin.now(server)

        # Phase 1: low concurrency (range 0, < 4 running requests).
        low_first = _LoadDriver(server, concurrency=1)
        try:
            range0_measured = _wait_both_measured(
                server, after=start, range_index=0, driver=low_first
            )
            revisions_after_range0 = _layout_revisions(server, after=start)
        finally:
            low_first.stop()

        assert revisions_after_range0, (
            "layout controller must submit an epoch switch to explore range 0"
        )

        # Phase 2: high concurrency (range 1, >= 4 running requests).
        high = _LoadDriver(server, concurrency=6)
        try:
            range1_measured = _wait_both_measured(
                server, after=start, range_index=1, driver=high
            )
            revisions_after_range1 = _layout_revisions(server, after=start)
        finally:
            high.stop()

        assert len(revisions_after_range1) > len(revisions_after_range0), (
            "layout controller must submit an epoch switch when crossing "
            "into range 1"
        )

        # Phase 3: return to low concurrency (range 0) a second time — must
        # reuse persisted records with at most one switch to the measured
        # winner (never re-exploring both layouts).
        before_return = len(revisions_after_range1)
        low_second = _LoadDriver(server, concurrency=1)
        try:
            time.sleep(server.scaled(SETTLE_S))
            revisions_after_return = _layout_revisions(server, after=start)
        finally:
            low_second.stop()

        # Verify `/metrics` Prometheus exposition includes the controller gauge.
        metrics_response = httpx.get(
            f"{server.base_url}/metrics", timeout=server.scaled(10.0)
        )
        metrics_response.raise_for_status()
        metrics_text = metrics_response.text

    additional_on_return = len(revisions_after_return) - before_return
    record_property(
        "observed",
        json.dumps(
            {
                "range0_measured": {
                    f"tp{tp}_dp{dp}": val
                    for (tp, dp), val in sorted(range0_measured.items())
                },
                "range1_measured": {
                    f"tp{tp}_dp{dp}": val
                    for (tp, dp), val in sorted(range1_measured.items())
                },
                "revisions_after_range0": len(revisions_after_range0),
                "revisions_after_range1": len(revisions_after_range1),
                "additional_revisions_on_return": additional_on_return,
            }
        ),
    )

    assert all(val >= 0.0 for val in range0_measured.values()), range0_measured
    assert all(val >= 0.0 for val in range1_measured.values()), range1_measured
    assert additional_on_return <= 1, (
        "returning to already-measured range 0 must reuse persisted records "
        f"instead of re-exploring; got {additional_on_return} extra revisions"
    )
    assert THROUGHPUT_GAUGE in metrics_text, (
        f"/metrics did not expose {THROUGHPUT_GAUGE}"
    )
