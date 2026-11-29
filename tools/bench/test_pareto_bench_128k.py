"""Plateau measurement of the 128K Pareto script on an SGLang-cadence series.

SGLang refreshes its running-requests gauge only every decode log interval
(40 steps) while its decode token and step counters advance every step. Once
the first request of a wave finishes, the gauge can still read the full
concurrency for up to 40 steps, so a plateau taken from the gauge alone
includes steps with fewer running requests and under-reads per-user
throughput. Intersecting it with the client's all-streaming window removes
that bias; these tests check the measured rates against the simulated truth.
"""

import importlib.util
import random
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "pareto_bench_128k", Path(__file__).with_name("pareto_bench_128k.py")
)
pb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pb)

BS = 64
STEP_S = 0.0317  # one decode step
TAU = 2.4  # tokens committed per request and step
LOG_EVERY = 40  # SGLang's decode log interval: gauges refresh every 40 steps


def _wave(phase: float, seed: int = 0):
    """Samples and client results of one simulated SGLang decode wave.

    All BS requests stream from t = 0; before that, half of them decode (the
    previous point's tail). Requests finish at random times in [6 s, 12 s].
    Metrics are sampled every 100 ms with an offset of `phase`, the gauges
    holding the value of their last refresh.
    """
    rng = random.Random(seed)
    finish = sorted(rng.uniform(6.0, 12.0) for _ in range(BS))
    t, gen, steps, k = -1.0 + phase, 0.0, 0.0, 0
    gauge_running, gauge_accept = 0.0, 0.0
    events = []
    while t < finish[-1]:
        running = BS // 2 if t < 0 else sum(1 for f in finish if f > t)
        gen += running * TAU
        steps += 1
        k += 1
        if k % LOG_EVERY == 0:
            gauge_running, gauge_accept = float(running), TAU
        events.append((t, gen, steps, gauge_running, gauge_accept))
        t += STEP_S

    samples, j = [], 0
    for n in range(int(13.0 / 0.1)):
        ts = -1.0 + n * 0.1 + 0.037
        while j + 1 < len(events) and events[j + 1][0] <= ts:
            j += 1
        _, g, s, r, a = events[j]
        rank = 'tp_rank="0"'
        text = (
            f"sglang:num_running_reqs{{{rank}}} {r}\n"
            f'sglang:realtime_tokens_total{{mode="decode",{rank}}} {g}\n'
            f'sglang:realtime_tokens_total{{mode="prefill_compute",{rank}}} 9\n'
            f"sglang:spec_accept_length{{{rank}}} {a}\n"
            f"sglang:cuda_graph_passes_total"
            f'{{mode="decode_cuda_graph",{rank}}} {s}\n'
        )
        metrics = pb.parse_prometheus_metrics(text)
        samples.append(pb.extract_engine_sample(ts, metrics))

    results = [
        {
            "ok": True,
            "error": None,
            "first_ev": 0.0,
            "last_ev": f,
            "ttft_ms": 50.0,
            "prompt_tokens": 129036,
            "completion_tokens": 1536,
        }
        for f in finish
    ]
    return samples, results


@pytest.mark.parametrize("phase", [i * 0.127 for i in range(10)])
def test_sglang_cadence_plateau_matches_truth(phase):
    samples, results = _wave(phase)
    point = pb.analyze_metrics_plateau(samples, results, bs=BS, num_gpus=8)

    # Tokens per verification are exact when every step of the window had
    # all BS requests running; a step after the first finish lowers them.
    assert point["realized_tau"] == pytest.approx(TAU, rel=1e-9)
    # The rates are read from counters that advance in whole steps, so each
    # end of the window may be off by one step: their relative error is
    # bounded by two steps over the steps in the window.
    bound = 2.0 / point["window_steps_mean"]
    truth_user = TAU / STEP_S
    assert abs(point["per_user_tok_s"] / truth_user - 1.0) <= bound
    assert abs(point["step_ms"] / (STEP_S * 1000.0) - 1.0) <= bound
