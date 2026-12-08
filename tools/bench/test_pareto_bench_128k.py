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

pytestmark = pytest.mark.unit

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
    assert "tick_tpot_p95_ms" in point
    assert "tick_tpot_p99_ms" in point
    assert point["tick_tpot_p99_ms"] >= point["tick_tpot_p95_ms"]
    for obsolete in (
        "overlap_s",
        "throughput_per_gpu",
        "tpot_p50_ms",
        "tpot_p99_ms",
        "itl_p50_ms",
    ):
        assert obsolete not in point


def test_hlse_metrics_and_replica_revision_extraction():
    text = (
        "hlse_scheduler_running_requests 16\n"
        "hlse_spec_verify_rows_total 100\n"
        "hlse_spec_verify_accepted_tokens_total 225\n"
        "hlse_spec_verify_committed_tokens_total 325\n"
        "hlse_spec_verify_draft_tokens_total 300\n"
        'hlse_replica_revision{replica="0"} 42\n'
    )
    parsed = pb.parse_prometheus_metrics(text)
    sample = pb.extract_engine_sample(1.5, parsed)
    assert "engine" not in sample
    assert sample["running"] == 16.0
    assert sample["verify_rows"] == 100.0
    assert sample["committed"] == 325.0
    assert sample["gen_toks"] == 325.0
    assert sample["draft_tokens"] == 300.0
    assert pb.extract_replica_revision(parsed) == 42

    fallback = pb.parse_prometheus_metrics(
        "hlse_scheduler_running_requests 4\nhlse_generation_tokens_total 88\n"
    )
    sample_fb = pb.extract_engine_sample(2.0, fallback)
    assert sample_fb["gen_toks"] == 88.0
    assert pb.extract_replica_revision(fallback) is None

    # Legacy uniserve_* metrics are not read.
    legacy = pb.parse_prometheus_metrics(
        "uniserve_scheduler_running_requests 8\n"
        "uniserve_replica_revision 7\n"
        "uniserve_generation_tokens_total 50\n"
    )
    sample_legacy = pb.extract_engine_sample(3.0, legacy)
    assert sample_legacy["running"] == 0.0
    assert sample_legacy["gen_toks"] == 0.0
    assert pb.extract_replica_revision(legacy) is None


def test_compute_prompt_target_alignment_and_validation():
    prompt_target, safe_cap = pb.compute_prompt_target(131072, 768)
    assert prompt_target == 129036
    assert safe_cap == 1972

    with pytest.raises(ValueError, match="context_length"):
        pb.compute_prompt_target(2048, 768)
