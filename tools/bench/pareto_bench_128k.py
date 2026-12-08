#!/usr/bin/env python3
"""DeepInfer-aligned 128K + DSpark Decode Pareto benchmark with `/metrics`.

Protocol (aligned with `deepinfer/examples/sweep/run_sweep.sh decode ce-128k
131072 3 0.75`):
  - Context length: 131,072 tokens (shared cached prefix + 4,096 unique
    non-cached suffix per request)
  - Batch sizes: BS = {1, 8, 16, 32, 64, 128}
  - Speculative decoding: nextn = 3, synthetic acceptance length tau = 3.25
    (a = 0.75)
  - Ground-truth steady-state concurrency measurement (identical on vLLM
    0.34.0 and HLSE):
      1. Pre-populate shared prefix + all BS unique 4,096-token suffixes
         (max_tokens=1). The suffixes come from a per-run seed (--suffix-seed,
         random by default), so they are new to the server in every run; the
         prefix is the same in every run.
      2. Fire all BS requests simultaneously with enough output_tokens to
         sustain a >=2s steady-state decode plateau where
         `running_requests == BS` on the server.
      3. Sample server `/metrics` at 10 Hz throughout the wave and measure the
         strict interior of the `running_requests == BS` plateau (trimming
         first & last sample so zero prefill or drain leaks in), intersected
         with the client's all-streaming window [max(first token),
         min(last token)] on the same clock, so a running gauge refreshed less
         often than every step cannot stretch the plateau past the requests:
           - total_tok_s    = d(generation_tokens_total) / dt
           - per_gpu_tok_s  = total_tok_s / num_gpus
           - per_user_tok_s = total_tok_s / BS
           - decode_avg_sps = d(verify_rows) / BS / dt
           - step_ms        = 1000.0 / decode_avg_sps
           - realized_tau   = d(committed_tokens) / d(verify_rows)
      4. Also record client-side ok/errors, TTFT, and overlap diagnostics in
         `raw/bs<N>.jsonl`.

Server metrics read (the method is the same for every system):
  - vLLM: `vllm:num_requests_running`, `vllm:generation_tokens_total`
    and the verification counters `vllm:spec_decode_num_drafts_total`
    and `vllm:spec_decode_num_accepted_tokens_total`.
  - HLSE: the `hlse_*` verification counters, with running requests from
    `hlse_scheduler_running_requests` or the queue gauge `num_requests_running`;
    the draft-token counter gives the drafted tokens per verification row over
    the plateau.
  - SGLang: running requests from the gauge `sglang:num_running_reqs`
    (refreshed every decode log interval), generated tokens from the
    per-step counter `sglang:realtime_tokens_total{mode="decode"}`, and
    decode steps from the per-step counter `sglang:cuda_graph_passes_total`
    (modes `decode_cuda_graph` and `decode_none`, TP rank 0): one step
    verifies one row per running request, so steps play the part of
    vLLM's verification rows. The gauge `sglang:spec_accept_length` is
    reported beside it as a cross-check.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import random
import re
import secrets
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

VOCAB_WORDS = [
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whiskey",
    "xray",
    "yankee",
    "zulu",
    "amber",
    "basalt",
    "cedar",
    "dune",
    "ember",
    "flint",
    "granite",
    "harbor",
    "ivory",
    "jasper",
    "kelp",
    "larch",
    "marble",
    "nebula",
    "onyx",
    "pebble",
    "quartz",
    "ridge",
    "slate",
    "timber",
    "umber",
    "velvet",
    "willow",
    "xenon",
    "yarrow",
    "zenith",
    "acorn",
    "birch",
    "coral",
    "drift",
    "elm",
    "fern",
    "glacier",
    "heath",
    "inlet",
    "juniper",
    "knoll",
    "lagoon",
]

_METRIC_LINE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(?:[^}"]|"(?:[^"\\]|\\.)*")*\})?'
    r"\s+([-+0-9.eE]+)$"
)
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

# Keys under which `parse_prometheus_metrics` keeps the SGLang series the
# plateau reads, selected by label instead of summed over labels.
_SGLANG_RUNNING = "sglang:num_running_reqs"
_SGLANG_DECODE_TOKENS = "sglang:realtime_tokens_total:decode"
_SGLANG_DECODE_STEPS = "sglang:cuda_graph_passes_total:decode"
_SGLANG_ACCEPT_LENGTH = "sglang:spec_accept_length"


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Sum Prometheus metric values by metric name.

    Per-position and label breakdowns are summed together, except for the
    SGLang series the plateau reads, which `_select_sglang` picks by label.
    """
    sums: dict[str, float] = {}
    series: list[tuple[str, dict[str, str], float]] = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _METRIC_LINE.match(line.strip())
        if not m:
            continue
        name, val = m.group(1), float(m.group(3))
        sums[name] = sums.get(name, 0.0) + val
        if name.startswith("sglang:"):
            series.append((name, dict(_LABEL.findall(m.group(2) or "")), val))
    if series:
        sums.update(_select_sglang(series))
    return sums


def _select_sglang(
    series: list[tuple[str, dict[str, str], float]],
) -> dict[str, float]:
    """The SGLang values the plateau reads, each from exactly chosen series.

    Only series without a `priority` label count. Gauges (running requests,
    accept length) must have exactly one such series: more than one raises
    instead of being summed. The decode token counter takes the series with
    `mode="decode"` exactly, and decode steps sum the `decode_cuda_graph`
    and `decode_none` passes of TP rank 0.
    """
    out: dict[str, float] = {}
    plain = [(n, lb, v) for n, lb, v in series if "priority" not in lb]

    for name in (_SGLANG_RUNNING, _SGLANG_ACCEPT_LENGTH):
        vals = [v for n, _, v in plain if n == name]
        if len(vals) > 1:
            raise RuntimeError(f"{name}: {len(vals)} series, expected one")
        if vals:
            out[name] = vals[0]

    decode = [
        v
        for n, lb, v in plain
        if n == "sglang:realtime_tokens_total" and lb.get("mode") == "decode"
    ]
    if len(decode) > 1:
        raise RuntimeError(f"decode token counter: {len(decode)} series")
    if decode:
        out[_SGLANG_DECODE_TOKENS] = decode[0]

    steps = [
        v
        for n, lb, v in plain
        if n == "sglang:cuda_graph_passes_total"
        and lb.get("mode") in ("decode_cuda_graph", "decode_none")
        and lb.get("tp_rank", "0") == "0"
    ]
    if steps:
        out[_SGLANG_DECODE_STEPS] = sum(steps)
    return out


def extract_engine_sample(t: float, m: dict[str, float]) -> dict[str, float]:
    """Normalize vLLM, SGLang, and HLSE Prometheus metrics to one schema."""
    if _SGLANG_RUNNING in m:
        gen_toks = m.get(_SGLANG_DECODE_TOKENS, 0.0)
        return {
            "t": t,
            "running": m[_SGLANG_RUNNING],
            "gen_toks": gen_toks,
            # Verification rows come from decode steps in the analysis.
            "verify_rows": 0.0,
            "accepted": 0.0,
            "committed": gen_toks,
            "steps": m.get(_SGLANG_DECODE_STEPS, 0.0),
            "accept_length": m.get(_SGLANG_ACCEPT_LENGTH, 0.0),
        }
    if "vllm:generation_tokens_total" in m or "vllm:num_requests_running" in m:
        running = m.get("vllm:num_requests_running", 0.0)
        gen_toks = m.get("vllm:generation_tokens_total", 0.0)
        verify_rows = m.get("vllm:spec_decode_num_drafts_total", 0.0)
        accepted = m.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
        committed = verify_rows + accepted
        return {
            "t": t,
            "running": running,
            "gen_toks": gen_toks,
            "verify_rows": verify_rows,
            "accepted": accepted,
            "committed": committed,
        }
    # HLSE Prometheus metrics: `hlse_spec_verify_committed_tokens_total`
    # increments every verification step in real time (whereas
    # `hlse_generation_tokens_total` flushes on request completion), giving
    # exact live step-level token counts inside the running==BS plateau.
    running = max(
        m.get("hlse_scheduler_running_requests", 0.0),
        m.get("num_requests_running", 0.0),
    )
    verify_rows = m.get("hlse_spec_verify_rows_total", 0.0)
    accepted = m.get("hlse_spec_verify_accepted_tokens_total", 0.0)
    committed = m.get("hlse_spec_verify_committed_tokens_total")
    if committed is None:
        committed = verify_rows + accepted
    draft_tokens = m.get("hlse_spec_verify_draft_tokens_total")
    if committed > 0.0:
        gen_toks = committed
    else:
        gen_toks = m.get(
            "hlse_generation_tokens_total",
            m.get("generation_tokens_total", 0.0),
        )
    return {
        "t": t,
        "running": running,
        "gen_toks": gen_toks,
        "verify_rows": verify_rows,
        "accepted": accepted,
        "committed": committed,
        **({} if draft_tokens is None else {"draft_tokens": draft_tokens}),
    }


def extract_replica_revision(metrics: dict[str, float]) -> int | None:
    """Return the integer HLSE replica revision from parsed `/metrics`."""
    value = metrics.get("hlse_replica_revision")
    return None if value is None else int(round(value))


def compute_prompt_target(
    context_length: int, output_tokens: int
) -> tuple[int, int]:
    """Compute page-aligned `(prompt_target, safe_output_cap)` for a sweep.

    Aligns `prompt_target` to `1024 * k + 12` (129,036 for 128K context) so
    both shared prefix and full prompt fall in `[1024*m, 1024*m+63)` and
    64-token target KV pages + 1,024-token draft KV pages share a boundary.
    """
    max_output_headroom = max(output_tokens, 2048)
    if context_length <= max_output_headroom:
        raise ValueError(
            f"context_length ({context_length}) must exceed "
            f"max(output_tokens, 2048) ({max_output_headroom})"
        )
    aligned_base = ((context_length - max_output_headroom) // 1024) * 1024
    prompt_target = aligned_base + 12
    safe_output_cap = max(output_tokens, context_length - prompt_target - 64)
    return prompt_target, safe_output_cap


def _write_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` via a sibling temporary file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def build_exact_prompts_text(
    tokenizer_path: Path,
    prompt_target: int,
    non_cached_tokens: int,
    max_bs: int,
    template_overhead: int,
    suffix_seed: int,
) -> tuple[str, list[str], int, int]:
    """Build a shared prefix + max_bs unique suffixes in text for chat.

    The prefix is the same in every run, so a server caches it by design.
    The suffixes are drawn from `suffix_seed`, which differs per run, so no
    run finds an earlier run's suffix KV in the server's prefix cache and
    every point's suffix prefill stays non-cached.
    """
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path))

    unit_words: list[str] = []
    for w in VOCAB_WORDS:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            unit_words.append(w)
    if len(unit_words) < 32:
        raise RuntimeError(
            f"Expected >=32 1-token words, got {len(unit_words)}"
        )

    target_prefix_toks = prompt_target - non_cached_tokens - template_overhead
    target_suffix_toks = non_cached_tokens

    def make_exact_text(
        seed: int, target_tokens: int, rng: random.Random | None = None
    ) -> tuple[str, int]:
        # Word `i` of the text: a fixed formula for the prefix, the run's
        # random stream for a suffix (drawn in index order, so the extension
        # below continues the same stream).
        def word(i: int) -> str:
            if rng is not None:
                return unit_words[rng.randrange(len(unit_words))]
            k = seed * 131 + i * 17 + (i // 31) * 7
            return unit_words[k % len(unit_words)]

        n = target_tokens
        words = [word(i) for i in range(n)]
        text = " ".join(words)
        ids = tok.encode(text, add_special_tokens=False)
        while len(ids) > target_tokens:
            excess = len(ids) - target_tokens
            words = words[: -max(1, excess)]
            text = " ".join(words)
            ids = tok.encode(text, add_special_tokens=False)
        idx = n
        while len(ids) < target_tokens:
            need = target_tokens - len(ids)
            for _ in range(need):
                words.append(word(idx))
                idx += 1
            text = " ".join(words)
            ids = tok.encode(text, add_special_tokens=False)
        return text, len(ids)

    prefix_text, prefix_toks = make_exact_text(
        seed=0, target_tokens=target_prefix_toks
    )
    suffixes: list[str] = []
    for r in range(max_bs):
        s_text, _ = make_exact_text(
            seed=1000 + r * 37,
            target_tokens=target_suffix_toks,
            rng=random.Random(f"{suffix_seed}:{r}"),
        )
        suffixes.append(s_text)

    combined_len = len(
        tok.encode(prefix_text + "\n" + suffixes[0], add_special_tokens=False)
    )
    return prefix_text, suffixes, prefix_toks, combined_len


def build_exact_prompts_ids(
    prompt_target: int,
    non_cached_tokens: int,
    max_bs: int,
    suffix_seed: int,
) -> tuple[list[int], list[list[int]]]:
    """Build exact integer token IDs for /v1/completions (no tokenizer).

    The shared prefix is deterministic, cached by the server by design. Each
    suffix is drawn from `suffix_seed` and the request index, so suffixes are
    unique within the run and new to the server in every run (a fixed suffix
    would hit the previous run's suffix KV and turn the non-cached prefill
    into a cache hit). IDs stay in 1,000-30,999, clear of special tokens.
    """
    prefix_len = prompt_target - non_cached_tokens
    prefix_ids = [
        1000 + ((i * 131 + (i // 37) * 19) % 30000) for i in range(prefix_len)
    ]
    suffix_list: list[list[int]] = []
    for r in range(max_bs):
        rng = random.Random(f"{suffix_seed}:{r}")
        suffix_list.append(
            [rng.randrange(1000, 31000) for _ in range(non_cached_tokens)]
        )
    return prefix_ids, suffix_list


async def send_request(
    client: httpx.AsyncClient,
    url: str,
    endpoint: str,
    model: str,
    prompt_payload: Any,
    max_tokens: int,
    req_id: str,
    stream: bool = True,
) -> dict[str, Any]:
    if endpoint == "completions-ids":
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt_payload,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "ignore_eos": True,
            "stream": stream,
        }
    else:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt_payload}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "ignore_eos": True,
            "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    t0 = time.perf_counter()
    events: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    saw_done = False
    err: str | None = None

    try:
        if not stream:
            resp = await client.post(url, json=payload)
            t1 = time.perf_counter()
            if resp.status_code != 200:
                err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            else:
                data = resp.json()
                usage = data.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                saw_done = True
                events.append(t1)
        else:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    snippet = body.decode(errors="replace")[:300]
                    err = f"HTTP {resp.status_code}: {snippet}"
                else:
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            saw_done = True
                            break
                        now = time.perf_counter()
                        obj = json.loads(raw)
                        if obj.get("error"):
                            err = f"SSE error: {obj['error']}"
                            break
                        usage = obj.get("usage")
                        if usage:
                            prompt_tokens = int(
                                usage.get("prompt_tokens") or prompt_tokens
                            )
                            completion_tokens = int(
                                usage.get("completion_tokens")
                                or completion_tokens
                            )
                        choices = obj.get("choices") or []
                        if choices:
                            # Record every SSE choice chunk (even empty text)
                            # so timestamps are complete.
                            events.append(now)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    min_expected = max(1, int(max_tokens * 0.9))
    complete = (
        err is None
        and saw_done
        and (
            completion_tokens >= min_expected
            or (not stream and completion_tokens >= 1)
        )
    )
    if err is None and not complete:
        err = (
            f"Incomplete stream: saw_done={saw_done}, "
            f"completion_tokens={completion_tokens}/{max_tokens}, "
            f"events={len(events)}"
        )
    return {
        "req_id": req_id,
        "ok": complete,
        "error": err,
        "t0": t0,
        "t_end": t_end,
        "ttft_ms": (events[0] - t0) * 1000.0 if events else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "num_events": len(events),
        "first_ev": events[0] if events else None,
        "last_ev": events[-1] if events else None,
    }


async def sample_metrics_loop(
    client: httpx.AsyncClient,
    metrics_url: str,
    stop_evt: asyncio.Event,
    samples: list[dict[str, float]],
    interval_s: float = 0.1,
) -> None:
    while not stop_evt.is_set():
        t_mid = time.perf_counter()
        # Only a failed scrape is skipped; a metrics text the parser rejects
        # (for example a gauge with several series) ends the run loudly.
        try:
            r = await client.get(metrics_url)
        except httpx.HTTPError:
            r = None
        if r is not None and r.status_code == 200:
            t_after = time.perf_counter()
            parsed = parse_prometheus_metrics(r.text)
            t_sample = 0.5 * (t_mid + t_after)
            samples.append(extract_engine_sample(t_sample, parsed))
        try:
            await asyncio.wait_for(stop_evt.wait(), timeout=interval_s)
        except TimeoutError:
            pass


def analyze_metrics_plateau(
    samples: list[dict[str, float]],
    results: list[dict[str, Any]],
    bs: int,
    num_gpus: int,
) -> dict[str, Any]:
    """Compute steady-state throughput & step latency over the BS plateau."""
    ok_reqs = [r for r in results if r["ok"]]
    failed = len(results) - len(ok_reqs)
    if len(ok_reqs) < bs:
        errs = [r.get("error") for r in results if not r["ok"]][:3]
        return {
            "ok": len(ok_reqs),
            "errors": failed,
            "failed": failed,
            "sample_errors": errs,
        }

    # Find longest contiguous run where `running == bs` and tokens advance.
    best_run: list[int] = []
    cur_run: list[int] = []
    for i, s in enumerate(samples):
        if int(round(s["running"])) == bs:
            cur_run.append(i)
            if len(cur_run) > len(best_run):
                best_run = list(cur_run)
        else:
            cur_run = []

    # Client-side all-streaming window [max(first_ev), min(last_ev)]: every
    # request has streamed its first token and none has finished. Its times
    # and the samples' are both time.perf_counter() in this process.
    first_evs = [r["first_ev"] for r in ok_reqs if r["first_ev"] is not None]
    last_evs = [r["last_ev"] for r in ok_reqs if r["last_ev"] is not None]
    client_overlap_s = (
        max(0.0, (min(last_evs) - max(first_evs)))
        if (first_evs and last_evs)
        else 0.0
    )
    if first_evs and last_evs:
        client_lo, client_hi = max(first_evs), min(last_evs)
    else:
        client_lo, client_hi = float("-inf"), float("inf")
    ttfts = sorted(r["ttft_ms"] for r in ok_reqs if r["ttft_ms"] is not None)
    ttft_p50_ms = statistics.median(ttfts) if ttfts else 0.0
    ttft_spread_ms = (max(ttfts) - min(ttfts)) if ttfts else 0.0

    # Keep only samples inside the `running == bs` plateau where `gen_toks`
    # strictly advanced. For engines whose `/metrics` counters flush
    # periodically (e.g. HLSE `report_period`), measuring strictly between
    # counter-jump ticks `[active_run[1], active_run[-1]]` eliminates both
    # startup/prefill contamination (skipped via active_run[0]) and flush
    # aliasing. The plateau is the server's `running == bs` run intersected
    # with the client's all-streaming window: a server gauge refreshed only
    # every few steps (SGLang's, every decode log interval) may still read bs
    # after the first request has finished.
    active_run = [
        idx
        for idx in best_run
        if idx > 0
        and (samples[idx]["gen_toks"] > samples[idx - 1]["gen_toks"])
        and client_lo <= samples[idx]["t"] <= client_hi
    ]
    if len(active_run) >= 6:
        # High-frequency counter updates (e.g. vLLM per-step or 250ms flushes):
        # trim leading and trailing ticks.
        i0, i1 = active_run[2], active_run[-2]
    elif len(active_run) >= 3:
        # Periodic counter updates (e.g. 1s flush): skip the first jump (may
        # include startup) and span jump-to-jump through the last plateau tick.
        i0, i1 = active_run[1], active_run[-1]
    else:
        return {
            "ok": len(ok_reqs),
            "errors": failed,
            "plateau_s": 0.0,
            "plateau_samples": len(active_run),
            "max_running_observed": int(
                max((s["running"] for s in samples), default=0)
            ),
            "client_overlap_s": round(client_overlap_s, 3),
            "ttft_spread_ms": round(ttft_spread_ms, 1),
        }

    s0, s1 = samples[i0], samples[i1]
    dt = s1["t"] - s0["t"]
    d_gen = s1["gen_toks"] - s0["gen_toks"]
    d_rows = s1["verify_rows"] - s0["verify_rows"]
    d_comm = s1["committed"] - s0["committed"]

    if dt <= 0.0 or d_gen <= 0.0:
        return {
            "ok": len(ok_reqs),
            "errors": failed,
            "plateau_s": round(dt, 3),
            "plateau_samples": len(active_run),
            "max_running_observed": int(
                max((s["running"] for s in samples), default=0)
            ),
            "client_overlap_s": round(client_overlap_s, 3),
            "ttft_spread_ms": round(ttft_spread_ms, 1),
        }

    total_tok_s = d_gen / dt
    per_gpu_tok_s = total_tok_s / num_gpus
    per_user_tok_s = total_tok_s / bs
    # SGLang: decode steps stand in for verification rows (bs rows a step).
    d_steps = s1.get("steps", 0.0) - s0.get("steps", 0.0)
    if d_rows > 0:
        realized_tau = d_comm / d_rows
        decode_avg_sps = (d_rows / bs) / dt
        window_steps = d_rows / bs
    elif d_steps > 0:
        realized_tau = d_gen / (d_steps * bs)
        decode_avg_sps = d_steps / dt
        window_steps = d_steps
    else:
        realized_tau = 1.0
        decode_avg_sps = per_user_tok_s
        window_steps = d_gen / bs
    step_ms = 1000.0 / decode_avg_sps if decode_avg_sps > 0 else 0.0
    tpot_ms = 1000.0 / per_user_tok_s if per_user_tok_s > 0 else 0.0

    # Per-interval stability across 100 ms ticks inside the plateau (low rate
    # percentiles correspond to high TPOT latency percentiles).
    tick_rates = []
    for k in range(i0, i1):
        dk_t = samples[k + 1]["t"] - samples[k]["t"]
        dk_g = samples[k + 1]["gen_toks"] - samples[k]["gen_toks"]
        if dk_t > 0.02 and dk_g > 0:
            tick_rates.append((dk_g / dk_t) / bs)
    ordered_rates = sorted(tick_rates)
    tick_tpot_p95_ms = (
        1000.0 / ordered_rates[max(0, int(0.05 * len(ordered_rates)))]
        if ordered_rates
        else tpot_ms
    )
    tick_tpot_p99_ms = (
        1000.0 / ordered_rates[max(0, int(0.01 * len(ordered_rates)))]
        if ordered_rates
        else tpot_ms
    )

    # Reported beside the main figures: SGLang's accept-length gauge (mean
    # over the window, a cross-check of realized_tau) and, for engines with a
    # draft-token counter, the drafted tokens per verification row.
    extra: dict[str, float] = {}
    gauge = [
        samples[k]["accept_length"]
        for k in range(i0, i1 + 1)
        if samples[k].get("accept_length", 0.0) > 0.0
    ]
    if gauge:
        extra["accept_length_gauge_mean"] = round(statistics.fmean(gauge), 3)
    if d_rows > 0 and "draft_tokens" in s0 and "draft_tokens" in s1:
        d_draft = s1["draft_tokens"] - s0["draft_tokens"]
        extra["draft_tokens_per_row"] = round(d_draft / d_rows, 3)

    return {
        **extra,
        "bs": bs,
        "ok": len(ok_reqs),
        "errors": failed,
        "steady_mode": "server_metrics_plateau",
        "plateau_s": round(dt, 3),
        "client_overlap_s": round(client_overlap_s, 3),
        "plateau_samples": i1 - i0,
        "max_running_observed": int(
            max((s["running"] for s in samples), default=0)
        ),
        "ttft_spread_ms": round(ttft_spread_ms, 1),
        "window_steps_mean": round(window_steps, 1),
        "delta_gen_tokens": int(round(d_gen)),
        "delta_verify_rows": int(round(d_rows)),
        "prompt_tokens_p50": int(
            statistics.median(r["prompt_tokens"] for r in ok_reqs)
        ),
        "completion_tokens_p50": int(
            statistics.median(r["completion_tokens"] for r in ok_reqs)
        ),
        "per_user_tok_s": round(per_user_tok_s, 2),
        "per_gpu_tok_s": round(per_gpu_tok_s, 2),
        "total_tok_s": round(total_tok_s, 2),
        "decode_avg_sps": round(decode_avg_sps, 3),
        "realized_tau": round(realized_tau, 3),
        "step_ms": round(step_ms, 3),
        "tpot_ms": round(tpot_ms, 3),
        "tick_tpot_p95_ms": round(tick_tpot_p95_ms, 3),
        "tick_tpot_p99_ms": round(tick_tpot_p99_ms, 3),
        "ttft_p50_ms": round(ttft_p50_ms, 2),
    }


async def run_sweep(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    endpoint = args.endpoint
    base = args.base_url.rstrip("/")
    url = base + (
        "/v1/completions"
        if endpoint == "completions-ids"
        else "/v1/chat/completions"
    )
    metrics_url = base + "/metrics"

    bs_list = [int(x) for x in args.bs.split(",") if x.strip()]
    max_bs = max(bs_list)
    prompt_target, safe_output_cap = compute_prompt_target(
        args.context_length, args.output_tokens
    )

    limits = httpx.Limits(
        max_connections=max_bs + 32, max_keepalive_connections=max_bs + 32
    )
    timeout = httpx.Timeout(connect=30.0, read=1800.0, write=180.0, pool=180.0)

    print(f"[{args.label}] suffix seed {args.suffix_seed}", flush=True)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        if endpoint == "completions-ids":
            prefix_ids, suffix_ids = build_exact_prompts_ids(
                prompt_target, args.non_cached_tokens, max_bs, args.suffix_seed
            )
            prompts: list[Any] = [
                prefix_ids + suffix_ids[i] for i in range(max_bs)
            ]
            print(
                f"[{args.label}] endpoint=/v1/completions (pre-tokenized IDs)"
                f" | prefix={len(prefix_ids)}"
                f" + suffix={args.non_cached_tokens}"
                f" = {len(prompts[0])} prompt toks"
                f" (context_length={args.context_length})",
                flush=True,
            )
        else:
            probe_text = (
                "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
            )
            probe = await send_request(
                client,
                url,
                endpoint,
                args.model,
                probe_text,
                max_tokens=1,
                req_id="probe_tpl",
                stream=False,
            )
            if not probe["ok"]:
                raise RuntimeError(f"Template probe failed: {probe}")
            from transformers import PreTrainedTokenizerFast

            _tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer))
            probe_body = len(_tok.encode(probe_text, add_special_tokens=False))
            tpl_overhead = max(0, probe["prompt_tokens"] - probe_body)
            prefix_text, suffixes, prefix_toks, combined_toks = (
                build_exact_prompts_text(
                    Path(args.tokenizer),
                    prompt_target,
                    args.non_cached_tokens,
                    max_bs,
                    tpl_overhead,
                    args.suffix_seed,
                )
            )
            prompts = [prefix_text + "\n" + suffixes[i] for i in range(max_bs)]
            print(
                f"[{args.label}] endpoint=/v1/chat/completions"
                f" | template_overhead={tpl_overhead}"
                f" | prefix={prefix_toks}"
                f" + suffix={args.non_cached_tokens}"
                f" = {combined_toks} body toks"
                f" (prompt_target={prompt_target},"
                f" context_length={args.context_length})",
                flush=True,
            )

        # Step 1: Cold-warm shared prefix once using prompt[0].
        t_cold0 = time.perf_counter()
        cold = await send_request(
            client,
            url,
            endpoint,
            args.model,
            prompts[0],
            max_tokens=1,
            req_id="warm_prefix_0",
            stream=False,
        )
        t_cold = time.perf_counter() - t_cold0
        if not cold["ok"]:
            raise RuntimeError(f"Cold 128K prefix warmup failed: {cold}")
        print(
            f"[{args.label}] cold 128K prefix warmup OK in {t_cold:.2f}s"
            f" | prompt_tokens={cold['prompt_tokens']}"
            f" ({cold['prompt_tokens'] / t_cold:,.0f} tok/s)",
            flush=True,
        )

        populated = 1
        points: list[dict[str, Any]] = []
        pareto_jsonl = out_dir / "pareto.jsonl"
        pareto_jsonl.write_text("")

        for bs in bs_list:
            prefill_tok_s = None
            if bs > populated:
                t_pf0 = time.perf_counter()
                new_indices = list(range(populated, bs))
                for chunk_start in range(0, len(new_indices), 16):
                    chunk = new_indices[chunk_start : chunk_start + 16]
                    pf_res = await asyncio.gather(
                        *[
                            send_request(
                                client,
                                url,
                                endpoint,
                                args.model,
                                prompts[idx],
                                max_tokens=1,
                                req_id=f"pop_bs{bs}_{idx}",
                                stream=False,
                            )
                            for idx in chunk
                        ]
                    )
                    bad = [r for r in pf_res if not r["ok"]]
                    if bad:
                        raise RuntimeError(
                            f"Suffix populate failed at BS={bs}: {bad[0]}"
                        )
                t_pf = time.perf_counter() - t_pf0
                new_toks = len(new_indices) * args.non_cached_tokens
                prefill_tok_s = new_toks / max(t_pf, 1e-6)
                populated = bs
                print(
                    f"[{args.label}] BS={bs:3d} populated {len(new_indices)}"
                    f" new 4K suffixes in {t_pf:.2f}s"
                    f" ({prefill_tok_s:,.0f} non-cached tok/s)",
                    flush=True,
                )

            # Start at requested output_tokens; the retry loop below scales x1.6
            # whenever plateau_s < 1.8s so fast engines and slow baselines both
            # get clean plateaus.
            out_toks = min(args.output_tokens, safe_output_cap)

            pt: dict[str, Any] | None = None
            raw_rows: list[dict[str, Any]] = []
            for attempt in range(5):
                samples: list[dict[str, float]] = []
                stop_evt = asyncio.Event()
                sampler = asyncio.create_task(
                    sample_metrics_loop(
                        client, metrics_url, stop_evt, samples, interval_s=0.1
                    )
                )
                try:
                    res = await asyncio.gather(
                        *[
                            send_request(
                                client,
                                url,
                                endpoint,
                                args.model,
                                prompts[idx],
                                max_tokens=out_toks,
                                req_id=f"bs{bs}_a{attempt}_r{idx}",
                                stream=True,
                            )
                            for idx in range(bs)
                        ]
                    )
                finally:
                    stop_evt.set()
                    await sampler

                cand = analyze_metrics_plateau(
                    samples, res, bs=bs, num_gpus=args.num_gpus
                )
                cand["attempt"] = attempt
                cand["requested_output_tokens"] = out_toks
                raw_rows = res
                if cand.get("errors", 0) > 0:
                    raise RuntimeError(f"Errors at BS={bs}: {cand}")
                if (
                    cand.get("per_user_tok_s")
                    and cand.get("plateau_s", 0.0) >= 1.8
                ):
                    pt = cand
                    break
                next_out = min(safe_output_cap, int(out_toks * 1.6))
                if next_out == out_toks or attempt == 4:
                    if not cand.get("per_user_tok_s"):
                        raise RuntimeError(
                            f"Could not establish running=={bs} plateau: {cand}"
                        )
                    pt = cand
                    break
                print(
                    f"[{args.label}] BS={bs:3d}"
                    f" plateau_s={cand.get('plateau_s', 0)}s < 1.8s"
                    f" (max_running={cand.get('max_running_observed')},"
                    f" spread={cand.get('ttft_spread_ms')}ms),"
                    f" retrying with output_tokens={next_out}...",
                    flush=True,
                )
                out_toks = next_out

            if pt is None:
                raise RuntimeError(f"No plateau point recorded for BS={bs}")
            pt["context_length"] = args.context_length
            pt["non_cached_tokens"] = args.non_cached_tokens
            pt["nextn"] = args.nextn
            pt["acceptance_rate"] = args.acceptance_rate
            pt["tau_target"] = args.tau
            if prefill_tok_s is not None:
                pt["non_cached_prefill_tok_s"] = round(prefill_tok_s, 1)
            pt["ts"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            points.append(pt)

            _write_atomic(
                raw_dir / f"bs{bs}.jsonl",
                "".join(json.dumps(row) + "\n" for row in raw_rows),
            )
            with pareto_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(pt) + "\n")

            if args.live_pareto_jsonl:
                rev_val = args.revision
                if rev_val is None:
                    try:
                        mr = await client.get(metrics_url)
                        if mr.status_code == 200:
                            mp = parse_prometheus_metrics(mr.text)
                            rev_val = extract_replica_revision(mp)
                        else:
                            print(
                                f"[{args.label}] warning: GET {metrics_url} "
                                f"returned HTTP {mr.status_code} while reading "
                                "hlse_replica_revision",
                                file=sys.stderr,
                                flush=True,
                            )
                    except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                        print(
                            f"[{args.label}] warning: failed reading "
                            f"hlse_replica_revision from {metrics_url}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                live_pt = {
                    "ts": pt["ts"],
                    "revision": rev_val if rev_val is not None else 0,
                    "iter": args.iter or args.label,
                    "label": args.label,
                    "bs": pt["bs"],
                    "per_user_tok_s": pt["per_user_tok_s"],
                    "per_gpu_tok_s": pt["per_gpu_tok_s"],
                    "step_ms": pt["step_ms"],
                    "realized_tau": pt["realized_tau"],
                    "errors": pt["errors"],
                }
                live_path = Path(args.live_pareto_jsonl)
                live_path.parent.mkdir(parents=True, exist_ok=True)
                with live_path.open("a", encoding="utf-8") as lf:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                    try:
                        lf.write(json.dumps(live_pt) + "\n")
                        lf.flush()
                    finally:
                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

            print(
                f"[{args.label}] BS={bs:3d} ok={pt['ok']}/{bs}"
                f" pt={pt['prompt_tokens_p50']}"
                f" out={pt['completion_tokens_p50']}"
                f" plateau={pt['plateau_s']:.2f}s (running=={bs},"
                f" steps={pt['window_steps_mean']:.0f},"
                f" d_toks={pt['delta_gen_tokens']}) |"
                f" sps={pt['decode_avg_sps']:.2f}"
                f" step={pt['step_ms']:.2f}ms"
                f" tau={pt['realized_tau']:.2f} |"
                f" X={pt['per_user_tok_s']:.1f} tok/s/u"
                f"  Y={pt['per_gpu_tok_s']:.1f} tok/s/GPU"
                f" (total={pt['total_tok_s']:.1f} tok/s) |"
                f" TTFT={pt['ttft_p50_ms']:.0f}ms",
                flush=True,
            )

    summary = {
        "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": args.label,
        "system": args.system,
        "model": args.model,
        "endpoint": endpoint,
        "num_gpus": args.num_gpus,
        "context_length": args.context_length,
        "non_cached_tokens": args.non_cached_tokens,
        "input_tokens": args.context_length,
        "output_tokens": args.output_tokens,
        "nextn": args.nextn,
        "acceptance_rate": args.acceptance_rate,
        "tau": args.tau,
        "suffix_seed": args.suffix_seed,
        "cold_128k_prefill_s": round(t_cold, 2),
        "points": points,
    }
    _write_atomic(
        out_dir / "pareto_summary.json",
        json.dumps(summary, indent=2) + "\n",
    )
    print(
        f"[{args.label}] Saved summary -> {out_dir / 'pareto_summary.json'}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True)
    p.add_argument(
        "--endpoint", choices=["chat", "completions-ids"], default="chat"
    )
    default_model = os.environ.get("HLSE_BENCH_MODEL")
    p.add_argument("--model", default=default_model, required=not default_model)
    p.add_argument(
        "--tokenizer",
        default=os.environ.get("HLSE_BENCH_TOKENIZER"),
        help=(
            "Path to tokenizer.json (required for --endpoint chat unless "
            "HLSE_BENCH_TOKENIZER is set)."
        ),
    )
    p.add_argument("--label", required=True)
    p.add_argument("--system", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bs", default="1,8,16,32,64,128")
    p.add_argument("--context-length", type=int, default=131072)
    p.add_argument("--non-cached-tokens", type=int, default=4096)
    p.add_argument("--output-tokens", type=int, default=768)
    p.add_argument("--nextn", type=int, default=3)
    p.add_argument("--acceptance-rate", type=float, default=0.75)
    p.add_argument("--tau", type=float, default=3.25)
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--iter", default=None)
    p.add_argument("--revision", type=int, default=None)
    p.add_argument("--live-pareto-jsonl", default=None)
    p.add_argument(
        "--suffix-seed",
        type=int,
        default=None,
        help="seed of the per-request non-cached suffixes (default: a fresh "
        "random 63-bit value, so no run reuses an earlier run's suffix KV)",
    )
    args = p.parse_args()
    if args.suffix_seed is None:
        args.suffix_seed = secrets.randbits(63)
    if args.endpoint == "chat" and not args.tokenizer:
        p.error(
            "--tokenizer (or HLSE_BENCH_TOKENIZER) is required "
            "for --endpoint chat"
        )
    asyncio.run(run_sweep(args))


if __name__ == "__main__":
    main()
