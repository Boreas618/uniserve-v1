# Memory-shifting end-to-end throughput: protocol

Fixed on 2026-11-30 before any measured run. It measures the shifting workload (a long-document-heavy phase and a short-chat-heavy phase alternating, with nothing cleared between phases) end to end on one GB200: SGLang's unified memory against EvoServe's arena with the `slab` allocator and, as a control, `bands`. Comparisons are reported, not gated: no acceptance threshold is authorized. Section 9 lists every point the fixed parameters leave open and how this protocol resolves it.

## 1. Assets

| Asset | Value |
| --- | --- |
| Model | `/workspace/models/Qwen3.6-35B-A3B`, BF16 weights (`config.json`: 40 layers, full attention every 4th, 10 attention layers of 2 KV heads × 256; 30 gated-delta layers, 16 key and 32 value heads × 128, convolution kernel 4; `mamba_ssm_dtype` float32) |
| Hardware | host `rank-3`: 4 × NVIDIA GB200 (189,471 MiB each), 956 GB host memory, 144 CPUs; every point on GPU 2 (section 9) |
| SGLang | `refs/sglang` at `505120f0c3` (reported version `0.5.24.dev1169+g505120f0c`), environment `/workspace/dev/uniserve-v1/target/agents/cases/envs/sglang-ref` (torch `2.14.1+cu130`) |
| Harness | `tools/eval` (last changed in `667bd8cc9`), `cargo build --release -p eval` → `target/release/evoserve-eval plan|run --config tools/cases/memory-shifting/profiles.toml <point>` |
| Traces | `tools/cases/memory-shifting/make_trace.py` (writing to `artifacts/memory-design/`): `shifting.jsonl` (seed 20261129, SHA-256 `7a274c6b7e963a588fae3cdb35dae83766b942f333de7c1c96626c93aebc3d63`), `shifting-1.jsonl` (seed 1, `50bfae21827856789f74dd62877fa12d814d6bb83547f10d22bdcc5ff1a8d91d`), `shifting-2.jsonl` (seed 2, `87e24ce4e0f85a741a514da4f29ad6aa45930125f177743d6eb35bdcefccf788`), `shifting-3.jsonl` (seed 3, `18203c9a8c3d91070271769db4059304bf0597c8d24567186d6e66c9a9f8434a`); regenerating each with its seed reproduces it byte for byte |

## 2. Workload

- Each trace: 1800 requests, six phases of 300 alternating long-heavy (80% long) and short-heavy (20% long); long prompts 8192–16384 tokens with outputs 512–2048, short prompts 128–1024 with outputs 64–512, all whole 64-token pages.
- Rows: `tools/cases/memory-shifting/make_prompts.py` turns trace row *i* into one chat row: a single user message of `prompt − T_tpl` words, each one token, the first two spelling *i* (so every message is unique) and the rest drawn from one seeded stream; `output_len = output`. `T_tpl` is the template overhead measured by the script: the checkpoint's `chat_template.jinja` with its generation prompt and no template arguments renders `<|im_start|>user\n` + message + `<|im_end|>\n<|im_start|>assistant\n<think>\n`, `T_tpl = 10`. The script checks for every row that the message is `prompt − 10` tokens and the rendered prompt exactly `prompt` tokens, and writes `artifacts/memory-design/e2e/prompts/<trace>.jsonl` and `manifest.json` (SHA-256 of every input and output).
- Requests: `POST /v1/chat/completions`, streamed with `stream_options.include_usage`, `max_completion_tokens = output`, `temperature = 0`, `top_p = 1`, `ignore_eos = true`, no logprobs, no template arguments.
- Arrival: `request_rate = inf` with no concurrency cap: after one warm-up request (row 0's message, completed before the window and excluded from every metric) the harness submits all 1800 rows at once in file order. The replay's queue holds ≥ 172 waiting requests at every printed step, so first-come-first-served admission follows file order up to the order in which simultaneous connections reach the server, which is the same mechanism for both systems.

## 3. Fixed parameters (both systems)

| Parameter | Value |
| --- | --- |
| Parallelism | one GPU, TP1 |
| Precision | BF16 weights and KV, FP32 recurrent (SSM) state |
| Page | 64 tokens |
| Context | 32768 |
| Running requests limit | 1024 |
| Chunked prefill | 8192 tokens |
| Prefix cache | off |
| Host tier | off |
| Speculative decoding | off (no `speculative_config`) |
| CUDA graphs | on (each system's default capture) |
| Sampling | greedy, `ignore_eos` |
| Arena | 8,523,776,000 B |

## 4. SGLang points

The `sglang` server of `tools/cases/memory-shifting/profiles.toml`, through `tools/cases/scripts/sglang-serve.sh` with `EVOSERVE_CASES_ENV=tools/cases/memory-shifting/env.sh` (the baseline environment with `SGLANG=…/envs/sglang-ref`):

```
CUDA_VISIBLE_DEVICES=2 SGLANG_LOG_LAZY_COMPACTION_STATS=1 MAX_MODEL_LEN=32768 \
python -m sglang.launch_server --model-path /workspace/models/Qwen3.6-35B-A3B \
  --served-model-name Qwen3.6-35B-A3B --host 0.0.0.0 --port 18796 \
  --context-length 32768 --mem-fraction-static 0.85 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --enable-unified-memory --max-total-tokens 262144 --max-mamba-cache-size 48 \
  --page-size 64 --disable-radix-cache --schedule-policy fcfs \
  --chunked-prefill-size 8192 --max-running-requests 1024 --enable-metrics
```

Every flag name was checked against `python -m sglang.launch_server --help` of this environment. Attention and linear-attention backends are SGLang's defaults for this model and GPU under unified memory; the run records which it chose, with the logged arena bytes. If the logged arena differs from 8,523,776,000 B, EvoServe's `arena_bytes` is set to SGLang's logged value before any measured EvoServe point.

## 5. EvoServe points (WP10b)

- Deployment `memory-shifting-slab`: `slab::register(256)`, `kv_cache_config.arena_bytes = 8523776000` (or SGLang's logged value, section 4), `prefix_caching = false`, `max_queued_requests` and `max_concurrent_requests` ≥ 2048, the section 3 parameters.
- Control `memory-shifting-bands`: the same deployment with `bands`.
- The same rows (`prompts/<trace>.jsonl`, checked against `manifest.json`), the same harness binary source and the same `load` and `sampling` tables as the SGLang points, on the same GPU index, each point from a fresh deployment.

## 6. Metrics and their sources

| Metric | Definition | Source |
| --- | --- | --- |
| `output_throughput` (primary) | output tokens of the 1800 measured requests / window, the window running from the first request's send to the last request's final event | `<point>/summary.json` `metrics` |
| `total_throughput` | (prompt + output tokens) / window, both by the server's `usage` | same |
| `request_throughput` | completed requests / window | same |
| Retractions (SGLang) | increase over the window of `sglang:num_retracted_requests_total`, the cumulative counter (`sglang:num_retracted_reqs` is a gauge of the latest retraction's count and is recorded beside it); cross-checked against the sum of `#retracted_reqs` in the scheduler's `KV cache pool is full. Retract requests.` log lines | `metrics.jsonl`, server log |
| Lazy-compaction moved bytes (SGLang) | Σ over sub-pools of `moves` in the `[lazy-stats FINAL sub=…]` line × that sub-pool's `entry_bytes_per_page` (its `Band(…) ready` line). `moves` counts the pages `Band._flush` copied, opportunistic and urgent; a float sub-pool's relocations are not in it, so the log's sub-pool list is checked to hold no float | server log |
| Running requests (SGLang) | `sglang:num_running_reqs` sampled once a second over the window: mean and peak; beside it the scheduler's decode-batch `#running-req` | `metrics.jsonl`, server log |
| EvoServe memory counters | preemptions, `evoserve_allocator_moved_bytes_total`, `evoserve_allocator_refusals_total`, mean running | the bundle's `server_metrics.json` |
| Arena bytes, backends, effective running limit | the `[unified-memory-pool] KVArena … total_bytes=… (=N B)` line; the resolved `attention_backend`, `linear_attn_backend` and related server arguments; the `max_running_requests` SGLang derives | server log |

`metrics.jsonl` is written by `tools/cases/memory-shifting/sample_metrics.py`, which scrapes the server's `/metrics` (and the host's load average) once a second from before the server is ready until it stops; it observes only. The window in its samples is the harness's window placed on the wall clock: `run.json`'s `started_at` plus the first measured send and the last measured final event (the harness's run clock starts a moment after `started_at`, once it has loaded the rows). Each sample holds until the next; means are weighted by that time. The placement must agree with the samples within 3 s: the last sample showing a request running lies within 3 s of the window's end, and the burst's first queued sample does not precede the window's start by more than 3 s.

Amendment (recorded during the first formal point, before any of its results were read): the first rule located the window from the samples alone (first sample with two or more requests running or queued to the last with one running). While SGLang receives the 1800-request burst, its `/metrics` endpoint does not answer within the sampler's 5 s timeout, so the first ~50 s of the window have no samples and that rule would start the window late. The window is therefore placed by the harness's records as above; the sampled quantities (running count, retraction counter, load) and every harness metric are unchanged.

## 7. Validity checks

A point is valid only if all hold; an invalid point's evidence moves to `artifacts/memory-design/e2e/superseded/` and never enters a table.

1. The harness's validation passes: every request succeeded, carried server `usage`, and finished with `finish_reason = "length"` and `completion_tokens == output`.
2. Every request's `usage.prompt_tokens == prompt` of its row.
3. Exactly the point's rows were measured (1800, or 64 for the slice), each once, one warm-up request before them.
4. The logged arena is 8,523,776,000 B (else section 4's rule applies before EvoServe runs).
5. During the point GPU 2 runs only the point's server and no other benchmark server or harness runs on the host.
6. After the point the server's processes are gone and GPU 2 holds no process.
7. The window's placement on the wall clock agrees with the samples within 3 s (section 6).

## 8. Order and limits

1. Slice: the first 64 rows of `shifting.jsonl` (point `sglang-slice`), whose outputs are read in full before any formal point: checks 1–7, the arena line, the backends, the lazy-stats lines and the retraction counter.
2. Formal points serially, each from a fresh server start, one server and one harness at a time: `sglang-shifting`, `sglang-shifting-1`, `sglang-shifting-2`, `sglang-shifting-3`. The plan's full order per seed is SGLang → slab → bands; the EvoServe points follow when WP1–WP9 land.
3. Limits: a server must be ready within 1800 s. A formal point's wall limit is three times the window predicted from the slice's total-token throughput and the trace's total tokens, plus the slice's measured startup; a point that reaches it is stopped and invalid. A point predicted to exceed 15 minutes is inspected every 15 minutes (results so far, GPU and host memory, processes) and stopped on any anomaly.
4. At most one confirmation rerun of a failed point while its cause is unexplained.
5. Raw outputs of SGLang's points: `artifacts/memory-design/e2e/sglang/<trace>/` (the harness bundle `<point>/`, `server-logs/<point>.log`, `metrics.jsonl`, `point.json`).

## 9. Resolutions of what the plan leaves open

| Item | Resolution |
| --- | --- |
| GPU index | The plan writes `CUDA_VISIBLE_DEVICES=0`. On this host GPUs 0 and 1 carry other work and GPU 3 is reserved, so every point of both systems runs on GPU 2, the same GB200 model. The plan's "nothing else on the GPUs" holds for GPU 2; work on GPUs 0 and 1 and other host processes are outside this protocol's control and the host's load average is recorded at each point's start. |
| Exact prompt lengths | Both servers' `/v1/completions` accept token-id prompts (EvoServe `backends/engine/src/process/chat.rs` `lower_completion`, `PromptInput::Tokens`; SGLang `CompletionRequest.prompt: List[int]`), but the harness's text task posts only to `/v1/chat/completions` (`tools/eval/src/spec/mod.rs`, `TaskName::endpoints`) and the harness is outside this work package. The rows are therefore chat rows of exact-length text, as the plan states, validated per request by `usage.prompt_tokens` (check 2). |
| Template | The checkpoint's default rendering with no `chat_template_kwargs` (generation prompt ends `<think>\n`), `T_tpl = 10`. Both servers render the same `chat_template.jinja`; output tokens are counted from `usage` whether they stream as reasoning or content. |
| Retraction metric name | The plan's `sglang:num_retracted_reqs` is a gauge at this commit; the counter is `sglang:num_retracted_requests_total` (section 6). |
| `--enable-metrics` | Added: SGLang exposes its counters only with it. It changes no scheduling or memory decision. |
| Remaining server options | `sglang-serve.sh`'s fixed options: `--mem-fraction-static 0.85` (the arena is fixed by `--max-total-tokens`; the fraction only bounds the budget), Qwen3.6's reasoning and tool-call parsers (output parsing only; EvoServe's Qwen3.6 processor parses `<think>` as well). |
| Lazy-stats cadence | `SGLANG_LOG_LAZY_COMPACTION_STATS_INTERVAL_SEC` at its default (30 s); the totals come from the final line SGLang writes when it stops. |
| Running count | The plan's "sampled running count" is the 1 Hz sample of `sglang:num_running_reqs` over the window (section 6). |
| Warm-up | One request of row 0's message, the harness's `warmup_requests = 1`. |

## 10. Amendments

Each amendment is recorded before the runs it governs; where one conflicts with an earlier section, the amendment holds.

1. Sampled window (recorded during the first formal attempt, before any of its results were read): the window is placed on the wall clock by the harness's records, as section 6 states, because SGLang's `/metrics` does not answer while it receives the burst.
2. Harness client (2026-11-30): the first formal attempt, `sglang-shifting` on `rank-3` GPU 2, is invalid. The harness's HTTP client aborted 145 long requests (bodies of 84–107 KB) 30.5 s after sending them, when reqwest's default TCP user timeout of 30 s expired while SGLang's front end had not yet read them; the server never received them. Its evidence and the reproduction of the mechanism are in `artifacts/memory-design/e2e/superseded/sglang-shifting-20261130T0646Z-client-tcp-user-timeout/`. From `73a22f9c8` on, the harness sets no TCP user timeout and each request is bounded by the point's `request_timeout_s`; every formal point runs a harness built from a commit that contains it.
3. Host and order (2026-11-30, before any valid formal point): the formal points run on the dedicated, otherwise idle host `rank-2`, GPU 0 (`CUDA_VISIBLE_DEVICES=0`), instead of interleaved per seed. SGLang's four points run first, serially in the order `sglang-shifting`, `-1`, `-2`, `-3`, each from a fresh server start and each one's result read before the next starts. EvoServe's `slab` and `bands` points run later on the same host and GPU, and the SGLang point of seed 20261129 is rerun beside them as a drift check. Host load (the one-minute load average) is recorded per point, in `host-start.txt`, `host-end.txt` and every sample of `metrics.jsonl`. This replaces the host and GPU of sections 1 and 9 and the per-seed interleaving of section 8. Before the formal points, the 64-row slice runs once on `rank-2` GPU 0 (`artifacts/memory-design/e2e/sglang/slice-rank-2/`) to probe the new host and fill its compile caches; it is not a formal point.
4. The measurement lock and the evaluator's tooling (2026-11-30, after the formal points of this protocol; it governs only runs from this amendment on). The launcher no longer assumes the lock's path: it takes the host's measurement lock that `EVOSERVE_MEASURE_LOCK` names through `tools/cases/scripts/measure_lock.sh`, through its caller's descriptor when it runs under `flock -x LOCK`, and `evoserve-eval run` takes the same lock through the descriptor it inherits instead of a lock of its own in the temporary directory, so every launcher of a host and the evaluator form one lock domain. On this protocol's measurement host the variable names the lock the formal points held, `specs/gpu-locks/<host>-measure.lock` of the measuring checkout. The evaluator also records the launch's shareable provenance apart from its configuration (environment values only of `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER` and a server's `publish_environment`; other variables by name), sends a point's requests to the client endpoint a readiness record reports, and acts on a change with `phase` only while that phase is active. Workload, load, metrics, windows and pass criteria are unchanged.
