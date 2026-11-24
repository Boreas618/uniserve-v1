# Serving cost of the ownership checks: protocol

Fixed on 2026-11-30 before any measured run. It answers what EvoServe's ownership checks cost when it serves Qwen3.6-35B-A3B on one GB200: the throughput and latency of EvoServe beside vLLM and SGLang under one workload, the ledger's operations per scheduler step and their host time, and the cost of each decision asked across the WebAssembly boundary. EvoServe has no production mode without its checks, so the checks are measured where they run, and "EvoServe with checks disabled" is derived from the measured step time and the measured check time (section 7), never run. Comparisons are reported, not gated: no acceptance threshold is authorized. Section 10 lists every point this protocol had to resolve and how.

## 1. Assets

| Asset | Value |
| --- | --- |
| Model | Qwen3.6-35B-A3B in BF16, the pinned snapshot `345d467b117d1fd5eda9b879a5988de9ae5f47a7` under `HF_HUB_CACHE=/workspace/dev/uniserve-v1/target/agents/u8/hf-cache-ac981e` (its files are those of `/workspace/models/Qwen3.6-35B-A3B`); every system loads the snapshot directory. `config.json`: 40 layers, full attention every 4th (10 layers, 2 KV heads × 256), 30 gated-delta layers, `mamba_ssm_dtype` float32 |
| Hardware | host `rank-2`: 4 × NVIDIA GB200, Grace CPUs; every point on GPU 0 (`CUDA_VISIBLE_DEVICES=0`, PCI bus order) |
| EvoServe | `target/release/evoserve` and `target/release/evoserve-eval` built by `cargo build --release -p evoserve-cli -p eval` (`MAX_JOBS=8 CARGO_BUILD_JOBS=16`) from one commit, which each run's `build.txt` states with the binaries' digests; deployment `tools/cases/cost/packages/evoserve` (package `serving-cost`): the base's built-in packages (model `qwen36`, schedule `arrival`, the graph runner) |
| vLLM | 0.34.0 (torch `2.14.0+cu130`), environment `/workspace/dev/uniserve-v1/target/agents/cases/envs/vllm-0.34.0`, through `tools/cases/scripts/vllm-serve.sh` |
| SGLang | `refs/sglang` at `505120f0c3` (reported `0.5.24.dev1169+g505120f0c`, torch `2.14.1+cu130`), environment `/workspace/dev/uniserve-v1/target/agents/cases/envs/sglang-ref`, through `tools/cases/scripts/sglang-serve.sh` |
| Harness | `evoserve-eval` of the same build, `plan|run --config tools/cases/cost/profiles.toml <point or suite>` |
| Rows | `tools/cases/cost/make_trace.py` writes 1024 trace rows of 1024 prompt and 1024 output tokens; `tools/cases/memory-shifting/make_prompts.py` (seed 20261130) turns them into chat rows `artifacts/ownership/e2/prompts/fixed-1024-1024.jsonl` (SHA-256 `db77fc06a21fe8babd6432fef811a4fd16da9e7183a9e1ed8ecb89970fc50a06`, trace `7161df39bbf49158cb8b6979e821e175ebd345c580fdec0a76e643383bc61c64`, `manifest.json` beside it) |

## 2. Workload

- Rows: each row is one user message of 1014 words, each word one token, the first two spelling the row's index and the rest drawn from one seeded stream, so every message is unique; with the checkpoint's chat template and its generation prompt (no template arguments, `T_tpl = 10`) each renders to exactly 1024 prompt tokens, which the generator checks row by row. This is a fixed-length synthetic workload in the manner of vLLM's `random` dataset, built from whole tokens so every system sees the same prompt length.
- Requests: `POST /v1/chat/completions`, streamed with `stream_options.include_usage`, `max_completion_tokens = 1024`, `temperature = 0`, `top_p = 1`, `ignore_eos = true`, no logprobs.
- Arrival: a closed loop of `c` streams (`request_rate = inf`, `max_concurrency = c`): each stream sends its next row as soon as its previous request ends, until `num_prompts` rows were sent, in file order. Before a point's window, 8 concurrent requests of the first row complete and are excluded from every metric.
- Points: `c1` (16 requests), `c16` (64), `c64` (256), `c256` (1024): four requests per stream (sixteen at `c = 1`), so each point holds about four generations of its streams. The slice `<system>-slice` is 64 requests at `c = 64`.

## 3. Fixed parameters (every system)

| Parameter | Value | EvoServe | vLLM | SGLang |
| --- | --- | --- | --- | --- |
| Parallelism | one GPU, TP1 | default device | default | default |
| Precision | BF16 weights, activations and KV; FP32 recurrent (SSM) state | checkpoint types (`mamba_ssm_dtype`) | `--mamba-ssm-cache-dtype float32` | `--mamba-ssm-dtype float32` |
| Context | 8192 tokens | `max_model_len = 8192` | `--max-model-len 8192` | `--context-length 8192` |
| Running requests | 256 | `max_running_requests = 256` | `--max-num-seqs 256` | `--max-running-requests 256` |
| Step token budget, prefill chunk | 8192 | `max_num_batched_tokens = 8192`, `chunked_prefill_size = 8192` | `--max-num-batched-tokens 8192` (chunked prefill on, its default) | `--chunked-prefill-size 8192` |
| Prefix cache | off | `prefix_caching = false`, `host_tier = false` | `--disable-prefix-caching` | `--disable-radix-cache` |
| Memory budget | 0.85 of the device | `mem_fraction_static = 0.85` | `--gpu-memory-utilization 0.85` | `--mem-fraction-static 0.85` |
| Speculative decoding | off | no `speculative_config` | none | none |
| CUDA graphs | on, covering decode batches up to 256 | `cuda_graph_config.decode_batch_sizes`: every size to 32, then strides of 8 to 256 (the built-in runner's default rows, whose default ends at 128, carried on to 256); default prefill buckets | default capture sizes: breakable graphs at token counts to 8192, holding decode batches of its 256 sequences | `--cuda-graph-max-bs-decode 256` |
| CPU–GPU overlap | each system's default | `queue_depth = 2` (default) | async scheduling (default) | overlap scheduler (default) |
| Attention and recurrent kernels | each system's default for this model on SM100, recorded per run from its log | built-in kernel package | default backend | default backends |
| Reasoning and tool parsers | Qwen3.6's | the `qwen36` processor | `--reasoning-parser qwen3 --tool-call-parser qwen3_coder` | same |

The servers' full command lines are in `tools/cases/cost/profiles.toml`; every flag name was checked against the `--help` of its environment.

## 4. Order, repetitions and limits

1. Slices: `run.sh <system> slice` for SGLang, vLLM and EvoServe, in that order. Each slice's outputs are read in full before any formal run: the validity checks of section 8, the backends and graph sizes each server logged, EvoServe's cost counters (section 6) and the buffer pool's ledger lines.
2. Formal runs: three repetitions, each system's sweep (`c1`, `c16`, `c64`, `c256` on one server start, `--reuse-deployment`) once per repetition, rotating the order so no system always runs first: `r1` SGLang, vLLM, EvoServe; `r2` vLLM, EvoServe, SGLang; `r3` EvoServe, SGLang, vLLM. Each run's result is read before the next starts.
3. Serial execution: `run.sh` holds `flock -x /workspace/uniserve-v1/specs/gpu-locks/rank-2-measure.lock` from before its host checks until its server's processes are gone, so one server and one harness run at a time on the host, also against other engineers' measurement points, which take the same lock. A run starts only when no GPU of the host runs a process and no other benchmark server or harness runs (a point queued on the lock waits and runs nothing).
4. Limits: a server must be ready within 1800 s. A formal run's wall limit is the slice's measured startup plus three times the sweep's duration predicted from the slice. A run predicted to exceed 15 minutes is inspected every 15 minutes (results so far, GPU and host memory, processes) and stopped on any anomaly.
5. At most one confirmation rerun of a failed run while its cause is unexplained. An invalid run's evidence moves to `artifacts/ownership/e2/superseded/` and never enters a table.
6. Outputs: `artifacts/ownership/e2/<system>/<run>/` (`run` is `slice`, `r1`, `r2` or `r3`), holding the harness bundle of each point (`<system>-<point>/`), the server's log, `harness.log`, `plan.json`, `build.txt`, `host-start.txt` and `host-end.txt`; `artifacts/ownership/e2/summary.md` and `results.json` from `tools/cases/cost/report.py`.
7. The EvoServe sweep is run again on the system that completes the ownership design's implementation (its core in front of the scheduler, the plugin boundary and the device block tables from the ledger), under this protocol unchanged, as `artifacts/ownership/e2/evoserve-final/<run>/`; this protocol's EvoServe runs measure the stated commit.

## 5. Metrics of every system

| Metric | Definition | Source |
| --- | --- | --- |
| `output_throughput` (primary) | output tokens of the point's measured requests over its window, the window running from the first measured request's send to the last one's final event | `<point>/summary.json` `metrics` |
| `total_throughput`, `request_throughput` | (prompt + output) tokens, and completed requests, over the window; tokens by the server's `usage` | same |
| TTFT p50 and p99 | send to the first streamed token, per request | same, `ttft_ms` |
| TPOT p50 and p99 | (end − first token) / (output tokens − 1), per request | same, `tpot_ms` |
| ITL p50 and p99 | the gaps between successive streamed token events, over every request | same, `itl_ms` |

A point's value is the median of its three repetitions, with their minimum and maximum beside it.

## 6. The checks' own cost (EvoServe)

The build counts, on each scheduler's thread, every ledger operation the scheduler performs on the verified core (`backends/engine/src/scheduler/cost.rs`, `core_driver.rs`) and every decision it asks across the WebAssembly boundary (`scheduler/package.rs`), and the buffer pool's thread of the Storage Server counts every input its verified `BufferPool` takes (`backends/storage-server/src/server/sessions/polling.rs`). Each entry is timed by two reads of the monotonic clock around it on its own thread; nothing reads the counts back on the serving path. The scheduler's counts leave with its statistics once a second as counters of the deployment's time series, which `run.sh` scrapes from the deployment's `/metrics` once a second over the server's life (`tools/cases/cost/sample_metrics.py`, `metrics.jsonl` of the run); a point's value is a counter's increase between the scrapes nearest its window's start and end, over the time between those two scrapes. The harness also reads every counter's total just before and after each window (`server_metrics.json`), but with a statement (`CASE WHEN`) that the deployment's SQL evaluator at the measured commit does not parse, so those reads come back empty; `report.py` uses them where they are present:

| Counter (labels) | What it counts |
| --- | --- |
| `evoserve_ledger_operations_total{operation}` | Ledger operations of the scheduler: `arrive` (a request's record admitted and mounted, its demand stated), `admitted` (a reused prefix committed), `step` (the step clock: one per formed step), `check` (one call of a step checked by the core's scheduler before the step holds it), `launch` (the step's answer applied, each accepted call's in-flight bound launched), `finish` (a batch's end), `commit` (a token step committed to its record), `discard` (a request retired), `progress` (a request's verified progress read for the schedule's view; its time is inside the boundary's `views`) |
| `evoserve_ledger_inputs_total{operation}` | The inputs those operations fed the core's `Scheduler` and `Requests` machines (transitions; a `check` is a pure evaluation and feeds none) |
| `evoserve_ledger_seconds_total{operation}` | Their host time |
| `evoserve_boundary_calls_total{call}` | Decisions asked across the boundary: `next` (`Model::next` of one request), `reject`, `pick`, `preempt` (`Schedule`'s), and the host work around them: `views` (the step's queue made: every request's view and the fields the module reads through the base), `answers` (the answers held to the interface: range, membership, uniqueness, budget) |
| `evoserve_boundary_fuel_total{call}` | The fuel the module's calls consumed: WebAssembly instructions executed, host functions excluded (`registry::Registry::take_fuel`) |
| `evoserve_boundary_seconds_total{call}` | Their host time; a call's time is the encoding of its arguments, the call with every crossing it makes back into the base, and the decoding of its answer |

The buffer pool's thread logs `the buffer pool's ledger` every 10 s in which its pool took inputs: the requests taken (`BufferPool::take`), the `completed` words acted on (`advance`) and the clock ticks (`tick`), with the host microseconds of each. Its rates over the lines that lie inside a point's window are reported per second and per step.

From these, for each EvoServe point, with `W` the time between the two scrapes and `S` the increase of `operation="step"` (the scheduler's decisions, a decision that formed no batch included; the batches the device ran are `evoserve_batches_total`):

- step period `T = W / S`, and the batch period `W / batches`;
- ledger operations per step `Σ operations / S` (and by operation), machine inputs per step, and ledger time per step `L = Σ ledger seconds / S`;
- boundary time per step by call and fuel per call; the answer checks' time per step `A = answers seconds / S`;
- the checks' share of the step `(L + A) / T`;
- whether the checks overlap device work: the device stream's busy and idle time over the window (`evoserve_stream_seconds_total{state="busy"|"gap"}`, CUPTI) and the batches' wait in their worker's queue (`evoserve_scheduler_domain_seconds_total{phase="queue"}`): a batch that waited for its worker was formed, checks included, while the device ran the previous one.

## 7. "EvoServe with checks disabled", derived

The checks are the ledger's operations (`L`) and the boundary's answer checks (`A`), which are what a build without the ownership checks would not execute on the scheduler's thread; the decisions themselves (`next`, `reject`, `pick`) and the views they read are the plugin mechanism, not checks, and stay. The derived step time is `T − (L + A)` and the derived output throughput `X · T / (T − (L + A))`, `X` the measured output throughput. Both assume every check lies on the step's critical path, so they bound what removing the checks could gain from above; where the device stream shows no idle time and batches wait for their worker, the checks run while the device computes and removing them would not shorten the step, so the measured throughput is then also the derived one. The summary states both bounds. Uncertainty: the spread of `T`, `L` and `A` over the three repetitions, and the timing's own bias, one clock read per timed entry (measured on the host as the cost of a pair of `Instant::now` reads and stated beside the figures). The fuel meter's own overhead inside WebAssembly execution and the per-instance handle checks are not separated: they are inside the decision calls' times, which bound them. The derived figure is never presented as a measurement.

## 8. Validity checks

A run is valid only if all hold:

1. The harness's validation passes for every point: every request succeeded, carried server `usage`, and ended with `finish_reason = "length"` and `completion_tokens == 1024`.
2. Every request's `usage.prompt_tokens == 1024`.
3. Each point measured exactly its rows, each once, after its 8 warm-up requests.
4. During the run GPU 0 ran only the run's server and no other benchmark server or harness ran on the host (`host-start.txt`, `host-end.txt`, the lock).
5. After the run the server's processes are gone and no GPU of the host holds a process.
6. Each server logged the parameters of section 3 (context, running requests, chunk, prefix cache off, FP32 state, graph sizes covering 256).
7. EvoServe: the cost counters advanced in every point's window, and `operation="step"` is nonzero.

## 9. Parity and disclosed mismatches

- Kernels: each system runs its own attention, gated-delta and MoE kernels, chosen by its defaults for this model on SM100; they are recorded, not equalized. Throughput differences between systems therefore mix kernel quality with scheduling and host overhead; the check cost of section 6 is measured within EvoServe and does not depend on them.
- Batch formation: vLLM computes prompt chunks and decodes in one mixed forward; SGLang runs prefill and decode batches separately by default; EvoServe forms a batch per function and runs them in the same step. Each is the system's default and is kept.
- Vision tower: vLLM's script sets `--limit-mm-per-prompt '{"image":0,"video":0}'`, which skips its multimodal profiling; EvoServe and SGLang load the declared vision tower. No request carries an image.
- vLLM's script sets `--max-logprobs 20`; no request asks for logprobs.
- Graph capture: vLLM's default capture sizes are token counts to 8192 with breakable graphs, which hold its decode batches of up to 256 sequences and its prompt chunks; SGLang's decode graphs are bounded to 256; EvoServe's decode buckets are stated to reach 256, since its built-in runner's default rows stop at 128 (the configuration reference's "the largest decode batch the worker admits is captured" does not hold for them at the measured commit), and its prefill buckets are its defaults (to 8192 tokens, 128 rows).
- Kernel compilation: EvoServe's deployment reserves 16 GiB of host memory for each CUDA compile job (`compile_config.peak_memory.cuda`, default 4 GiB), since a job runs its four compiler processes at once and the built-in kernel package's largest translation unit exceeded the default together. It bounds compilation at startup only and changes nothing that is served.

## 10. Resolutions of what the plan leaves open

| Item | Resolution |
| --- | --- |
| One GPU or TP4 | One GPU. The existing EvoServe–vLLM comparison on Qwen3.6-35B-A3B (TP4, 128K context, MTP with three drafts at a synthetic acceptance rate, prefix-cached long prompts) fixes a speculative workload whose synthetic acceptance only vLLM implements; SGLang has no equivalent, so it cannot serve as the three-way baseline, and speculative decoding stays off for every system. |
| Dataset | Fixed-length synthetic rows (section 2): no ShareGPT copy is on the host's offline Hub cache, and fixed lengths keep the step's composition the same across systems. |
| Endpoint | `/v1/chat/completions`, the harness's text endpoint, for every system; prompt lengths are checked per request by `usage.prompt_tokens`. |
| Concurrency | A closed-loop sweep at 1, 16, 64 and 256 streams: single-stream latency, two intermediate loads and the running-request limit. Poisson arrivals are not run. |
| Allocator call | No allocator plugin is on the serving path at the measured commit (device pages are allocated by the Storage Server's verified `BufferPool` on requests from the engine, section 6); the boundary's decision calls measured are `Model::next` and `Schedule::reject`, `pick` and `preempt`. |
| Ledger scope | The ledger is the verified core's machines on the serving path: the scheduler's `Scheduler` and `Requests` (synchronous on the scheduler's thread) and the Storage Server's `BufferPool` (on its own thread, asynchronous to the step). The engine's native KV bookkeeping (`scheduler/kv/`) and the WebAssembly runtime's per-call handle table are not counted as ledger operations: the first is the native ledger the design removes, the second is inside the boundary's call times. |
| Warm-up | 8 concurrent requests of the first row before each point's window. |
| Time base of the cost counters | The scheduler reports once a second and the scrape runs once a second, so a counter's increase between the two scrapes nearest the window's edges covers the window to within about a second at each edge. The step count `S` comes from the same scrapes, so per-step ratios are unaffected; the step period and the shares use the time between the two scrapes, over which the counted steps ran. The scrape reads the daemon's exposition and adds no work to the scheduler or the device. |

## 11. Amendments

Each amendment below is fixed before the runs it governs. Sections 11.1 to 11.3 change none of the workload, the fixed parameters of section 3, the order and repetitions of section 4, the metrics of section 5 or the validity checks of section 8; the vLLM and SGLang runs `r1` were measured before them and stay valid, since none of them touches what those runs measure. Section 11.4 changes only the tooling of later runs; section 11.5 changes one EvoServe option and is measured as a distinct run.

### 11.1 The measured EvoServe commit and its decision boundary

Every EvoServe run of this protocol from `r1` on (the first EvoServe `r1` was interrupted, section 4 item 5) measures one commit of the tree whose scheduler lends its schedule decisions as branded candidates and picks (`evoserve::decision`, each `reject`, `pick` and `preempt` called through the interface's stub under a share of the schedule's mount point) and asks the core's scheduler for each call of a step (`Scheduler::judge`) before the step's decision (`Scheduler::decide`). The counters of section 6 keep their names and are read the same way, with these meanings at that commit:

| Counter label | Meaning at the measured commit |
| --- | --- |
| `operation="check"` | The core's judgement of one call of a step against the candidates it lends (a pure evaluation: it feeds no input); `operation="launch"` holds the step's decision, counted as one input of the core's scheduler |
| `call="reject"`, `call="pick"`, `call="preempt"` | The decision with its lend, the call, and the read-back of its picks; a position of no candidate or named twice is refused inside the call, so its check is inside these times |
| `call="answers"` | The check of `pick`'s answer against what no type states (a running request on the group that holds it, no request beyond its `pending()`, the step within its budget); `reject` and `preempt` have no check of their own |
| `call="route"` (new) | The engine process's routing decision of one request (`Schedule::pick` lent the request and the serving slots, once for the replica that computes its prompt and once for the one that generates), counted by the process and reported with the first scheduler's statistics after it; a decision of the plugin mechanism, not a check |

Section 7's checks stay the ledger's operations (`L`) and `call="answers"` (`A`); `route`, like `next`, `reject` and `pick`, is the plugin mechanism and stays in the derived step. "EvoServe with checks disabled" stays derived: the measured commit has no configuration that serves without the core's checks, and a switch that removed them would be a build that serves differently from the system measured, not a configuration of it.

### 11.2 The harness reads the deployment's counter totals from its exposition

Section 6 says the harness's reads of every counter's total before and after a window come back empty. At the measured commit the harness reads them from the deployment's Prometheus exposition at `/metrics` (`tools/eval/src/runtime/telemetry.rs`): summed with SQL over the store's `stats` table (`/admin/query`), the same totals made the deployment's query package read every retained bucket of every series, which on this model (10,240 routed-token series, one per layer and expert) exceeded the package's budget within about a minute of load. The first EvoServe `r1` stalled after its `c1` point on that reading, which the build of that run left unanswered, and a reuse sweep of two small points on the measured commit failed its second point's reading (`artifacts/ownership/e2/diagnosis/`). `server_metrics.json` of each point therefore holds the window's counter deltas from the exposition, which leaves out the routed-token series; the cost figures of sections 6 and 7 still come from `metrics.jsonl`, the 1 Hz scrape of the same exposition.

### 11.3 EvoServe's prefill graphs at the measured commit

Section 9 states EvoServe's default prefill buckets as reaching 8192 tokens and 128 rows. The server log of every EvoServe run (the slice, `r1`, `r2` and `r3`) shows the default prefill buckets captured to 8192 tokens and 256 rows (8, 16, 32, 64, 128 and 256 rows): section 9's row figure was misstated. No setting changes: the package states no prefill bucket, and every run measured the same defaults.

### 11.4 The measurement lock and the evaluator's tooling (2026-11-30, after the formal points of this protocol; it governs only runs from this amendment on)

The launcher no longer assumes the lock's path: it takes the host's measurement lock that `EVOSERVE_MEASURE_LOCK` names through `tools/cases/scripts/measure_lock.sh`, through its caller's descriptor when it runs under `flock -x LOCK`, and `evoserve-eval run` takes the same lock through the descriptor it inherits instead of a lock of its own in the temporary directory, so every launcher of a host and the evaluator form one lock domain. On this protocol's measurement host the variable names the lock the formal points held, `specs/gpu-locks/<host>-measure.lock` of the measuring checkout. The evaluator also records the launch's shareable provenance apart from its configuration (environment values only of `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER` and a server's `publish_environment`; other variables by name), sends a point's requests to the client endpoint a readiness record reports, and acts on a change with `phase` only while that phase is active. Workload, load, metrics, windows and pass criteria are unchanged.

### 11.5 EvoServe's forward batch bounded by the running requests

Section 3 bounds every system's running requests at 256. vLLM's `--max-num-seqs 256` and SGLang's `--max-running-requests 256` bound both the requests the server holds and the requests one forward computes, so their decode batches reach 256. EvoServe states the two bounds apart: `max_running_requests = 256` bounds the requests it holds, and `scheduler_config.max_batch` bounds the calls of one forward batch, by default 128, which the package of the EvoServe runs `slice` to `r3` above leaves unstated. At `c = 256` those runs decode at most 128 of the 256 running requests in a batch (124.7 to 127.9 decode calls per completed decode batch over the point's window in `r1` to `r3`, `evoserve_scheduler_domain_calls_total{domain="decode",status="completed"}` over `evoserve_scheduler_domain_completed_batches_total{domain="decode"}` of `metrics.jsonl`), so each request decodes about every other step, where vLLM and SGLang decode all 256 in one forward.

From this amendment on, the package states `max_batch = 256`, the other systems' bound on the requests of one forward. The decode graphs already reach 256 rows (section 3), and the bound is not reached at `c <= 64`, where no batch holds more than 64 calls. Nothing else changes: the workload, the other parameters of section 3, the points, the metrics of sections 5 to 7 and the validity checks of section 8 are those above.

The amended package is measured as a distinct run of EvoServe: `artifacts/ownership/e2/evoserve-batch256/evoserve/<run>/`, a `slice` and then `r1`, `r2` and `r3`, serially, on the host and GPU of section 1 under its measurement lock (section 4 item 3), with the summary and `results.json` of `report.py` in `artifacts/ownership/e2/evoserve-batch256/`. These runs measure the build of the commit that records this amendment; its binaries are built from the sources of `6feedd546`, which differ from the commit of section 11.1 (`82d0fa862`) by later commits, among them three that lower the scheduler's host time per step. The vLLM and SGLang runs `r1` to `r3` are not repeated: they are the distinct run's baselines, measured on the same host, GPU and environments at an earlier time, not interleaved with it. E2's EvoServe runs `slice` to `r3` stay in `artifacts/ownership/e2/evoserve/` and in `summary.md` as the measurement of the default bound; neither set replaces the other. A validity check is added for these runs: the cost counters of the point `c256` show more than 128 decode calls per completed decode batch. The run of section 4 item 7 uses the amended package.
