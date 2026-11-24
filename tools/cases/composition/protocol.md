# Composed schedules: protocol

Fixed on 2026-11-30 before any measured run. It answers whether two schedules composed by EvoServe's `hierarchical` schedule decide without conflicting, and how good their decisions are, against one schedule deciding the same workload alone: one composition divides the replicas by role (one schedule for the prefill replica, one for the decode replica, `specs/ownership.md` §4.7), the other by tenant. Conflict has a pass criterion (section 7): none. Decision quality is reported, not gated: no acceptance threshold is authorized.

## 1. Assets

| Asset | Value |
| --- | --- |
| Model | Qwen3.6-35B-A3B in BF16, the pinned snapshot `345d467b117d1fd5eda9b879a5988de9ae5f47a7` of `HF_HUB_CACHE=/workspace/dev/uniserve-v1/target/agents/u8/hf-cache-ac981e`, loaded from its snapshot directory (`model_dir`); no speculative decoding. Qwen3.6 hands a request off between replicas with its gated delta state (`docs/configuration.md`, Replicas), so the experiment needs no other model |
| Hardware | Two NVIDIA GB200 of one host, one replica each. Formal runs: host `rank-2`, GPUs 0 and 1, each run holding `flock -x /workspace/uniserve-v1/specs/gpu-locks/rank-2-measure.lock` from before its checks until its processes are gone. Slices: two free `rank-3` GPUs under their `rank-3-<gpu>.lock`, or `rank-2` under the measure lock when no two `rank-3` GPUs are free |
| Binaries | `evoserve` and `evoserve-eval` of `cargo build --release -p evoserve-cli -p download -p eval` of one clean commit, `CARGO_TARGET_DIR=/workspace/dev/uniserve-v1/target/agents/e4e5`; every run records the commit and the binaries' SHA-256 (`host-start-<selection>.txt`) |
| Host-local caches | The deployment's `XDG_CACHE_HOME` (`/var/tmp/evoserve-e4e5/cache`), its kernel modules' root (`compile_config.writable_root = /var/tmp/evoserve-e4e5/modules`) and the tree's compile environment (`backends/compile/python/.venv`, a link to `/var/tmp/evoserve-e4e5/compile-venv`) lie on the serving host's own disk: the shared file system refuses the compile environment's large files. They change nothing a run serves |
| Transfer calibration | `evoserve storage-server calibrate` measured on the run's GPUs before each start into `/var/tmp/evoserve-e4e5/calibration-e4.json`, which `storage_config.transfer_calibration` names: a handoff's pages move between the replicas by the Transfer Server, which copies by it |
| Rows | `make_rows.py` (this directory) over `../memory-shifting/make_prompts.py`, `SEED = 20261130`: `/workspace/dev/uniserve-v1/artifacts/cases/prompts/composition/tenants.jsonl` (SHA-256 `4a2e338f402ffdfeec211cee1cb24ac1d3e81629699d3a8e86ba1277a87eee93`) and `alone.jsonl` (`49c599e105cec7eed8082e49203c123907aa9314c011f2d20dcc2133d1d74ba8`), `manifest.json` beside them |
| Harness | `evoserve-eval run --config tools/cases/composition/profiles.toml <selection>` through `run_point.sh` |

## 2. Workload

Two tenants share the deployment, each named by the cache salt its requests carry (`cache_salt`, from which the base derives the request's isolation key):

| Tenant | Share of requests | Prompt tokens | Output tokens | Service level objective (per request) |
| --- | ---: | ---: | ---: | --- |
| `interactive` | 0.75 | 512 | 128 | TTFT ≤ 450 ms and TPOT ≤ 40 ms |
| `batch` | 0.25 | 3072 | 512 | TTFT ≤ 2000 ms and TPOT ≤ 200 ms |

- The service level objectives are MLPerf Inference's for its LLM server scenarios (v5.0, Llama-2-70B): the interactive scenario's 450 ms to the first token and 40 ms per output token, and the server scenario's 2 s and 200 ms. They are an industry contract fixed before any run, not derived from this deployment's latencies; MLPerf states them at the 99th percentile, and this protocol applies them to each request, as DistServe's SLO attainment does (Zhong et al., OSDI 2024: the share of requests that meet both objectives).
- Rows: 2400, the tenant of each drawn in arrival order by `random.Random(20261130)` with the shares above (1768 `interactive`, 632 `batch`); every message is unique words of one token each, rendering to exactly its prompt tokens through the checkpoint's chat template (`make_prompts.py`). Each measured point sends every row once, in file order.
- Requests: `POST /v1/chat/completions`, streamed with usage, `max_completion_tokens` the row's output tokens, `temperature = 0`, `top_p = 1`, `seed = 42`, `ignore_eos = true`, the row's `cache_salt`.
- Arrivals: open loop, Poisson at the point's rate (`request_rate`, seeded by the load's `seed = 42`), no concurrency bound; before each point, 8 concurrent requests of its first row complete and are excluded.
- Rates: `low` = 0.35 and `high` = 0.70 of the capacity, each rounded to 0.1 request per second. The capacity is the request throughput of the `calibration` point (section 5): a closed loop of 256 streams (both replicas' `max_running_requests`) over the same rows, on the single schedule. It is measured once, before any formal point, and recorded with the rates as an amendment (section 11); `profiles.py --capacity` writes the formal points with them.

## 3. Deployments

`packages.py` writes three packages named `e4-composition` that differ only in `src/main.rs`; their `[dependencies]` are the interface crate and `packages/schedules/arrival` and `packages/schedules/hierarchical` of the tree under test, with the tree's `Cargo.lock`.

| Option | Value |
| --- | --- |
| `model_dir`, `served_model_name` | section 1, `Qwen3.6-35B-A3B` |
| `max_model_len` | 8192 |
| `max_running_requests` | 128 per replica |
| `data_parallel_size`, `worker_groups` | 2 replicas: `model-0` on `cuda:0`, `model-1` on `cuda:1`, `queue_depth = 2` |
| `storage_config.transfer_calibration` | section 1 |
| `compile_config` | `writable_root` section 1; `peak_memory = { triton = "8GiB", cute_dsl = "10GiB", cuda = "16GiB" }`: a CUDA compile job runs four compiler processes, whose largest translation units take more than the default reservation together (as the serving-cost experiment found); it bounds compilation at startup only |
| `admin_config` | `host = "127.0.0.1"`, `port = 18811` |
| everything else | the defaults (prefix caching on, `mem_fraction_static`, CUDA graph buckets, `chunked_prefill_size = 8192`) |

| Package | `main` mounts | Decisions |
| --- | --- | --- |
| `single` (baseline) | `arrival` at `schedule` | One schedule routes every request (the leader's `pick` over the replicas: the replica computing the fewest requests among those with room) and decides every step of both replicas |
| `role` | `hierarchical::Division::role()` at `schedule`, `arrival` at `schedule/prefill` and at `schedule/decode` | Replica 0 computes every prompt and its first token, decided by the schedule at `schedule/prefill`; the request is then handed off, with its pages and its gated delta state, to replica 1, whose steps the schedule at `schedule/decode` decides |
| `tenant` | `hierarchical::Division::Tenant` at `schedule`, the tenant `interactive` (its isolation key in decimal) at `schedule/interactive`, every other request at `schedule/others`, `arrival` at both | Group `i` is child `i mod 2`'s: the `interactive` tenant's requests are routed to and decided on replica 0, the others on replica 1 |

Both compositions mount `arrival` at every child path, the same schedule the baseline mounts at `schedule`: what differs between a composition and the baseline is the division alone, so a difference in decision quality is the division's.

## 4. Order and repetitions

1. Slices, one per package (`slice-single`, `slice-role`, `slice-tenant`: 200 rows at 5 requests per second), read in full before any other point: the validity checks of section 8, the replicas' counters (every `role` request imported by replica 1, every `tenant` request on its tenant's replica) and the deployment's log.
2. `calibration` and `alone` (suite `capacity`: one start of `single`), on `rank-2` under the measure lock; the rates recorded (section 11).
3. Formal runs: three repetitions, each package's suite `<package>-rates` (`low`, then `high`, on one start) once per repetition, in a rotated order: `r1` single, role, tenant; `r2` role, tenant, single; `r3` tenant, single, role. The runs are queued in that order and the queue stops at the first run whose harness fails; each run's result is read as it completes, and the queue is stopped at the first anomaly found in it.
4. Limits: a deployment must serve within 1800 s. A run's wall limit is three times its prediction from the slice (startup, the two points' arrival spans at their rates and their drains); a run predicted to exceed 15 minutes is inspected every 15 minutes (results so far, the server log, GPU and host memory, processes) and stopped on any anomaly. Host memory: 250 GB available before a start.
5. At most one confirmation rerun of a failed run while its cause is unexplained. An invalid run's evidence moves to `artifacts/ownership/e4/superseded/<run>-<UTC>-<reason>/` and never enters a table.
6. Outputs: `artifacts/ownership/e4/<run>/` (`slices`, `calibration`, `r1`, `r2`, `r3`): each point's harness bundle (`<point>/`), the server log, `harness-<selection>.log`, `samples-<selection>.jsonl`, `calibration-<selection>.log`, `host-start-<selection>.txt`, `host-end-<selection>.txt`; `artifacts/ownership/e4/summary.md` and `results.json` from `report.py`.

## 5. The unloaded and capacity points

- `alone`: the 16 rows of `alone.jsonl` (8 of each tenant, alternating) one at a time (a closed loop of one stream) on `single`. Each tenant's median end-to-end latency alone is the normalizer of section 6.
- `calibration`: a closed loop of 256 streams over the 2400 rows on `single`; its request throughput (completed requests over its window) is the capacity.

## 6. Metrics

Per point, over its measured requests (`requests.jsonl` of its bundle), each tenant's from its rows' `metadata.tenant`:

| Metric | Definition |
| --- | --- |
| Throughput | Output tokens and completed requests over the window, from the first measured request's send to the last one's final event (the harness's `output_throughput`, `request_throughput`) |
| TTFT, TPOT per tenant | p50, p90, p99 of the requests' time to the first token and time per output token after it (the harness's `ttft_ms`, `tpot_ms`) |
| SLO attainment per tenant | The share of the tenant's requests whose TTFT and TPOT both meet the tenant's objective (section 2) |
| Goodput | Requests that met their objective, per second of the window |
| Fairness | Jain's index (Jain, Chiu and Hawe, DEC-TR-301, 1984) over the two tenants of their mean slowdown, a request's slowdown being its end-to-end latency over its tenant's median end-to-end latency alone (section 5): 1 when both tenants are slowed alike, 0.5 when one bears all of it |
| Per group | Per replica, from the deployment's counters sampled once a second (`samples-<selection>.jsonl`; the increase between the samples nearest the window's start and end): requests admitted by its scheduler, tokens its batches computed (prompt and output, `evoserve_batch_tokens_total`), requests imported from the other replica, batches run |
| Conflict | The scheduler's refused answers (`evoserve_schedule_refusals_total`, per replica: a pick of a request or group not lent, or twice, a work beyond the request's pending tokens or the budget) and the deployment's log lines of a schedule's fault (`the schedule faulted`, `faulted on the request path`) and of a refused mount-point share (`lends no share`, `refused`), over the run |

A point's value is the median of its three repetitions, with their minimum and maximum beside it.

## 7. Conflict: pass criterion

Over every run, the conflict evidence of section 6 is zero: no answer of a composed schedule is refused, no schedule faults, and no mount-point share is refused. The type of a composing schedule's parts makes an overlapping answer unrepresentable (`Candidates::partition` puts each candidate in exactly one part, `specs/ownership.md` Theorem 3); a refusal counted by the base is the observable evidence of an answer that names a candidate it was not lent, or one twice. A refused answer is a finding reported with its evidence, not a reason to invalidate the run.

## 8. Validity of a run

A run is valid only if all hold; an invalid run's evidence moves to `superseded/` (section 4).

1. The harness completed every point of the selection, every request succeeded with `finish_reason = "length"` and exactly its row's output tokens, and every request carried server usage.
2. During a formal run the measure lock was held, its two GPUs ran only its deployment, and no other benchmark server or harness ran on the host (`host-start`, `host-end`).
3. After the run no process of its deployment is left and its GPUs hold no process.
4. `role`: every completed request was imported by replica 1 (the replicas' import counters), else the composition did not divide by role. `tenant`: replica 0 admitted only `interactive` requests and replica 1 only the others (each replica's admitted count equals its tenant's request count), else the composition did not divide by tenant.

## 9. Parity and disclosed choices

- All three packages run the same model, options, replicas and child schedule; the baseline's single schedule is the built-in one, which also routes. The comparison isolates how a decision is divided.
- `role` dedicates one GPU to prompts and one to tokens, as the composition by role prescribes; it is not tuned for this workload's ratio of prefill to decode work, which a composition such as `pd-schedule` adapts and which is out of this experiment's scope.
- `tenant` divides the replicas statically, one per tenant, although the `batch` tenant brings about two thirds of the tokens: a division by tenant that weights its parts by demand is a different composing schedule, not measured here.
- The rates are fractions of the baseline's capacity; at `high` a composition whose capacity is lower than the baseline's may be overloaded, which is part of its decision quality and is reported as measured.

## 10. Slices and amendments

Section 11 records each amendment before the runs it governs; where one conflicts with an earlier section, the amendment holds.

## 11. Amendments

1. Capacity and rates (2026-11-30, before any formal point). The selection `calibration` named both a point and the suite of `alone` and `calibration`, and the harness ran the point alone (`artifacts/ownership/e4/calibration/calibration/`, valid: 2400 of 2400 requests): the capacity is its request throughput, **39.998 requests per second** (output 9164 tokens per second), so the rates are **`low` = 14.0** and **`high` = 28.0** requests per second. The suite is renamed `capacity`, and `alone` runs as its own selection on a fresh start of `single` (`artifacts/ownership/e4/calibration/alone/`).
2. The binaries' identity (2026-11-30, after `r1`'s `role-rates`). Every formal run (`calibration`, `alone` and the repetitions) runs the same `evoserve` and `evoserve-eval`, SHA-256 `2b09e50ff785c141cf8cbc76ff7e57d545e40c40220ff1196e4975ade23826e8` and `7c1130119584f5e18230c3213c2ce054703b60673cd63bc0e99f4e9b71682be4`, built from the tree of commit `e5a013f14`; the commit `host-start-<selection>.txt` names is the measuring worktree's at the run's start, whose later commits change the cases and the request path's starvation bound, which is not in these binaries. That bound acts only on a request the schedule leaves unrouted (`evoserve_requests_held`); a run whose held requests stay at zero is served alike with or without it, and the report states each run's largest held count.
3. The measurement lock and the evaluator's tooling (2026-11-30, after the formal points of this protocol; it governs only runs from this amendment on). The launcher no longer assumes the lock's path: it takes the host's measurement lock that `EVOSERVE_MEASURE_LOCK` names through `tools/cases/scripts/measure_lock.sh`, through its caller's descriptor when it runs under `flock -x LOCK`, and `evoserve-eval run` takes the same lock through the descriptor it inherits instead of a lock of its own in the temporary directory, so every launcher of a host and the evaluator form one lock domain. On this protocol's measurement host the variable names the lock the formal points held, `specs/gpu-locks/<host>-measure.lock` of the measuring checkout. The evaluator also records the launch's shareable provenance apart from its configuration (environment values only of `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER` and a server's `publish_environment`; other variables by name), sends a point's requests to the client endpoint a readiness record reports, and acts on a change with `phase` only while that phase is active. Workload, load, metrics, windows and pass criteria are unchanged.
