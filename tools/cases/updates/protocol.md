# Hot updates under load: protocol

Fixed on 2026-11-30 before any measured run. It answers whether EvoServe replaces its scheduler, its kernels and its page allocator under load without losing anything, and how long serving stops at the switch and at the rollback. Every update goes through the operator path: `evoserve serve <package>` run again on the edited package, the only way a serving deployment changes (`docs/admin.md`, Packages). Comparisons with Theseus and Bento are reported, not gated: no acceptance threshold on downtime is authorized. Loss has pass criteria (section 7).

## 1. Assets

| Asset | Value |
| --- | --- |
| Model | `Qwen/Qwen3.6-35B-A3B` at revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7` (the snapshot the end-to-end tests pin, `tests/support/src/evoserve_testing/assets.py`), read from the Hugging Face cache (`HF_HUB_CACHE`) with `HF_HUB_OFFLINE=1`; BF16 weights, no speculative decoding |
| Hardware | One NVIDIA GB200 (189 GB). Formal points: the measurement host, GPU 0 (GPU 1 when GPU 0 holds a process), each point holding the host's measurement lock (`flock -x "$EVOSERVE_MEASURE_LOCK"`) for its whole duration. Slices and control runs: a test host, a GPU whose GPU lock the run holds |
| Binaries | `target/release/evoserve` (daemon, engine, Storage Server), `target/release/evoserve-download` (the checkpoint resolver the daemon runs beside it) and `target/release/evoserve-eval` (harness), `cargo build --release -p evoserve-cli -p download -p eval` of one clean commit, which every point records with the binaries' SHA-256 (`run_point.sh`, `host-start-<point>.txt`) |
| Prompts | `fixed-512.jsonl` of the case studies (`$EVOSERVE_ARTIFACTS_DIR/cases/prompts/`, SHA-256 `4df00392c6b7ca488698f4cb31fb5dce29b948ad4d5cff00893e6a28caca0e83`): 96 distinct prompts of 512 tokens, each with 256 output tokens |
| Deployment packages | `packages.py` writes three packages that differ only in `src/main.rs` (section 3) |
| Profile | `profiles.py` writes `profiles.toml`; `run_point.sh` runs one point |

## 2. Load

- A closed loop of 64 streams (`max_concurrency = 64`, `request_rate = inf`) over the 96 rows in file order, request `n` taking row `n mod 96`, after one warm-up request; a stream issues its next request when its previous one ends. 64 streams is the closed loop at which §4.11 of the ownership design and the transfer-interference calibration measure a decode step on one GB200.
- Requests: `POST /v1/chat/completions`, streamed, greedy (`temperature = 0`, `top_p = 1`, `seed = 42`), `ignore_eos = true` with the row's 256 tokens, `logprobs = true` with `top_logprobs = 5`, `return_token_ids` and `return_tokens_as_token_ids`, `chat_template_kwargs.enable_thinking = false`: the sampling of the case studies' text requests.
- The load runs from its start through the last cycle's end plus 15 s, then waits for every stream to end.

## 3. Deployment and updates

Every package is named `hot-updates` and states the same options; their `[dependencies]` are the same (the interface crate, `packages/schedules/arrival`, `packages/schedules/priority`, `tests/packages/chunked-rms-norm` of the tree under test) with the tree's `Cargo.lock`:

| Option | Value |
| --- | --- |
| `model`, `served_model_name` | as section 1, `Qwen3.6-35B-A3B` |
| `max_model_len` | 4096 |
| `max_running_requests` | 64 |
| `cuda_graph_config` | `prefill_token_sizes = [1024]`, `decode_batch_sizes = [1, 2, 4, 8, 16, 32, 64]` |
| `kv_cache_config.host_gib` | 16 (bounds the host tier's host memory) |
| `update_config.trial` | `"60s"`, longer than any hold below, so that no trial commits by itself |
| `compile_config.peak_memory` | `{ triton = "8GiB", cute_dsl = "10GiB", cuda = "8GiB" }`: the default's CUDA bound of 4 GiB kills the compile job of one of Qwen3.6's CUDA modules on a cold compile cache (it peaked at 4,301,717,504 bytes on the measurement host), so a start that compiles it fails. The bound is raised only because of that open defect (the limit counts the job reaper's inherited resident memory, under repair together with a measurement of the build's real peak); it reserves host memory for a compile job and changes nothing the job produces |
| `admin_config.port` | 18797 |
| everything else | the defaults (prefix caching on, `mem_fraction_static = 0.7`) |

| Package | `main` registers | Role |
| --- | --- | --- |
| `base` | `arrival::register()`, `chunked_rms_norm::register(1024)` | The deployment every point starts from |
| `schedule` | `priority::register()`, `chunked_rms_norm::register(1024)` | The scheduler replaced: host code alone differs, a `program` update |
| `kernel` | `arrival::register()`, `chunked_rms_norm::register(256)` | The kernel replaced: `add_rms_norm` (every residual-add normalization of Qwen3.6's layers) traverses a row in chunks of 256 instead of 1024 elements, the change `tests/python/e2e/test_kernel_package_http.py` commits under load; the module's device slice differs, a `generation` update |

One **cycle** of each kind, run by `cycle.py` as one `command` change of the harness's timeline, every `evoserve serve` with the deployment's executable and environment:

- **Scheduler.** `evoserve serve schedule` (the switch; it must converge with effect `program`), 10 s of serving on `priority`, `evoserve serve base` (the rollback: the documented undo of a converged change, the command run on the package of the revision before it; it must converge with effect `program`). A `program` update has no trial; a faulting schedule's fallback is the fault experiment's (`tools/cases/faults`).
- **Kernel.** `evoserve serve kernel`; when the command prints `trial` the switch has ended (every engine acknowledged `Switched`); after 10 s on trial, `SIGINT` to the command, which rolls the trial back (`docs/admin.md`, Updates). The update must reach `trial` with effect `generation` and end `rolled_back`, and the command exit non-zero naming the rollback.
- **Allocator** (`slab` → `bands`): pending, section 10.

A point runs 20 cycles (the slice 2), the first at 30 s after the load's start and each next one 15 s after the previous ended, so every cycle is preceded by at least 14 s of steady serving on `base`.

## 4. Windows

Times are the host's `CLOCK_REALTIME`: the client (`evoserve-eval`), `cycle.py` and the daemon run on the deployment's host. `cycle.py` stamps each line the update's command prints as it arrives (the command prints each phase as the daemon enters it), and reads each change's revision record (`revision.toml` in the deployment's state directory, `docs/configuration.md`, Revisions), which states when the daemon began the change (`time`, milliseconds) and how long it took to its end (`seconds`).

| Window | Start | End |
| --- | --- | --- |
| Scheduler switch | the `schedule` revision's `time` | its `time` plus its `seconds`: its program swapped on every scheduler and it converged |
| Scheduler rollback | the `base` revision's `time` | its `time` plus its `seconds` |
| Kernel switch | the command's `switching` line | its `trial` line (every engine acknowledged `Switched`) |
| Kernel rollback | `cycle.py` sends `SIGINT` to the command | the revision's `time` plus its `seconds`: the update ended `rolled_back` |
| Reference | `t_issue − 1 s − min(d, 10 s)` | `t_issue − 1 s` |

`t_issue` is the moment the cycle spawned its first command and `d` the duration of the window the reference is paired with: each switch and rollback window has a reference window of its own length in the steady serving on `base` just before its cycle, with no update in flight.

## 5. Metrics

For a window `[a, b]`:

- **Client gap** (`client_gap_ms`): the arrival times of every token every stream of the run delivered (the harness's `token_times`, the arrival of the chunk that carried each token), merged and sorted; the longest interval between two consecutive arrivals that intersects `[a, b]`. It is the longest time within the window during which no client received any token. A switch happens at one batch boundary inside its window (the schedulers pause with no batch in flight, swap, and resume), so the client gap bounds from above the interruption the switch caused as clients see it, the time from the last token of a step of the old implementation to the first token of a step of the new one included.
- **Reference** (`reference_client_gap_ms`): the client gap over the window's reference window.
- **Window** (`window_ms`): `b − a`: the scheduler's revision from its start to its convergence; the kernel's switch phase; the time from the operator's interrupt to the rolled-back state.
- **Command** (`command_ms`): what the operator waits: a scheduler command's whole life (reading the package, the daemon's comparison, building or installing the module, the swap, the convergence); the kernel command from its start to its `trial` line (preparation and switch); for the kernel's rollback, its window.
- **Command gap** (`command_client_gap_ms`): the client gap over that command interval, which shows what the update's preparation (reading the package, building, compiling and capturing beside serving) costs the streams outside the switch itself. (Added after the third scheduler slice, before any formal point: in it the longest gaps of the run, 141 ms and 286 ms, fell while a command read its package, outside the swap's window.)

Each metric is reported per kind and per side (switch, rollback) over the point's 20 cycles as median, p90 (linear interpolation between order statistics) and max, with the steady-state distribution of the run's arrival gaps outside every cycle's span (from 1 s before its first command to 1 s after its end): p50, p99, p99.9 and max. The downtime of an update is its client gap; a client gap no longer than its reference is indistinguishable from steady serving at this load.

The engine's step timeline (the worker's `launch` spans, `docs/profiling.md`, Request timelines), which would bound the time from the last step of the old implementation to the first of the new one on the GPU, is not measured: reading it goes through `/admin/query`, which under this load stalls every stream and then does not answer (amendment 2).

## 6. Control runs

Two control runs serve the same load for 300 s with no update, each from a fresh start: `control-base` (package `base`) and `control-kernel` (package `kernel`). They are not measurement points: they give each row's greedy output under each configuration, and `control-base`'s repeated servings of a row give the rate at which batching alone changes an output (decode kernels are not batch-invariant).

## 7. Loss: pass criteria

Over every request of the point's measured load (warm-up excluded):

1. **Every request completes**: status 200, a complete stream, `finish_reason = "length"`.
2. **No token lost or duplicated**: every stream carries exactly 256 tokens and the server's `usage.completion_tokens` is 256.
3. **Outputs equal a no-update run**: each request's token ids are compared with its row's first output in the control of every configuration it may have run under (`control-base`; and `control-kernel` for a request whose life intersects a kernel cycle's span from its switch's start to its rollback's end). Reported: the requests whose ids equal a control's exactly. Pass: every request agrees with one of them by vLLM's near-tie rule (case-study bar item 4: the ids are equal up to the first position where they differ and there each side's token is among the other side's top 5; later positions are not compared), the rule the repository applies because another batch composition may change a greedy token at a near tie. Beside it, `control-base`'s own repeated servings of a row are compared with its first serving by the same rules: the rate at which serving alone, with no update, departs from a row's first output is the baseline a count of departures is read against.
4. **Every update ends as section 3 states**: the scheduler's two commands converge with effect `program`; every kernel update reaches `trial` with effect `generation` and ends `rolled_back`; no update is abandoned or refused.

`evoserve-eval check-case <run> --control control-base --control-of kernel=control-kernel` is run on each point beside `report.py` and its `result.md` kept in the bundle.

## 8. Validity of a point

A point is valid only if all hold; an invalid point's evidence moves to `artifacts/ownership/updates/superseded/<point>-<UTC>-<reason>/` and never enters a table.

1. The harness completed the load and every change ran (each `cycle.py` exited 0 with its result line).
2. Every window has token arrivals on both sides of it and of its reference window, and its bounds (the command's lines and the revision records of section 4).
3. During a formal point the measure lock was held, the GPU ran only the point's server, and no other benchmark server or harness ran on the host (`host-start.txt`, `host-end.txt`).
4. After the point no process of it is left and its GPU holds no process.

Loss criteria (section 7) failing does not invalidate a point: it is the finding, reported with its evidence.

## 9. Order and limits

1. Slices (`scheduler-slice`, `kernel-slice`, 2 cycles each) on a test host's GPU, or on the measurement host under the measure lock when no test-host GPU is free, whose outputs are read in full (every window, its gaps, the commands' lines, the revision records, the requests) before any formal point; then the control runs.
2. Formal points serially on the measurement host, each from a fresh start with a fresh state directory: `scheduler-run`, then `kernel-run`.
3. Limits: a server must serve within 1800 s. A formal point's wall limit is three times its prediction from the slice (startup plus 30 s plus 20 cycles at the slice's cycle time plus the 15 s settle); a point that reaches it is stopped and invalid. A point predicted to exceed 15 minutes is inspected every 15 minutes (results so far, the server log, GPU and host memory, processes) and stopped on any anomaly.
4. Host memory: the floor is 200 GB available before a start (the weights' load through the page cache, the host tier's 16 GiB, compile jobs at 8–10 GiB each with `MAX_JOBS = 8`).
5. At most one confirmation rerun of a failed point while its cause is unexplained.

## 10. The allocator: pending

The page allocator (`evoserve::allocator::Allocator`, the built-in `slab` and the package `bands`) is registered by the built-in packages (`packages/builtins/src/main.rs`: `slab::register(256)`) but nothing on the serving path calls it at this commit: the engine places KV pages through its own unit pool (`backends/engine/src/memory/pool/`), no engine or registry code dispatches the `allocator` key, and `kv_cache_config` has no arena. Replacing `slab` by `bands` would therefore be measured as a program swap that changes nothing the engine executes, which is no measurement of the allocator. It waits for the engine's KV unit pool to be replaced by arenas placed by the registered `Allocator` (the memory step of the plugin interface, step 10 of the ownership implementation order). Once that lands, `slab` → `bands` is a `program` update (the configuration's Effects table lists the `Allocator` among host programs) and is measured as the scheduler is, with the cycle's two commands on packages that register `slab::register(256)` and `bands`.

## 11. Comparison with Theseus and Bento

What each published number measured (read from the papers):

- **Theseus, median 385 µs** (Boos et al., OSDI 2020, §7.1 and Figure 2(a)): live evolution of Theseus's inter-task communication channel from a synchronous rendezvous channel to an asynchronous buffered one, on an Intel NUC 6i7KYK (4 cores, 2.6 GHz), while several applications and system tasks exchange messages over it, the evolution command issued at a random point with messages in flight. The downtime is that of the critical cell-swapping steps, which pause the system (rewriting relocations and dependency metadata, state transfer); loading and linking the new cells (19.5–65.6 ms across the three case studies) happens beforehand in isolation and is not counted. The number of trials is not stated in §7.1.
- **Bento, about 15 ms** (Miller et al., FAST 2021, §5.4 and Figure 5): an online upgrade of a kernel file system from Bento-fs to Bento-prov (provenance tracking), under one thread repeatedly creating and deleting files and, separately, ten threads writing and syncing 64 KB to random files, in a directory of 400,000 files, on two Xeon Gold 6138 sockets; the upgrade issued at 0.5 s of a 1 s run. Operation latencies converted into throughput per 5 ms interval show "the upgrade took around 15ms, during which time the file system was unavailable and a single operation per thread was blocked". The upgrade quiesces the file system (a write lock that waits for operations in progress) and transfers its state. One run per test is shown.

The client gap is the counterpart of Bento's unavailability seen by the application, and an upper bound of the counterpart of Theseus's system pause, which this experiment cannot observe on the engine (section 5). As in Theseus, preparing the new implementation (building the module, compiling and capturing kernels, comparing the changed functions) happens beside serving and is outside both gaps; it is reported as the cycle's command latency. Unlike either, a step of this load is itself tens of milliseconds, so no gap can be resolved below the time between two deliveries: the reference windows state that floor.

## 12. Amendments

Each amendment is recorded before the runs it governs; where one conflicts with an earlier section, the amendment holds.

1. Readiness and the store's subscription (2026-11-30, before any cycle was measured). The first slice that served (`scheduler-slice`, the measurement host's GPU 0) completed 3,136 requests, every one whole, but measured no cycle: the deployment's `/admin/query` stopped responding about 27 s into the load, while the harness, given the admin socket by the readiness record, polled the `events` table once a second, and every later admin query, a `stats`-only one included, waited until the deployment ended (five engine `HandleBytes` calls of the admin socket were still unanswered at its end, 25 minutes later). Each such poll gathers every event and every span the engine's rings hold, because the daemon recognizes only `kind = 'log'` and `kind = 'revision'` as a kind condition, not the harness's `kind IN (...)`, and the response is one message, so the harness reopens the subscription every second. The cause of the hang is not yet established; it is reported as a finding with its evidence (`artifacts/ownership/updates/superseded/scheduler-slice-20261130T0937Z-admin-query-hang/`). From this amendment on, the servers are ready by `ready_path = "/health"` instead of a readiness record, so the harness opens no subscription, and `cycle.py` reads the store with `GET` statements whose kind condition the daemon recognizes, reading the span rings only for the span statements of section 5 (three per cycle). The update phases' times still come from the store's `update` events, which `cycle.py` reads.
2. Windows from the command and the revision records; no store reads (2026-11-30, before any cycle was measured). The second slice (`scheduler-slice` on the measurement host's GPU 0, with amendment 1) completed its two cycles and 10,048 requests, every one whole, but every one of its six `/admin/query` statements, two-column `revision` reads among them, went unanswered for its 20 s bound, and each one stalled every stream: the six longest gaps between token arrivals of the run (0.36 s to 1.57 s, growing through the run) began within 0.2 s of the six queries, and the next longest was 0.20 s (`artifacts/ownership/updates/superseded/scheduler-slice-20261130T1024Z-admin-queries-stall-and-hang/`). The store's reads therefore perturb the very gaps this experiment measures and return nothing. From this amendment on, `cycle.py` reads nothing from the store: the windows are those of section 4, from the lines the update's command prints and the revision records the daemon writes, and the engine's step timeline is not measured. This is reported as a finding with what the code shows and what is not yet measured: for every admin request the daemon serializes the whole `stats` table, the events and, for a span statement, every span ring into one engine command (`backends/daemon/src/node/serve.rs`), and a command the connection refuses (one longer than the interface's 64 MiB, `sdk/service/src/connection.rs`) is dropped with a debug log while its request waits for a response that never comes (`backends/daemon/src/engine/client.rs`, `send` and `ask`); that these commands exceeded the bound is the hypothesis the observations fit, not a measurement.
3. Formal commit and the baseline point (2026-11-30, during the first full scheduler point). The formal points are taken on the commit that lands the hot-update latency work (preparation off the serving path, digest caches, a warm previous version for an immediate rollback), together with the fixes of the admin query's stall and of the shadow pass's missing module, from a fresh build of that commit, on the measurement host, with the engine's step timeline measured again as section 5 first stated. The scheduler point run at `0a3d21d8c` (binaries of that commit, about 67 s of each command spent reading the package) is the "before" point: its bundle, report and `check-case` result are kept under `artifacts/ownership/updates/baseline-0a3d21d8c/scheduler/` and are compared with the formal points, never counted as one.
4. The measurement lock and the evaluator's tooling (2026-11-30, after the formal points of this protocol; it governs only runs from this amendment on). The launcher no longer assumes the lock's path: it takes the host's measurement lock that `EVOSERVE_MEASURE_LOCK` names through `tools/cases/scripts/measure_lock.sh`, through its caller's descriptor when it runs under `flock -x LOCK`, and `evoserve-eval run` takes the same lock through the descriptor it inherits instead of a lock of its own in the temporary directory, so every launcher of a host and the evaluator form one lock domain. On this protocol's measurement host the variable names the lock the formal points held, the host's measurement lock file. The evaluator also records the launch's shareable provenance apart from its configuration (environment values only of `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER` and a server's `publish_environment`; other variables by name), sends a point's requests to the client endpoint a readiness record reports, and acts on a change with `phase` only while that phase is active. Workload, load, metrics, windows and pass criteria are unchanged.
