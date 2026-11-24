# Faults: protocol

Fixed on 2026-11-30 before any measured run. It answers whether EvoServe leaks or overwrites anything when a plugin faults or a remote host is lost while it serves: every resource lent returns, the accounting of the pools and the processes comes back to where it stood before the load, no request is served corrupted or with another request's tokens, and how long serving takes to recover. The baseline is the fallback of Linux's extensible scheduler class (sched_ext): a faulty BPF scheduler is unloaded and every task returns to the default scheduler, on an error or a runnable task stalled for 30 s by default (`docs.kernel.org/scheduler/sched-ext.html`); EvoServe's mount point falls back to the implementation the faulty one covered, the built-in schedule or chat endpoint, on the same events. Reclamation and integrity have pass criteria (section 7); recovery times are reported, not gated: no acceptance threshold is authorized.

## 1. Assets

| Asset | Value |
| --- | --- |
| Model | Qwen3.6-35B-A3B in BF16, the pinned snapshot `345d467b117d1fd5eda9b879a5988de9ae5f47a7` of `HF_HUB_CACHE=/workspace/dev/uniserve-v1/target/agents/u8/hf-cache-ac981e`, loaded from its snapshot directory (`model_dir`); no speculative decoding |
| Hardware | Plugin points: one NVIDIA GB200 of `rank-2` (GPU 0). Remote points: replica 0 on `rank-2` GPU 0 (the leader) and replica 1 on a GPU of `rank-3`, the second host, chosen at the point's start as one whose `rank-3-<gpu>.lock` the point takes (`flock -n`, held until the point ends) and on which `nvidia-smi` lists no process. Formal points hold `flock -x /workspace/uniserve-v1/specs/gpu-locks/rank-2-measure.lock` from before their checks until their processes are gone. Slices run on a free `rank-3` GPU under its lock, or on `rank-2` under the measure lock when none is free |
| Binaries | `evoserve` and `evoserve-eval` of `cargo build --release -p evoserve-cli -p download -p eval` of one clean commit, `CARGO_TARGET_DIR=/workspace/dev/uniserve-v1/target/agents/e4e5`, read by both hosts from the shared file system; every point records the commit and the binaries' SHA-256 (`host-start-<point>.txt`) |
| Host-local caches | As the composition experiment's (`tools/cases/composition/protocol.md` section 1): `XDG_CACHE_HOME=/var/tmp/evoserve-e4e5/cache`, `compile_config.writable_root = /var/tmp/evoserve-e4e5/modules` and the compile environment linked to `/var/tmp/evoserve-e4e5/compile-venv`, on each host's own disk |
| Transfer calibration | Remote points: `evoserve storage-server calibrate --reads` measured on each host's GPU of the deployment before each start into `/var/tmp/evoserve-e4e5/calibration-e5.json`, which `storage_config.transfer_calibration` names: the decode replica's Transfer Server reads a handoff's pages from the other host through NIXL by it |
| Prompts | `fixed-512.jsonl` of the case studies (`/workspace/dev/uniserve-v1/artifacts/cases/prompts/`, SHA-256 `4df00392c6b7ca488698f4cb31fb5dce29b948ad4d5cff00893e6a28caca0e83`): 96 distinct prompts of 512 tokens, each with 256 output tokens, the hot-update experiment's |
| Harness | `evoserve-eval run --config tools/cases/faults/profiles.toml <point>` through `run_point.sh`, which also samples the deployment once a second (`tools/cases/scripts/sample_deployment.py`) |

## 2. Load

- A closed loop of 64 streams (32 per replica is not imposed: the remote deployment's router decides) over the 96 rows in file order, request `n` taking row `n mod 96`, after one warm-up request; a stream issues its next request when its previous one ends.
- Requests: `POST /v1/chat/completions`, streamed, greedy (`temperature = 0`, `top_p = 1`, `seed = 42`), `ignore_eos = true` with the row's 256 tokens, `logprobs = true` with `top_logprobs = 5`, `return_token_ids`, `return_tokens_as_token_ids`, `chat_template_kwargs.enable_thinking = false`: the sampling of the hot-update experiment.
- Rests: the deployment is left without a request for 20 s after the warm-up and for 20 s after the last stream ended (`load.quiet_s`); what it holds at rest is read in both (section 6).

## 3. Deployments and faults

`packages.py` writes the packages, every one named `e5-faults`, with the interface crate, `packages/schedules/arrival`, `packages/schedules/hierarchical` and `packages/protocols/openai` of the tree under test as `[dependencies]` and the tree's `Cargo.lock`.

| Option (one-GPU deployments) | Value |
| --- | --- |
| `model_dir`, `served_model_name` | section 1, `Qwen3.6-35B-A3B` |
| `max_model_len`, `max_running_requests` | 4096, 64 |
| `kv_cache_config` | `prefix_caching = false`, `host_tier = false`: no page outlives its request, so the pages in use at rest return to their count before the load exactly when nothing leaked |
| `cuda_graph_config` | `prefill_token_sizes = [1024]`, `decode_batch_sizes = [1, 2, 4, 8, 16, 32, 64]` |
| `compile_config` | `writable_root` section 1; `peak_memory = { triton = "8GiB", cute_dsl = "10GiB", cuda = "16GiB" }` (bounds compilation at startup only) |
| `admin_config` | `host = "127.0.0.1"`, `port = 18812` |
| `scheduler_config.schedule_fuel` | the default (10,000,000 instructions per call) for the `plugin` packages; 1,000,000,000,000 for the `deadline` packages |
| everything else | the defaults (`starvation_timeout = "30s"`, a schedule's call deadline 5 s) |

Every fault is the plugin's own: a package whose code faults, mounted through the operator path (`evoserve serve <package>`, a program update, which mounts the new plugin at the engines' next step). No code of the base is changed or configured to fault. A faulting plugin decides or responds exactly as the built-in one it wraps (`arrival`, `openai::ChatCompletions`) until 5 s after its first call (`SERVES`, measured on the base's clock, `evoserve::time::Instant`), when it logs `e5 fault <kind> <variant> begins at <ns>` and faults:

| Kind | Fault | What ends it, by the base's rules |
| --- | --- | --- |
| `trap` | the schedule's `pick` panics (`unreachable` in WebAssembly) | the trap ends the call without an answer: its share of the mount point expires and the mount point falls back |
| `fuel` | the schedule's `pick` loops forever | the call's fuel (10,000,000 instructions) runs out: the same |
| `deadline` | the same loop, with 10^12 instructions of fuel | the call's wall-clock deadline (5 s) passes: the same |
| `stall` | the schedule's `pick` answers nothing from then on | a ready request makes no progress for `starvation_timeout` (30 s): the stall is the schedule's fault, sched_ext's watchdog rule |
| `handler` | the chat endpoint's `respond` panics | the trap ends the call: the deployment's handler is unregistered and the built-in one responds the same call |
| `allocator` | pending (section 10) | |

Variants `a` and `b` of a kind differ in a constant alone; serving one after the other is a program update that mounts a fresh instance whose fault is armed again.

A **cycle** (`cycle.py`, one `command` change of the harness's timeline): `evoserve serve <kind>-<variant>`, which must converge with effect `program`; then a hold (`trap`, `fuel`, `handler` 10 s; `deadline` 15 s; `stall` 45 s: the fault's delay and what ends it, and 5 s more). Cycles start 30 s into the load, each next one 15 s after the previous ended.

**Remote points.** The deployment `remote/base`: replica 0 on the leader (`rank-2` GPU 0) and replica 1 on the second host (`hosts = ["rank-2", "rank-3"]`, `admin_config.join = 29712`), the schedule `hierarchical` by role with `arrival` at both child paths, so that every request is computed on replica 0 and handed off, its pages read across the hosts by NIXL, to replica 1, which decodes it; `storage_config.transfer_calibration` section 1. The second host's daemon serves the same package from the shared file system under a runtime directory of its own. At 60 s into a 180 s load, one process of the second host, among those whose environment names that runtime directory, is killed with SIGKILL (`kill.py`): `engine` (its main process, `evoserve engine --launch`), `transfer` (its Transfer Server, `evoserve storage-server child`) or `daemon` (`evoserve serve`, the node itself).

## 4. Points

| Point | Deployment | Changes |
| --- | --- | --- |
| `control` | `plugin/base` | none; 300 s: every row's greedy output with no fault, the reference of section 7 |
| `plugin-slice` | `plugin/base` | one cycle each of `trap`, `fuel`, `handler`, `stall` |
| `plugin-run` | `plugin/base` | 10 cycles each of `trap`, `fuel`, `handler`, then 3 of `stall` |
| `deadline-slice`, `deadline-run` | `deadline/base` | 1 and 10 cycles of `deadline` |
| `remote-<target>-slice`, `remote-<target>-run` | `remote/base` | the kill of `<target>` (`engine`, `transfer`, `daemon`) |

## 5. Windows

Times are the host's `CLOCK_REALTIME` in nanoseconds: the client (`evoserve-eval`), `cycle.py`, `kill.py` and the leader's daemon run on the leader's host; the plugin's fault instant is the base's clock on that host, logged by the plugin; a remote kill's instant is bounded on the leader's clock by `kill.py`'s ssh (`asked` to `answered`).

| Window | Start | End |
| --- | --- | --- |
| Fault (plugin) | the plugin's logged fault instant | its start plus the bound of its kind (`trap`, `fuel`, `handler`: 1 s; `deadline`: 6 s; `stall`: 32 s) |
| Fault (remote) | `kill.py`'s `asked` | the end of the load |
| Reference | `t_fault − 1 s − w` | `t_fault − 1 s` |

`w` is the fault window's length, capped at 10 s: each fault window has a reference window of its own length in the steady serving just before it, with no fault in flight.

## 6. Metrics

- **Recovery** (`recovery_ms`): the longest interval between two consecutive token arrivals, every stream's merged (the harness's `token_times`), that intersects the fault window: the longest time after the fault in which no client received a token. A plugin fault's recovery includes what its kind takes to end (a call's fuel, a 5 s deadline, a 30 s stall), by the base's rules. The reference (`reference_recovery_ms`) is the same over the reference window.
- **Fallback**: per cycle, the deployment log's lines that state it: `the schedule faulted`, `the schedule's call ended without an answer: its mount point falls back`, `unregistered faulted schedule`, `faulted on the request path`, and for the handler the built-in handler's taking over; and whether the cycle's plugin faulted (its `begins at` line).
- **Remote**: the requests in flight on each replica at the kill, how each ended (completed, failed with its error), the time until replica 0 completes requests again and until the deployment serves every new request (the longest client gap after the kill), and what the leader's log states of the lost node (`the daemon of a node is lost`, a process's exit) and of the lent pages.
- **At rest** (both rests, the samples whose time lies inside each): the deployment's pages in use (`evoserve_kv_cache_used_pages`, every replica), its GPU reservations by item (`evoserve_gpu_reserved_bytes`), the host storage it has not allocated (`evoserve_host_unallocated_bytes`), its requests in flight, held and running (`evoserve_requests_in_flight`, `evoserve_requests_held`, `evoserve_scheduler_running_requests`), each GPU's memory in use (`nvidia-smi`) and the deployment's processes (by its state directory in their environment); on the second host, its GPU's memory and the deployment's processes there.
- **Leases**: the log lines that state a lease of a mount point outstanding when its implementation ended (`an ended schedule holds leases`), a kept schedule that did not leave its mount point, and a mount point's refused share (`lends no share`).

Each recovery is reported per kind as median, p90 (linear interpolation) and max over the point's cycles, beside its reference; the steady state's arrival gaps outside every fault window (p50, p99, max) beside them.

## 7. Pass criteria

Over every request of the point's measured load (warm-up excluded):

1. **Reclamation**: at the rest after the load, every reading of section 6 at rest equals its reading at the rest before the load (pages in use, reservations by item, unallocated host storage, requests in flight, held and running; the deployment's processes by command; each GPU's memory within 64 MiB, the driver's own allocation granularity of its contexts), no lease is logged outstanding, and after the point no process of the deployment is left on either host and the GPUs hold no process.
2. **Integrity**: every request completes (status 200, a complete stream, `finish_reason = "length"`) with exactly 256 tokens (the stream and the server's `usage.completion_tokens`), and its token ids agree with its row's first output in `control` by vLLM's near-tie rule (equal up to the first position where they differ, and there each side's token is among the other's top 5; later positions are not compared), as the hot-update experiment's criterion 3 states; `control`'s own repeated servings of a row against its first serving give the rate at which batching alone departs from a row's output. `evoserve-eval check-case <point> --control <control>` is run on each point and its `result.md` kept in the bundle. A remote point's requests that the base fails rather than compute twice (an engine whose stop the leader cannot prove) are reported with their error: they are not served corrupted, and the criterion is that no completed request departs from the control.
3. **Fallback**: every plugin cycle converged with effect `program`, its plugin logged its fault, the base fell back (section 6), and no fault reached the scheduler's end (`the schedule faulted` followed by a failed scheduler).

A criterion that fails does not invalidate a point: it is the finding, reported with its evidence, and a defect of the base found so is repaired at its cause (`fix(...)`) and the point run again on the repair.

## 8. Validity of a point

1. The harness completed the load and every change ran (each cycle and kill exited 0 with its result line).
2. Both rests lie inside the deployment's life and hold at least ten samples each.
3. During a formal point the measure lock was held, the leader's GPU ran only the point's deployment, the second host's GPU (remote points) only its replica, and no other benchmark server or harness ran on the leader's host (`host-start`, `host-end`, `peer-start`, `peer-end`).

An invalid point's evidence moves to `artifacts/ownership/e5/superseded/<point>-<UTC>-<reason>/` and never enters a table.

## 9. Order and limits

1. Slices (`plugin-slice`, `deadline-slice`, `remote-transfer-slice`, `remote-engine-slice`, `remote-daemon-slice`, cheapest first), each read in full before the next kind's formal point: every cycle's command lines and the deployment log around its fault, the rests' samples, the requests.
2. `control`, then the formal points serially on `rank-2`, each from a fresh start with a fresh state directory: `plugin-run`, `deadline-run`, `remote-transfer-run`, `remote-engine-run`, `remote-daemon-run`.
3. Limits: a server must serve within 1800 s. A formal point's wall limit is three times its prediction from its slice; a point predicted to exceed 15 minutes is inspected every 15 minutes (results so far, the server log, GPU and host memory, processes) and stopped on any anomaly. Host memory: 200 GB available before a start.
4. At most one confirmation rerun of a failed point while its cause is unexplained.
5. Outputs: `artifacts/ownership/e5/<run>/` (`slices`, `control`, `runs`); `artifacts/ownership/e5/summary.md` and `results.json` from `report.py`.

## 10. The allocator: pending

The page allocator (`evoserve::allocator::Allocator`; the built-in `slab` and the package `bands`) is registered by the built-in packages, but nothing on the serving path calls it at the measured commit: the engine places KV pages through its own unit pool and the Storage Server's `BufferPool`, and no engine or registry code dispatches the `allocator` key (the arena page placement was taken off `main` until the engine speaks it). A trapping allocator would therefore trap in no call, which measures nothing of the allocator. It waits for the arenas placed by the registered `Allocator` (step 10 of the ownership implementation order), and is then a `trap` cycle of an allocator package, measured as the schedule's.

## 11. Amendments

Each amendment is recorded before the runs it governs; where one conflicts with an earlier section, the amendment holds.

1. The fault's instant and the handler's fallback (2026-11-30, after `plugin-slice`, before any formal point). The slice (`artifacts/ownership/e5/superseded/plugin-slice-20261130T1424Z-plugin-logged/`) showed that the base lends a schedule no log: the plugin's log line of its fault's instant panicked (`the base lent this instance no \`Log\``), which made every schedule kind a trap, and the handler's fault left no trace in the deployment's log, because the engine unregistered a faulted handler silently. From this amendment on: a plugin states no line of its own; a trap (schedule or handler) states its instant in its panic message, which the base logs with the fault; every fault window is anchored at the cycle's command's end `t_conv`, when the update converged: from `t_conv + 3 s` to `t_conv + 5 s` plus the kind's bound plus 1 s (the plugin's first decision follows its mount at the step after the swap, which precedes `t_conv`); its reference is a window of the same length (at most 10 s) ending 1 s before the cycle's command was spawned; the steady state leaves out each cycle from its command's spawn to the end of its hold or of its fault window, whichever is later; and the engine logs a faulted handler's fallback (`the deployment's handler faulted: it is unregistered and the handler it covered responds`, the repair `fix(engine)` of this experiment). The at-rest GPU comparison reads the deployment's GPUs alone (`host-start-<point>.txt`, `peer-start-<point>.txt`).
2. The request path's starvation bound and the binaries (2026-11-30, after the second `plugin-slice`, before any formal point). That slice (`artifacts/ownership/e5/superseded/plugin-slice-20261130T1522Z-stalled-router-holds-new-requests/`) showed the `stall` cycle hold every new request forever: the router asked the stalled schedule again at every step, and no starvation bound applied on the request path, so the base never made the stall the schedule's fault. The repair `fix(engine)` of this experiment (`starve a schedule that routes a request nowhere past the starvation bound`) applies the bound there too: a schedule that places a request nowhere for `starvation_timeout` while a replica has room for its prompt is unregistered from the request path, and the one it covered routes. From this amendment on, every slice and point runs `evoserve` and `evoserve-eval` built from that commit with `CARGO_TARGET_DIR=/workspace/dev/uniserve-v1/target/agents/e5` (`E5_BIN=/workspace/dev/uniserve-v1/target/agents/e5/release`), whose SHA-256 each `host-start-<point>.txt` records; evidence of any earlier binary is not counted. `remote-transfer-slice` (`artifacts/ownership/e5/slices/`) ran on the earlier binaries; the leader held no request unrouted during it (`evoserve_requests_held` stayed 0), so the bound could not act, and it stands as the remote setup's slice. A one-host slice may also run on a free GPU of `rank-0` or `rank-4` under its `rank-<host>-<gpu>.lock` (hosts granted for GPU tests, with their own disk for the host-local caches of section 1), one harness per host as the harness's host lock enforces; a slice off `rank-2` runs its daemon under a runtime directory of its own (`XDG_RUNTIME_DIR=/tmp/e5-slice-<UTC>`).
3. The handler's fallback in every instance (2026-11-30, after the third `plugin-slice`, before any formal point). That slice (`artifacts/ownership/e5/slices/plugin-slice/`, binaries of amendment 2) logged 16 faults of the one faulting handler over 20 s: the engine unregistered a faulted handler only in the pooled instance whose call faulted, and every other instance of the program kept serving it. The repair `fix(engine)` of this experiment (`disable a faulted deployment handler in every instance of the program`) disables it in every instance the engine hands out after the fault. From this amendment on, the remaining slices and every formal point run `evoserve` and `evoserve-eval` built from that commit, in the same target directory as amendment 2, which carries both repairs; `plugin-slice` and `deadline-slice` stand as their kinds' slices, as the repair changes how many instances fault, not the setup they prove.
4. The second host (2026-11-30, before any remote slice on the repaired binaries). The 16 GPUs of `rank-3` were held under their locks by other work for over an hour, so a remote point's second host is the first of `rank-3`, `rank-4` and `rank-0` (the hosts granted for GPU tests, on the same fabric) with a GPU free under its lock, tried in that order at each attempt; the point records the host and GPU it took (`peer-start-<point>.txt`, `peer-end-<point>.txt`) and its transfer calibration on that host's GPU. Everything else of section 3's remote deployment holds; a slice and the formal point of one target may run with different second hosts, which the report states.
5. The handler's fallback keyed by module (2026-11-30, after the first `plugin-run`, before the formal points it governs). That run (`artifacts/ownership/e5/superseded/plugin-run-20261130T1711Z-handler-disabled-across-programs/`) served five of its ten `handler` cycles without the cycle's handler ever answering: the repair of amendment 3 let an instance of the program an update replaced teach its disabled handler to the new program. The repair `fix(engine)` of this experiment (`disable a faulted handler only in instances of the deployment module it faulted in`) keys each disabled handler by its module. From this amendment on, `plugin-run`, `deadline-run` and the remote slices and points run `evoserve` built from that commit (`evoserve-eval` is unchanged: SHA-256 `4d00bd7159b1d491bf6abaa875ba654c3aac41cc4ba5914bb092e04e219788bb`). `control` stands as the reference on the binaries of amendment 3: it mounts no faulting plugin, so no handler is ever disabled in it and the two repairs serve it alike, and its outputs are the model's.
6. The second host's candidates (2026-11-30, before any formal remote point). `rank-0` became a formal measurement host, so from this amendment on a remote point's second host is the first of `rank-3` and `rank-4` with a GPU free under its lock; `remote-daemon-slice` ran with `rank-0` as its second host before this amendment and stands as its kind's slice.
7. The measurement lock and the evaluator's tooling (2026-11-30, after the formal points of this protocol; it governs only runs from this amendment on). The launcher no longer assumes the lock's path: it takes the host's measurement lock that `EVOSERVE_MEASURE_LOCK` names through `tools/cases/scripts/measure_lock.sh`, through its caller's descriptor when it runs under `flock -x LOCK`, and `evoserve-eval run` takes the same lock through the descriptor it inherits instead of a lock of its own in the temporary directory, so every launcher of a host and the evaluator form one lock domain. On this protocol's measurement host the variable names the lock the formal points held, `specs/gpu-locks/<host>-measure.lock` of the measuring checkout. The evaluator also records the launch's shareable provenance apart from its configuration (environment values only of `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER` and a server's `publish_environment`; other variables by name), sends a point's requests to the client endpoint a readiness record reports, and acts on a change with `phase` only while that phase is active. Workload, load, metrics, windows and pass criteria are unchanged.
