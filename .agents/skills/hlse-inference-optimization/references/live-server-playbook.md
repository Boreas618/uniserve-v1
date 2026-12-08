# HLSE Live Server Operations, Probing & Measurement Playbook

This reference covers end-to-end operational procedures for deploying, hot-updating, profiling, benchmarking, and verifying a live HLSE server without restarting processes or losing GPU state.

---

## 1. Deployment Packages & Sibling Switch Packages

An HLSE deployment is fully defined by a Rust package manifest (`Cargo.toml`) under `[package.metadata.hlse]`—there are no CLI tuning flags or hidden configuration environment variables:

```toml
[package]
name = "<deployment-name>"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
hlse = { path = "<path-to-sdk-hlse>" }

[package.metadata.hlse]
model_dir = "<model-dir>"
served_model_name = "<served-model-name>"
max_model_len = 131072
mem_fraction_static = 0.88
max_running_requests = 128
max_num_batched_tokens = 16384
tensor_parallel_size = 4
data_parallel_size = 1

[package.metadata.hlse.kv_cache_config]
block_size = 128

[package.metadata.hlse.admin_config]
host = "0.0.0.0"
port = 8000 # <port>

[package.metadata.hlse.speculative_config]
num_draft_tokens = 3
rejection_sample_method = "synthetic"
synthetic_acceptance_length = 3.25

[package.metadata.hlse.cuda_graph_config]
decode_batch_sizes = [1, 8, 16, 32, 64, 128]
prefill_token_sizes = [64, 256, 1024, 4096, 8192, 16384]

[package.metadata.hlse.worker_config]
report_period = "250ms"

[package.metadata.hlse.scheduler_config]
chunked_prefill_size = 16384

[package.metadata.hlse.update_config]
trial = "2s"

[workspace]
```

### Sibling Packages Sharing `<deployment-name>`

Keep sibling packages with the **exact same `package.name`** so `hlse serve <dir>` routes to the same running `daemon.sock` and hot-switches cleanly:

- **`<package-dir>`**: Primary production/benchmark package (no device probes).
- **`<probe-package-dir>`**: Identical manifest plus `probes` (`packages/probes`) dependency and `probes::latency::register();` in `src/main.rs` to attach `%globaltimer` per-kernel timing (`kernel_seconds`).
- **`<nospec-package-dir>`**: `num_draft_tokens = 0` for capturing greedy non-speculative reference completions.
- **`<spec-package-dir>`**: Speculative decoding with real rejection sampling (no synthetic acceptance) for greedy losslessness verification against `<nospec-package-dir>`.
- **`<qd2-package-dir>`**: Adds `[package.metadata.hlse.device_config] queue_depth = 2` for evaluating overlapped multi-in-flight scheduling.

### Kernel Sources vs. Wasm Module Digests

- Files inside any path package's `kernels/` directory (`.cu`, `.h`, `.py`) are tracked as **kernel source data** via `hlse::kernel_file!(workspace_name, rel_path)` and cached by content digest under `$XDG_CACHE_HOME/hlse/kernels/<digest>`. They are excluded from the Wasm module digest.
- **Fast kernel-source patch path**: When only `kernels/` files change and kernel argument signatures, compile-time launch geometry, and cluster/launch modes stay unchanged, the engine runs `ops::Generation::replaced` + `platform::Graph::with_functions`—recompiling only the modified cubins/modules and cloning affected CUDA Graphs with patched kernel nodes (zero model reload, zero full bucket profiling, zero full recapture).
- **Device-slice `generation` path**: Changing Rust dispatch logic, kernel registration, or model forward code inside `packages/` changes the device slice and triggers an in-process `generation` update that **reuses retained GPU weights zero-copy** and recaptures only buckets whose launch table changed.
- **Host-only `program` path**: Editing `Schedule`, `Handler`, `Processor`, `Controller`, `KvConnector`, `Allocator`, or host-only `Probe` code keeps the device slice byte-identical; replica 0 builds once, distributes `.wasm` bytes to peers, and swaps at the next step boundary with zero graph capture or `Sanitizer` work.

---

## 2. Environment Isolation, GPU Ownership & Serialization

### XDG Directory Isolation

Every invocation (`hlse serve` startup, hot updates, and `hlse stats`) must export identical XDG variables:

```bash
export XDG_RUNTIME_DIR=<runtime-dir>
export XDG_STATE_HOME=<state-dir>
export XDG_CACHE_HOME=<cache-dir>
```

- `$XDG_RUNTIME_DIR/hlse/deployments/<deployment-name>/` holds `daemon.sock`, `storage-server.sock`, `storage-server.ready`, and `storage-server.lock`.
- `$XDG_STATE_HOME/hlse/deployments/<deployment-name>/revisions/<N>/` persists `source/`, `module_keys`, and `revision.toml`, with `current` pointing to the converged revision. Roll back to any prior converged state by running `hlse serve "$XDG_STATE_HOME/hlse/deployments/<deployment-name>/revisions/<prev>/source"`.
- Node-wide `/tmp/hlse-gpus` claims GPU ordinals per deployment (respecting `CUDA_VISIBLE_DEVICES`), preventing concurrent deployments from colliding on the same GPUs.

### Serializing Live Operations with `flock`

Wrap all live-server operations—pushes, probe switches, benchmarks, and lossless checks—under a single host-local lock file so concurrent jobs never interleave updates or contaminate benchmark windows. When invoking `hlse-eval run`, export `HLSE_MEASURE_LOCK` pointing to that same lock file (`hlse-eval` requires `HLSE_MEASURE_LOCK` and automatically detects and reuses an inherited `flock(2)` descriptor passed down by `flock "$HLSE_MEASURE_LOCK"`):

```bash
export HLSE_MEASURE_LOCK=<ops.lock>
flock "$HLSE_MEASURE_LOCK" bash -c '
  target/release/hlse serve <package-dir>
'
```

---

## 3. Pre-Push Compile Gate & Pushing Updates

### Compile Gate

Validate both the native workspace and the offline `wasm32-unknown-unknown` build (matching the engine's exact custom `getrandom` flag) before pushing to the live server:

```bash
cargo check --release --workspace --all-targets

WASM_FLAGS='target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\""]'
for manifest in packages/builtins/Cargo.toml <package-dir>/Cargo.toml; do
  cargo check --release --offline --target wasm32-unknown-unknown \
    --config "$WASM_FLAGS" \
    --target-dir target/gate \
    --manifest-path "$manifest"
done
```

### Selecting `generation` vs. `epoch`

- **Kernel / model / schedule / probe edits (`packages/`)**: Do **not** rebuild `hlse-cli`. Invoke the existing `target/release/hlse serve <package-dir>` directly so the daemon sees an identical binary digest and executes an in-process `effect generation` (or `program`) over retained weights and existing KV prefix cache.
- **Same-build `epoch` updates (parallelism, KV layout, checkpoint, `builder_config`)**: Without rebuilding `hlse-cli`, each node's daemon multiplexes the target epoch as a new logical `EpochSlot` inside its persistent `EngineHost` (`--host-control FD`, `ToHost::SpawnEpoch`), isolating each slot's device build and kernel sources via thread-scoped `ops::SourceScope`. Co-resident slots reuse primary CUDA contexts, recycle adaptive coarse physical slabs from `SlabPool` (`adaptive_slab_bytes`: `16 MiB` on 8–24 GiB, `64 MiB` on 80 GiB H100, `128 MiB` on 180–192 GiB GB200, aligned to VMM granularity) via `SlabLease` with zero `cuMemCreate`/`cuMemRelease` churn, and execute same-PID device-to-device KV imports directly in-process on `CopyEngine` via Storage Server protocol v57 (`Event::LocalCopy` / `Request::LocalCopyDone`, over `DeviceBufferRegistry`) without Transfer Server IPC round-trips.
- **Native runtime edits (`backends/`, `core/`, `sdk/`, `cli/`)**: Run `cargo build --release -p hlse-cli`, then run `target/release/hlse serve <package-dir>`. The daemon detects the new executable digest, executes a live dual-process `Switchover` (`Checkpointable` + `FdTable` + `serve --succeed FD`, pre-copying `StorageServer` snapshots while serving), spawns an isolated standalone target `hlse engine` process for the new build, migrates/drains active requests (via the Transfer Server across separate PIDs), and retires the old epoch.
- **Fast tuning trial window**: Set `update_config.trial = "2s"` in development/tuning packages (default is `30s`) so converged updates commit promptly without idle waiting.

---

## 4. On-Demand Colocated `Sanitizer` Verification

Before a `generation` loads anything (or a target `epoch` promotes), the engine spawns an on-demand colocated `Sanitizer` (`hlse engine --sanitizer`, `0` idle workers at cold start) in an independent non-MPS child process over the serving `WeightStore` mapped read-only, bounded outside the serving quota by `sanitizer_config.memory_limit` (default `2GiB`, `QuotaClass::DeviceRoomOnly` / `StorageTag::Sanitizer`). A refusal aborts the update (`PrepareFailed`) while serving traffic continues undisturbed, and the `Sanitizer` exits cleanly immediately after delivering its verdict.

- **Real `ReplayBuffer` traffic (no synthetic fallback)**: `Sanitizer` replays real captured prefill and decode batches from the leader's pure-host-RAM `ReplayBuffer` (bounded by `sanitizer_config.replay_tokens = 8192` and `sanitizer_config.memory_limit`). On a freshly started or idle server whose `ReplayBuffer` is empty, send at least one real inference request before triggering an update.
- **Pinned Gen 0 `GoldenRef`, `PoisonPool`, and `D = 4` rollout**: Each epoch pins its initial Gen 0 `GoldenRef` so multi-generation tuning never accumulates drift. Every unallocated and bystander KV page of the sanitizer's `PoisonPool` is filled with `0x7FC0_0000` (quiet NaN), followed by prefix reconstruction, captured-batch replay, and `D = 4` teacher-forced decode steps. Hard floor: `0` crashes, `0` timeouts, `0` hardware GPU faults, `0` non-finite logits, and `poison_tampered_bytes = 0`.
- **Matched-sample `B/2` self-calibrated `NumericGate` (`sanitizer_config`, `step` effect)**: `GoldenRef` runs the `B`-row batch split in half (`B/2 + B/2`) to measure natural floating-point and MoE-routing Jensen–Shannon divergence (`eps_nat_max`, `eps_nat_mean`, in nats). A candidate passes iff `d_max <= tolerance * max(eps_nat_max, 1e-4)` and `d_mean <= tolerance * max(eps_nat_mean, 1e-4)` and both remain below the internal catastrophic ceiling `0.25`, where `tolerance` is `sanitizer_config.tolerance` (default `2.0`, fixed and never relaxed). Per-operator `OperatorCheck` runs only offline after a `Verdict::Refused` as diagnostic localization, so cross-operator fusions pass naturally. A call's consumed scratch input (`Arg::Clobber`, e.g. the partial sum of `all_reduce_add_rms_norm`) is preserved and excluded from input comparison during offline diagnostics.
- **Reading a verdict**: the server log line `the sanitizer evaluated the candidate generation on real ReplayBuffer traffic` (or `the sanitizer judged the epoch update's target against its predecessor` for epochs) carries `verdict` (`Admitted` or `Refused`), `d_max`, `d_mean`, `eps_nat_max`, `eps_nat_mean`, `max_bound`, `mean_bound`, `poison_tampered_bytes`, `non_finite_rows`, and (on refusal) the worst step and offline `worst_operator`. Module compilation is bounded by `builder_config.timeout` (`5m`) and replay judgement by `sanitizer_config.timeout` (`5m`).
- **Using `Sanitizer` as an immediate numerical detector**: identity rewrites achieve near-zero JSD (`d_max ≈ 0`), legal accumulation reorderings stay within the calibrated `B/2` noise envelope, and kernel defects (non-coherent reads, sign errors, out-of-bounds writes into `PoisonPool`) trigger an immediate refusal with `worst_operator` or `poison_tampered_bytes > 0`.

---

## 5. Post-Convergence Background Capture Quiet Period (`>= 28 s`)

When `hlse serve` prints `revision N converged`, the hot buckets have switched, while background worker threads (`CaptureCoordinator` / `TwoTierGate`) may continue recapturing cold CUDA Graph buckets or finishing post-switch `Arena` segment adjustments. Benchmarking during this window mixes background capture overhead directly into step latency.

Watch `<server.log>` for background capture or VMM segment emitters:

```text
INFO 11-30 08:50:18 [capture.rs:581] a bucket was captured beside the serving graphs ...
```

### Quiet-Period Waiter (Prepending the Missing Year)

Engine log lines use `MM-DD HH:MM:SS` **without a year**. Prepend the current UTC year before calling `strptime` (otherwise `strptime` defaults to year `1900` and miscomputes elapsed silence):

```bash
python3 - <<'PY'
import datetime, re, time

LOG = "<server.log>"
PAT = re.compile(r"INFO (\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[(?:capture\.rs|arena\.rs|segments\.rs):")
QUIET_S = 28.0

while True:
    last_ts = None
    with open(LOG, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 512 * 1024))
        for line in f.read().decode("utf-8", "ignore").splitlines():
            m = PAT.search(line)
            if m:
                now = datetime.datetime.now(datetime.timezone.utc)
                ts = datetime.datetime.strptime(
                    f"{now.year}-{m.group(1)}", "%Y-%m-%d %H:%M:%S"
                ).replace(tzinfo=datetime.timezone.utc)
                if ts > now + datetime.timedelta(days=1):
                    ts = ts.replace(year=now.year - 1)
                last_ts = ts
    now = datetime.datetime.now(datetime.timezone.utc)
    quiet = (now - last_ts).total_seconds() if last_ts else QUIET_S
    if quiet >= QUIET_S:
        print(f"Quiet for {quiet:.1f}s (>= {QUIET_S}s), ready to measure.")
        break
    time.sleep(max(1.0, min(5.0, QUIET_S - quiet)))
PY
```

---

## 6. Live `%globaltimer` Kernel Probing & Admin SQL Observation

### Hot-Switching the Device Kernel Probe

1. Hot-switch to `<probe-package-dir>` (registers `packages/probes` `probes::latency`, bracketing every kernel launch with single-thread `range_marker` `%globaltimer` stamps into pinned double buffers without host sync):
   ```bash
   target/release/hlse serve <probe-package-dir>
   ```
2. Wait for the `>= 28 s` quiet period, then drive steady-state traffic at a single target batch size (e.g., BS=1, BS=8, BS=64, or BS=128).
3. Query the per-kernel histogram over the trailing window, split into 10-second sub-buckets so you can isolate pure steady-state decode intervals (discarding initial buckets containing prefill kernels such as `rotary_factors`, `causal_conv1d`, or `gated_delta_rule` chunked prefill):
   ```bash
   target/release/hlse stats --last 30 --every 10 <probe-package-dir> kernel_seconds
   ```
4. **Immediately switch back to `<package-dir>`**:
   ```bash
   target/release/hlse serve <package-dir>
   ```

### Zero-Probe SQL & Perfetto Host Timelines

Query the daemon's read-only SQL endpoint on `<admin.sock>` at any time without attaching device probes:

```bash
ADMIN="$XDG_RUNTIME_DIR/hlse/deployments/<deployment-name>/admin.sock"
q() { curl -s --unix-socket "$ADMIN" -G http://admin/admin/query --data-urlencode "q=$1"; }

# Recent revision outcomes, effects, and convergence durations
q "SELECT fields['revision'] AS rev, fields['effect'] AS eff, fields['result'] AS res,
          fields['seconds'] AS sec, fields['reason'] AS reason
   FROM events WHERE kind = 'revision' ORDER BY time DESC LIMIT 10"

# Live kernel inventory (verify new kernels/tactics are actually launched)
q "SELECT labels['op'] AS op, labels['kernel'] AS kernel, sum(value) AS launches
   FROM stats WHERE name = 'hlse_kernel_launches_total'
     AND time > now() - INTERVAL '2 minutes'
   GROUP BY 1, 2 ORDER BY launches DESC"

# Always-on CUPTI stream busy vs. gap seconds (detect host scheduling bubbles)
q "SELECT labels['stream'] AS stream, labels['state'] AS state, sum(value) AS sec
   FROM stats WHERE name = 'hlse_stream_seconds_total'
     AND time > now() - INTERVAL '30 seconds'
   GROUP BY 1, 2"

# Export recent daemon/scheduler/worker/storage spans to Perfetto JSON
target/release/hlse-profile timeline --admin "unix:$ADMIN" --last 5 -o /tmp/recent.json
```

### Stall, Lock-Contention & Slow-Driver Diagnosis

Diagnose scheduling bubbles, mutex contention, and CUDA driver stalls using the existing lean observability channels without adding probes or parallel ring buffers:

1. **Per-thread `service::span` rings (`events WHERE kind = 'span'`)**: Every process records request and batch stages lock-free into per-thread `service::span` rings (`sdk/service/src/span.rs`), queried via `/admin/query` or exported with `hlse-profile timeline` to inspect exact daemon → handler → scheduler → worker → storage stage gaps.
2. **`hlse stats` SQL & `/metrics` Prometheus histograms**: Check GPU step latency distributions (`engine::profiling::stats`) and always-on CUPTI stream busy vs. gap time (`hlse_stream_seconds_total` when `profiling_config.counters = true`) directly from `stats` or `/metrics`.
3. **Host mutex contention warnings (`service::lock`)**: All workspace mutexes enter through `service::lock` (`sdk/service/src/lib.rs`), keeping the uncontended `try_lock()` path zero-overhead and emitting rate-limited `tracing::warn!` lines in `<server.log>` with the `#[track_caller]` call site when lock waits exceed threshold.
4. **Slow CUDA FFI & `driver_gate` warnings (`platform::set_slow_op_sink`)**: Engine and Storage Server processes wire `platform::set_slow_op_sink` directly to rate-limited `tracing::warn!` in `<server.log>`, attributing slow driver calls (`cuMemCreate`, `cuMemMap`, `cuMemRelease`, `cuMemHostRegister_v2`, `cuGraphInstantiateWithFlags`, `cuLibraryLoadData`, `cuMulticast*`) and `driver_gate` waits (with holder `tag@file:line`) with zero overhead below threshold.

---

## 7. Measurement Hygiene & Artifact Detection

### Long-Context Steady-State Benchmark Framing

For 128K decode Pareto sweeps, warm a shared cached prefix (e.g., `124,940` tokens) and issue `BS ∈ {1, 8, 16, 32, 64, 128}` concurrent requests each appending a unique non-cached suffix (e.g., `4,096` tokens). Every request computes genuine uncached suffix prefill, maintains independent recurrent/KV state, and scans the full 128K context through general PagedAttention.

### Four Common Measurement Artifacts

1. **`report_period = "250ms"` Tick Aliasing**:
   - Engine counters flush to `/metrics` every `worker_config.report_period` (e.g., `250 ms`). Short measurement windows (`< 1.0 s`) can drop or capture an extra 250 ms tick at the edges, causing ±10–25% apparent jitter.
   - **Fix**: Compute throughput and step latency strictly over a **jump-to-jump plateau window** where `running_requests == BS` and `generation_tokens_total` strictly advances, trim the first and last sample inside the plateau to exclude prefill/drain tails, and size output length so `plateau_s >= 1.8 s`.
2. **Triangulate Three Independent Readings**:
   - Benchmark plateau `step_ms`, `per_user_tok_s`, and `total_tok_s`;
   - Client-observed `client_overlap_s` (interval where all `BS` requests are simultaneously streaming tokens);
   - Server-side `inter_token_latency_seconds` (`p50`/`p99`) and `generation_tokens_total` logged once per second in `<server.log>`.
3. **Background Capture or VMM Noise**:
   - Unexplained spikes in `tpot_p99_ms` or single-point regressions usually correlate with concurrent `capture.rs` or background VMM range-map lines in `<server.log>` from an insufficient quiet period.
4. **Residual Probe Attachment**:
   - If mid-batch step latency jumps by ~2–3 ms across the board, confirm `<package-dir>` (not `<probe-package-dir>`) is the active revision.

---

## 8. Lossless Speculative Verification & Delivery Checks

### Three-Stage Live Greedy Losslessness Check

After modifying any numerical kernel, state storage dtype, routing kernel, or speculative drafting path:

1. Hot-switch to `<nospec-package-dir>` (`num_draft_tokens = 0`) and send a deterministic suite of `temperature = 0.0`, `top_p = 1.0` prompts covering arithmetic, code generation, logical reasoning, structured JSON, and long-context needle recall; record exact completions as the reference.
2. Hot-switch to `<spec-package-dir>` (real rejection sampling) and run the identical prompt suite, requiring **`exact = N/N`** and **`prefix_agree = 1.0`** on every prompt (comparing against the same build's non-speculative run rather than another serving framework whose numerics differ).
3. Hot-switch back to `<package-dir>`.

### Final Code & Lint Verification

- Targeted Rust unit tests: `cargo test --release -p <crate> --lib`
- Python build/compile scripts: `.venv/bin/python -m ruff check <paths>` and `.venv/bin/python -m ruff format --check <paths>`
- Kernel builder tests (when touching build infrastructure): `uv run --frozen --offline pytest -q backends/builder/python/tests`
- Working tree hygiene: `git diff --check` and `git status --short`.

---

## 9. Deep Runtime & Hot-Update Pitfalls

1. **Missing `written_layouts` / `profile_difference` in offline `Sanitizer` `OperatorCheck`**:
   - Bucket profiling (`Graphs::profile_bucket`) must accumulate `context.take_written_layouts()` into graph state, and the `Sanitizer` loads `ops::comparison::profile_difference(...)` for those layouts before running offline per-operator diagnostics on a refusal. Without both, adding a kernel with a previously unseen output `(dtype, rank)` cannot diagnose its operator diff.
2. **Adding Replicated Weights Under a Full KV Cache**:
   - At `mem_fraction_static = 0.85–0.88`, remaining HBM is allocated to the single-pool dynamic KV `Arena` (sized to `SlabPool`'s `adaptive_slab_bytes` 16–128 MiB coarse slab granularity and recycled across same-build co-resident `EpochSlot`s via `SlabLease`) under exact `DeviceStorage` accounting (`ReclaimQueue`). Replicating a weight tensor across TP ranks (or triggering an unintended `epoch` with co-resident `EpochSlot` or cross-build dual-process coexistence) reduces available quota, forcing `ReclaimQueue` to reclaim unheld cached KV (offloading to temporary host storage on shortfall) or cleanly refusing the update. For same-build co-resident slots, Storage Server v57 `LocalCopy` copies KV spans directly in-process via `CopyEngine` without Transfer Server staging overhead. The on-demand `Sanitizer` books its own device allocations outside the serving quota (`QuotaClass::DeviceRoomOnly`, `StorageTag::Sanitizer`, up to `sanitizer_config.memory_limit = "2GiB"`).
3. **A Kernel That Consumes Its Input**:
   - When an operator's input is scratch the call may overwrite (the partial sum `x` of `all_reduce_add_rms_norm`, which one kernel reduces in place and another leaves as it was), declare it `Arg::Clobber` in the op's `arguments`: offline `Sanitizer` `OperatorCheck` then saves and restores it while comparing only the call's output.
4. **Auxiliary Streams Under `CaptureMode::Relaxed`**:
   - Background CUDA Graph capture threads run concurrently with the serving stream. Any custom operator that forks an auxiliary CUDA stream (such as two-stream MoE shared-expert overlap) must maintain a 1-to-1 `(device, main_stream) -> (aux_stream, fork_ev, join_ev)` `StreamRegistry`—never share one auxiliary stream across distinct main streams.
5. **Pinned Buffer Deallocation vs. NCCL Deadlock**:
   - Calling `cuMemFreeHost` on TP ranks concurrently with active NCCL collectives can trigger a CUDA driver lock AB-BA deadlock. Retire superseded pinned readback buffers only at quiescent boundaries.
6. **C++ Shared Library Symbol Isolation Across Generations**:
   - Native CUDA `.so` modules from successive `generation` updates coexist inside one engine process. Always compile them with `-fno-gnu-unique` and a linker version script exporting only `hlse_*` entry points to prevent cross-generation symbol interposition and pinned unload handles.
