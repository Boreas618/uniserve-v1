# EvoServe Live Server Operations, Probing & Measurement Playbook

This reference covers end-to-end operational procedures for deploying, hot-updating, profiling, benchmarking, and verifying a live EvoServe server without restarting processes or losing GPU state.

---

## 1. Deployment Packages & Sibling Switch Packages

A EvoServe deployment is fully defined by a Rust package manifest (`Cargo.toml`) under `[package.metadata.evoserve]`—there are no CLI tuning flags or hidden configuration environment variables:

```toml
[package]
name = "<deployment-name>"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
evoserve = { path = "<path-to-sdk-evoserve>" }

[package.metadata.evoserve]
model_dir = "<model-dir>"
served_model_name = "<served-model-name>"
max_model_len = 131072
mem_fraction_static = 0.88
max_running_requests = 128
max_num_batched_tokens = 16384
tensor_parallel_size = 4
data_parallel_size = 1

[package.metadata.evoserve.kv_cache_config]
block_size = 128

[package.metadata.evoserve.admin_config]
host = "0.0.0.0"
port = 8000 # <port>

[package.metadata.evoserve.speculative_config]
num_draft_tokens = 3
rejection_sample_method = "synthetic"
synthetic_acceptance_length = 3.25

[package.metadata.evoserve.cuda_graph_config]
decode_batch_sizes = [1, 8, 16, 32, 64, 128]
prefill_token_sizes = [64, 256, 1024, 4096, 8192, 16384]

[package.metadata.evoserve.worker_config]
report_period = "250ms"

[package.metadata.evoserve.scheduler_config]
chunked_prefill_size = 16384

[package.metadata.evoserve.update_config]
trial = "2s"

[workspace]
```

### Sibling Packages Sharing `<deployment-name>`

Keep sibling packages with the **exact same `package.name`** so `evoserve serve <dir>` routes to the same running `daemon.sock` and hot-switches cleanly:

- **`<package-dir>`**: Primary production/benchmark package (no device probes).
- **`<probe-package-dir>`**: Identical manifest plus `latency` probe dependency and `latency::register();` in `src/main.rs` to attach `%globaltimer` per-kernel timing (`kernel_seconds`).
- **`<nospec-package-dir>`**: `num_draft_tokens = 0` for capturing greedy non-speculative reference completions.
- **`<spec-package-dir>`**: Speculative decoding with real rejection sampling (no synthetic acceptance) for greedy losslessness verification against `<nospec-package-dir>`.
- **`<qd2-package-dir>`**: Adds `[package.metadata.evoserve.device_config] queue_depth = 2` for evaluating overlapped multi-in-flight scheduling.

### Kernel Sources vs. Wasm Module Digests

- Files inside any path package's `kernels/` directory (`.cu`, `.h`, `.py`) are tracked as **kernel source data** via `evoserve::kernel_file!(workspace_name, rel_path)` and cached by content digest under `$XDG_CACHE_HOME/evoserve/kernels/<digest>`. They are excluded from the Wasm module digest.
- **Fast kernel-source patch path**: When only `kernels/` files change and kernel argument signatures, compile-time launch geometry, and cluster/launch modes stay unchanged, the engine runs `ops::Generation::replaced` + `platform::Graph::with_functions`—recompiling only the modified cubins/modules and cloning affected CUDA Graphs with patched kernel nodes (zero model reload, zero full bucket profiling, zero full recapture).
- **Device-slice `generation` path**: Changing Rust dispatch logic, kernel registration, or model forward code inside `packages/` changes the device slice and triggers an in-process `generation` update that **reuses retained GPU weights zero-copy** and recaptures only buckets whose launch table changed.
- **Host-only `program` path**: Editing `Schedule`, `Handler`, `Processor`, `Controller`, `KvPolicy`, or host-only `Probe` code keeps the device slice byte-identical; replica 0 builds once, distributes `.wasm` bytes to peers, and swaps at the next step boundary with zero capture or shadow work.

---

## 2. Environment Isolation, GPU Ownership & Serialization

### XDG Directory Isolation

Every invocation (`evoserve serve` startup, hot updates, and `evoserve stats`) must export identical XDG variables:

```bash
export XDG_RUNTIME_DIR=<runtime-dir>
export XDG_STATE_HOME=<state-dir>
export XDG_CACHE_HOME=<cache-dir>
```

- `$XDG_RUNTIME_DIR/evoserve/deployments/<deployment-name>/` holds `daemon.sock`, `storage-server.sock`, `storage-server.ready`, and `storage-server.lock`.
- `$XDG_STATE_HOME/evoserve/deployments/<deployment-name>/revisions/<N>/` persists `source/`, `module_keys`, and `revision.toml`, with `current` pointing to the converged revision. Roll back to any prior converged state by running `evoserve serve "$XDG_STATE_HOME/evoserve/deployments/<deployment-name>/revisions/<prev>/source"`.
- Node-wide `/tmp/evoserve-gpus` claims GPU ordinals per deployment (respecting `CUDA_VISIBLE_DEVICES`), preventing concurrent deployments from colliding on the same GPUs.

### Serializing Live Operations with `flock`

Wrap all live-server operations—pushes, probe switches, benchmarks, and lossless checks—under a single host-local lock file so concurrent jobs never interleave updates or contaminate benchmark windows:

```bash
flock <ops.lock> bash -c '
  target/release/evoserve serve <package-dir>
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

- **Kernel / model / schedule / probe edits (`packages/`)**: Do **not** rebuild `evoserve-cli`. Invoke the existing `target/release/evoserve serve <package-dir>` directly so the daemon sees an identical binary digest and executes an in-process `effect generation` (or `program`) over retained weights and existing KV prefix cache.
- **Native runtime edits (`backends/`, `core/`, `sdk/`, `cli/`)**: Run `cargo build --release -p evoserve-cli`, then run `target/release/evoserve serve <package-dir>`. The daemon detects the new executable digest, `exec`s into the new binary in place, spawns a target `epoch` alongside the serving engine, migrates/drains active requests, and retires the old epoch.
- **Fast tuning trial window**: Set `update_config.trial = "2s"` in development/tuning packages (default is `30s`) so converged updates commit promptly without idle waiting.

---

## 4. Shadow Sandbox Verification

Before a `generation` loads anything, the engine's resident shadow sandbox, a process of its own holding every rank of the engine over the serving weights mapped read-only, runs a fixed probe suite with the candidate and judges it against the serving generation's baseline. A refusal aborts the update (`PrepareFailed`) while serving traffic continues undisturbed; no live traffic is needed.

- **Probe suite**: prompts of 128 + 61 tokens and 55 tokens (partial tiles), 16 decodes across a page boundary, decodes of two rows, from `max_model_len >= 2048` a 512 + 255 token prompt past a sparse indexer's top-k and window, and with speculation one- and four-row verifications (drafts read back). Prompts read fixed reasoning and code passages through the checkpoint's `tokenizer.json`, so a 384-expert MoE routes them as real text; random token ids put the router in a flat regime where a 1-ULP reordering swaps an expert.
- **Graded judgement (`worker_config.shadow`, all `step` effect)**: hard floor — NaN/Inf or a suite mismatch refuses at once; `l_inf <= strict_tolerance` (0.016) passes; between it and `logit_ceiling` (0.25) a candidate passes only with `js_max <= 0.008` nats, `l1_mean <= 0.08`, `top1_dlogp_p95 <= 0.25`, every differing choice a near tie (`near_tie` 0.5 nats, vLLM's `check_logprobs_close` rule), and, for a kernel-source change, every changed call within `operator_tolerance` (0.02) in a same-input per-operator comparison on the worst step. A refusal only up to 1.25x past the ceiling or the operator bound, with clean distributions, gets one clean re-run (atomic accumulation order varies). A call's consumed scratch input (`Arg::Clobber`, e.g. the partial sum of `all_reduce_add_rms_norm`) is not compared.
- **Reading a verdict**: the server log line `the shadow sandbox computed the generation's probe steps` carries `verdict`, `l_inf`, `js_mean`/`js_max`, `l1_mean`, `top1_dlogp_p50/p95/max`, `near_tie_pass`, `flips`, `draft_mismatches`, the worst step and the worst operator with its difference; a refusal's reason names the failed bounds, the step and the operator.
- **Commit and memory**: a commit whose candidate flipped a token recomputes the baseline free-running; after every commit or discard the sandbox unloads the modules no generation references any more.
- **Using the sandbox as an immediate numerical detector**: identity rewrites show `l_inf = 0.0` exactly, accumulation reorderings a small `l_inf` with clean distributions, and defects (non-coherent reads, sign errors, tails out of bounds) a refusal at their operator.

---

## 5. Post-Convergence Background Capture Quiet Period (`>= 28 s`)

When `evoserve serve` prints `revision N converged`, the hot buckets have switched, while background worker threads continue recapturing cold CUDA Graph buckets and recreating KV cache VMM segments. Benchmarking during this window mixes capture/VMM overhead directly into step latency.

Watch `<server.log>` for these two engine log emitters:

```text
INFO 11-30 08:50:18 [capture.rs:581] a bucket was captured beside the serving graphs ...
INFO 11-30 08:50:19 [planes.rs:1392] created the segments again ...
```

### Quiet-Period Waiter (Prepending the Missing Year)

Engine log lines use `MM-DD HH:MM:SS` **without a year**. Prepend the current UTC year before calling `strptime` (otherwise `strptime` defaults to year `1900` and miscomputes elapsed silence):

```bash
python3 - <<'PY'
import datetime, re, sys, time

LOG = "<server.log>"
PAT = re.compile(r"INFO (\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[(?:capture\.rs|planes\.rs):")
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

1. Hot-switch to `<probe-package-dir>` (registers `packages/probes/latency`, bracketing every kernel launch with single-thread `range_marker` `%globaltimer` stamps into pinned double buffers without host sync):
   ```bash
   target/release/evoserve serve <probe-package-dir>
   ```
2. Wait for the `>= 28 s` quiet period, then drive steady-state traffic at a single target batch size (e.g., BS=1, BS=8, BS=64, or BS=128).
3. Query the per-kernel histogram over the trailing window, split into 10-second sub-buckets so you can isolate pure steady-state decode intervals (discarding initial buckets containing prefill kernels such as `rotary_factors`, `causal_conv1d`, or `gated_delta_rule` chunked prefill):
   ```bash
   target/release/evoserve stats --last 30 --every 10 <probe-package-dir> kernel_seconds
   ```
4. **Immediately switch back to `<package-dir>`**:
   ```bash
   target/release/evoserve serve <package-dir>
   ```

### Zero-Probe SQL & Perfetto Host Timelines

Query the daemon's read-only SQL endpoint on `<admin.sock>` at any time without attaching device probes:

```bash
ADMIN=$(find "$XDG_RUNTIME_DIR/evoserve" -name admin.sock 2>/dev/null | head -1)
q() { curl -s --unix-socket "$ADMIN" -G http://admin/admin/query --data-urlencode "q=$1"; }

# Recent revision outcomes, effects, and convergence durations
q "SELECT fields['revision'] AS rev, fields['effect'] AS eff, fields['result'] AS res,
          fields['seconds'] AS sec, fields['reason'] AS reason
   FROM events WHERE kind = 'revision' ORDER BY time DESC LIMIT 10"

# Live kernel inventory (verify new kernels/tactics are actually launched)
q "SELECT labels['op'] AS op, labels['kernel'] AS kernel, sum(value) AS launches
   FROM stats WHERE name = 'evoserve_kernel_launches_total'
     AND time > now() - INTERVAL '2 minutes'
   GROUP BY 1, 2 ORDER BY launches DESC"

# Always-on CUPTI stream busy vs. gap seconds (detect host scheduling bubbles)
q "SELECT labels['stream'] AS stream, labels['state'] AS state, sum(value) AS sec
   FROM stats WHERE name = 'evoserve_stream_seconds_total'
     AND time > now() - INTERVAL '30 seconds'
   GROUP BY 1, 2"

# Export recent daemon/scheduler/worker/storage spans to Perfetto JSON
target/release/evoserve-profile timeline --admin "unix:$ADMIN" --last 5 -o /tmp/recent.json
```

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
   - Unexplained spikes in `tpot_p99_ms` or single-point regressions usually correlate with concurrent `capture.rs` or `planes.rs` lines in `<server.log>` from an insufficient quiet period.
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
- Compile-environment tests (when touching compile infrastructure): `uv run --frozen --offline pytest -q backends/compile/python/tests`
- Working tree hygiene: `git diff --check` and `git status --short`.

---

## 9. Deep Runtime & Hot-Update Pitfalls

1. **Missing `written_layouts` / `profile_difference` in the shadow sandbox**:
   - Bucket profiling (`Graphs::profile_bucket`) must accumulate `context.take_written_layouts()` into graph state, and the sandbox loads `ops::comparison::profile_difference(...)` for those layouts before its first per-operator comparison. Without both, adding a kernel with a previously unseen output `(dtype, rank)` fails the comparison because the difference kernel was never compiled.
2. **Adding Replicated Weights Under a Full KV Cache**:
   - At `mem_fraction_static = 0.88`, remaining HBM is allocated to the KV pool. Replicating a weight tensor across TP ranks (or triggering an unintended `epoch` with dual-process coexistence) reduces available quota, forcing `ResizeCache(MakeRoom)` (`planes.rs` releasing segments for ~1.3 s) followed by incremental segment recreation and graph renewals. The shadow sandbox's own device memory (its probe cache, one region per rank, the candidate's modules) also comes out of what the engine leaves free.
3. **A Kernel That Consumes Its Input**:
   - When an operator's input is scratch the call may overwrite (the partial sum `x` of `all_reduce_add_rms_norm`, which one kernel reduces in place and another leaves as it was), declare it `Arg::Clobber` in the op's `arguments`: the shadow comparison then shadows and restores it but compares only the call's result.
4. **Auxiliary Streams Under `CaptureMode::Relaxed`**:
   - Background CUDA Graph capture threads run concurrently with the serving stream. Any custom operator that forks an auxiliary CUDA stream (such as two-stream MoE shared-expert overlap) must maintain a 1-to-1 `(device, main_stream) -> (aux_stream, fork_ev, join_ev)` `StreamRegistry`—never share one auxiliary stream across distinct main streams.
5. **Pinned Buffer Deallocation vs. NCCL Deadlock**:
   - Calling `cuMemFreeHost` on TP ranks concurrently with active NCCL collectives can trigger a CUDA driver lock AB-BA deadlock. Retire superseded pinned readback buffers only at quiescent boundaries.
6. **C++ Shared Library Symbol Isolation Across Generations**:
   - Native CUDA `.so` modules from successive `generation` updates coexist inside one engine process. Always compile them with `-fno-gnu-unique` and a linker version script exporting only `evoserve_*` entry points to prevent cross-generation symbol interposition and pinned unload handles.
