# Case studies (`tools/cases`)

The launchers, package and profile generators, baselines and reports of EvoServe's case studies and measured experiments. Every measurement point runs through `evoserve-eval` (`tools/eval`) under the benchmark rules of the repository: one benchmark server and one harness at a time on a host, each holding the host's measurement lock (`EVOSERVE_MEASURE_LOCK`, `scripts/measure_lock.sh`).

## Cases

| Directory | What it measures | Entry point |
| --- | --- | --- |
| `iteration/` | Case 1: a coding agent iterating on a served deployment's packages while a chat load runs | `serve.sh`, `harness.py`, `operator.py` |
| `shape/` | Case 2: prefill/decode splits and parallel layouts of one deployment, changed live, against static vLLM and SGLang splits (`scripts/pd.py`) | `serve.sh`, `profiles.toml` |
| `layers/` | Case 3: a sequence of live changes at every layer of the stack, against rolling restarts behind nginx (`scripts/rolling.py`) | `serve.sh`, `profiles.py` |
| `bespoke/` | Case 4: bespoke deployments (speculative decoding, expert parallelism, kernel and weight changes, video) against their baselines | `serve.sh`, `profiles.py` |
| `memory/` | Case 5: the buffer pool and the remote store under injected schedule faults and process failures | `serve.sh`, `profiles.py` |
| `composition/` | Two schedules composed by `hierarchical` (by role, by tenant) against one schedule | `protocol.md`, `run_point.sh` |
| `cost/` | Serving cost per token against vLLM and SGLang on one GPU | `protocol.md`, `run.sh` |
| `faults/` | Plugin, deadline and remote faults injected into a serving deployment | `protocol.md`, `run_point.sh` |
| `memory-shifting/` | Throughput under a workload whose memory demand shifts, against SGLang | `protocol.md`, `run_point.sh` |
| `microbatches/` | Decode throughput of an expert union's microbatches | `measure.sh` |
| `updates/` | The latency and serving gaps of hot updates of every kind | `protocol.md`, `run_point.sh` |

A directory with a `protocol.md` states its fixed protocol: workload, hardware, binaries, validity rules, outputs and amendments. Cases 1 to 5 run on an export of the tree under test that `scripts/tree.sh` prepares, and `scripts/queue.sh` writes their points' queue for the serial runner `scripts/serial.sh`.

## Configuration

Every launcher reads one set of variables, `scripts/env.sh` for the shell and `scripts/env.py` for Python. No default names a host or a machine-specific path: a value without a neutral default must be set where a case needs it, and the launcher stops with the remedy when it is missing.

| Variable | Default | Purpose |
| --- | --- | --- |
| `EVOSERVE_ROOT` | the checkout holding `tools/cases` | The repository |
| `EVOSERVE_ARTIFACTS_DIR` | `$EVOSERVE_ROOT/artifacts` | Results, run records, prompts (`cases/prompts/`) |
| `EVOSERVE_CASES_WORK` | `$EVOSERVE_ROOT/target/cases` | The shared work tree: tree exports, baseline environments (`envs/`), caches, logs and state; every process a launcher starts carries a `TMPDIR` under it, which is how the serial runner finds what a point left |
| `EVOSERVE_CASES_STATE` | `/var/tmp/evoserve-cases` | Host-local state at the same path on every host: buffer-pool traces, transfer calibrations, compiled modules |
| `EVOSERVE_TOOLS_BIN` | unset | A `PATH` prefix holding `cargo` and `uv` |
| `EVOSERVE_MODELS_DIR` | required where a case reads a local checkpoint | The directory of local checkpoints (`Qwen3.6-35B-A3B`, …) |
| `EVOSERVE_HOSTS` | required by two-host cases | `<primary>,<secondary>`: the primary host has four GPUs and leads cases 2 and 3; the secondary has two and leads case 5. Peers reach a host at the address its name resolves to |
| `EVOSERVE_PEER` | the other host of `EVOSERVE_HOSTS` | The follower of a two-host deployment (`scripts/serve-two-host.sh`) |
| `EVOSERVE_MEASURE_LOCK` | required by measurement launchers | The host's measurement lock: the one file every benchmark launcher of the host and `evoserve-eval run` lock (`scripts/measure_lock.sh`) |
| `EVOSERVE_GPU_LOCKS` | required by the fault experiment's remote points | The directory of the hosts' GPU locks, `<host>-<gpu>.lock` |
| `EVOSERVE_COST_HOST` | required by `cost/run.sh` | The host the serving-cost comparison runs on |
| `EVOSERVE_FFMPEG_LIB` | `$EVOSERVE_CASES_WORK/ffmpeg-lib` | FFmpeg's shared libraries for video deployments |
| `EVOSERVE_MOONCAKE_MASTER` | `mooncake_master` on `PATH` (`docs/mooncake.md`) | The Mooncake master of case 5 |
| `EVOSERVE_MOONCAKE_MASTER_ADDR` | the primary host's address, port 50281 | The Mooncake master `host:port` the case 5 packages name |
| `HF_HUB_CACHE` | Hugging Face's own | The Hub cache pinned checkpoints are read from |

The baseline servers (`scripts/vllm-serve.sh`, `scripts/sglang-serve.sh`) take their pinned installations from `$EVOSERVE_CASES_WORK/envs/` and their per-host caches from `scripts/baseline.sh`; a case that pins other installations names its own environment file through `EVOSERVE_CASES_ENV` (`cost/env.sh`, `memory-shifting/env.sh`).

## Generated files

Generators write packages and profiles from the configuration, so tracked outputs name no host path:

- `composition/profiles.toml`, `faults/profiles.toml` and `updates/profiles.toml` reference the variables their `run_point.sh` sets (`${COMPOSITION_WORK}`, `${FAULTS_PROMPTS}`, `${UPDATES_WORK}`, …), which `evoserve-eval` expands and `run` refuses unset. Regenerate them with `python3 <case>/profiles.py` (`composition/profiles.py --capacity <requests per second>`).
- `shape/packages/` name their hosts and host-local state by placeholders that `python3 shape/packages.py` replaces in the export of the tree under test; `shape/profiles.toml` references `${EVOSERVE_TREE}` and `${EVOSERVE_ARTIFACTS_DIR}`. Regenerate it with `python3 shape/profiles.py <tree>`.
- The packages of `iteration/`, `layers/`, `bespoke/` and `memory/` are written by their `packages.py` inside the export (`scripts/tree.sh`).
- The generators of `iteration/`, `layers/` and `bespoke/` are at revision 1 of their protocols (`$EVOSERVE_ARTIFACTS_DIR/cases/<case>/protocol.md`, Revision 1): they write the packages for the tree's current package layout, with each change and wrong-change variant the same edit as before; their packages state `revision 1` in their header and their runs go to `<case>/revision-1/runs/` (`scripts/queue.sh`), apart from earlier evidence.
