# Case Study Scripts & Generators (`tools/cases`)

Automation, package generators, profile generators, and launchers for the five EvoServe case studies (`iteration`, `shape`, `layers`, `bespoke`, `memory`).

## Configuration Environment Variables

All shell and Python scripts under `tools/cases/` resolve paths and cluster hosts from environment variables with backward-compatible defaults:

| Variable | Default | Purpose |
| --- | --- | --- |
| `EVOSERVE_ROOT` | Auto-detected repo root from script path | Repository root directory |
| `EVOSERVE_MODELS_DIR` | `/workspace/models` | Directory containing local model checkpoints (`Qwen3.6-35B-A3B`, `MiniMax-H3`, `FastVideo-FastH3-8-Step-V2`, etc.) |
| `EVOSERVE_ARTIFACTS_DIR` | `$EVOSERVE_ROOT/artifacts` | Artifacts root (`cases/`, `hosts/`, `buffer-pool/`) |
| `EVOSERVE_CASES_WORK` | `$EVOSERVE_ROOT/target/agents/cases` | Scratch/work root for exported trees, envs, caches, state, logs, and traces |
| `EVOSERVE_TOOLS_BIN` | `/root/.cargo/bin:/workspace/tools/uv` | Extra `PATH` prefix for Cargo/uv toolchains |
| `EVOSERVE_FFMPEG_LIB` | `$EVOSERVE_CASES_WORK/ffmpeg-lib` (or `/workspace/tools/ffmpeg-8.1.2/shared-lib` in `bespoke/serve.sh`) | Optional FFmpeg shared-library path |
| `EVOSERVE_MOONCAKE_MASTER` | `mooncake_master` on `PATH` (installed in `/usr/local/bin` with the Mooncake libraries, `docs/mooncake.md`) | Path to the `mooncake_master` executable for case 5 (`memory`) |
| `EVOSERVE_HOSTS` | *(unset; falls back to `RANK4,RANK0`)* | Comma-separated `"<primary>,<secondary>"` host pair overriding `RANK4` and `RANK0` |
| `RANK4` | `rank-4` | Primary 4-GPU cluster node hostname (leader for `shape`/`layers`/`bespoke`, peer for `memory`) |
| `RANK0` | `rank-0` | Secondary 2-GPU cluster node hostname (leader for `iteration`/`memory`, peer for `shape`/`layers`) |
| `RANK4_ADDR` | `10.244.19.78` | Routable IP address of `RANK4` (used by `pd.py` and `memory/packages.py` Mooncake master) |
| `RANK0_ADDR` | `10.244.15.213` | Routable IP address of `RANK0` (used by `pd.py` and `rolling.py`) |
| `EVOSERVE_MOONCAKE_MASTER_ADDR` | `$RANK4_ADDR:50281` | Mooncake master `host:port` written by `memory/packages.py` |
| `EVOSERVE_MEASURE_LOCK` | *(required)* | The host's measurement lock: the one file every benchmark launcher of the host and `evoserve-eval run` lock, so no two servers or harnesses measure on the host at once (`scripts/measure_lock.sh`). A launcher run under `flock -x LOCK` takes it through its caller's descriptor |
| `HF_HUB_CACHE` | `$EVOSERVE_ROOT/target/agents/u8/hf-cache-ac981e` (in `bespoke/serve.sh`) | Hugging Face Hub cache directory |

### Regenerating `shape/profiles.toml`

`tools/cases/shape/profiles.toml` names no host path: its server commands, change packages and prompts are `${EVOSERVE_TREE}` (the export of the tree under test) and `${EVOSERVE_ARTIFACTS_DIR}` references, which `evoserve-eval` expands when it runs, so set both before `plan` or `run`. Regenerate it with:

```bash
python3 tools/cases/shape/profiles.py <tree>
```
