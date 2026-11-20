# Case Study Scripts & Generators (`tools/cases`)

Automation, package generators, profile generators, and launchers for the five UniServe case studies (`iteration`, `shape`, `layers`, `bespoke`, `memory`).

## Configuration Environment Variables

All shell and Python scripts under `tools/cases/` resolve paths and cluster hosts from environment variables with backward-compatible defaults:

| Variable | Default | Purpose |
| --- | --- | --- |
| `UNISERVE_ROOT` | Auto-detected repo root from script path | Repository root directory |
| `UNISERVE_MODELS_DIR` | `/workspace/models` | Directory containing local model checkpoints (`Qwen3.6-35B-A3B`, `MiniMax-H3`, `FastVideo-FastH3-8-Step-V2`, etc.) |
| `UNISERVE_ARTIFACTS_DIR` | `$UNISERVE_ROOT/artifacts` | Artifacts root (`cases/`, `hosts/`, `buffer-pool/`) |
| `UNISERVE_CASES_WORK` | `$UNISERVE_ROOT/target/agents/cases` | Scratch/work root for exported trees, envs, caches, state, logs, and traces |
| `UNISERVE_TOOLS_BIN` | `/root/.cargo/bin:/workspace/tools/uv` | Extra `PATH` prefix for Cargo/uv toolchains |
| `UNISERVE_FFMPEG_LIB` | `$UNISERVE_CASES_WORK/ffmpeg-lib` (or `/workspace/tools/ffmpeg-8.1.2/shared-lib` in `bespoke/serve.sh`) | Optional FFmpeg shared-library path |
| `UNISERVE_MOONCAKE_MASTER` | `/workspace/uniserve-v1/artifacts/native/mooncake-0.3.13.post1/bin/mooncake_master` | Path to the `mooncake_master` executable for case 5 (`memory`) |
| `UNISERVE_HOSTS` | *(unset; falls back to `RANK4,RANK0`)* | Comma-separated `"<primary>,<secondary>"` host pair overriding `RANK4` and `RANK0` |
| `RANK4` | `rank-4` | Primary 4-GPU cluster node hostname (leader for `shape`/`layers`/`bespoke`, peer for `memory`) |
| `RANK0` | `rank-0` | Secondary 2-GPU cluster node hostname (leader for `iteration`/`memory`, peer for `shape`/`layers`) |
| `RANK4_ADDR` | `10.244.19.78` | Routable IP address of `RANK4` (used by `pd.py` and `memory/packages.py` Mooncake master) |
| `RANK0_ADDR` | `10.244.15.213` | Routable IP address of `RANK0` (used by `pd.py` and `rolling.py`) |
| `UNISERVE_MOONCAKE_MASTER_ADDR` | `$RANK4_ADDR:50281` | Mooncake master `host:port` written by `memory/packages.py` |
| `HF_HUB_CACHE` | `$UNISERVE_ROOT/target/agents/u8/hf-cache-ac981e` (in `bespoke/serve.sh`) | Hugging Face Hub cache directory |

### Regenerating `shape/profiles.toml`

`tools/cases/shape/profiles.toml` is a checked-in snapshot; regenerate it for a specific tree export and environment with:

```bash
python3 tools/cases/shape/profiles.py <tree>
```
