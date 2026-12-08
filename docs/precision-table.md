# Precision & Numerical Verification Table

> **Status:** Pre-staged precision summary structure for the converged release commit (`<RELEASE_COMMIT>`). All measured fields are populated exclusively from fresh Wave 3/4 runs on `<RELEASE_COMMIT>`.

- **Release commit:** `<RELEASE_COMMIT>`
- **Comparator rule:** Token-ID comparison (`return_tokens_as_token_ids = true`) with trailing stop tokens stripped on both sides (`neartie.py` / `greedy.py`), evaluated at matching concurrency (`c1` vs `c1`, `c8` vs `c8`).
- **Pre-switch gate:** On-demand `Sanitizer` with pinned Gen 0 `GoldenRef`, `0x7FC0_0000` NaN `PoisonPool`, `D = 4` teacher-forced steps, and matched-sample `B/2 + B/2` self-calibrated `NumericGate` (`sanitizer_config.tolerance = 2.0`, fixed and never relaxed; `eps_min = 1e-4`, catastrophic ceiling `0.25`).

## 1. Model Precision & Cache Representation Matrix

| Model | Published Checkpoint (Read In Place) | Weights Precision | Target KV Precision | Recurrent / Indexer / Draft Precision | Speculative Method (Verified Gate vs Formal Bench) |
| --- | --- | --- | --- | --- | --- |
| `Qwen3.6-35B-A3B` | `/workspace/models/Qwen3.6-35B-A3B` | BF16 | BF16 | GDN state FP32; MTP draft BF16 | 3 MTP drafts: real rejection (`standard`) in gates / `synthetic` `3.25` in formal bench |
| `DeepSeek-V4.1-Flash` | `/workspace/models/DeepSeek-V4.1-Flash-1017` | Published checkpoint quantization | Published checkpoint encoding | MXFP4 indexer keys; GPU Engram table; bundled DSpark drafter | 3 DSpark drafts: real rejection (`standard`) in gates / `synthetic` `3.25` in formal bench |
| `Qwen3.8-Flash-Next` | `/workspace/models/Qwen3.8-Flash-Next-NVFP4-RadixArk` | NVFP4 (ModelOpt) | FP8 E4M3 (`float8_e4m3fn`) | BF16 indexer keys; GDN state FP32; GPU PLE table; MTP drafter | 3 MTP drafts: real rejection (`standard`) in gates / `synthetic` `3.25` in formal bench |
| `Amazon-FMR/Ergo` | `/workspace/models/Ergo` + `/workspace/models/Ergo-dspark` | MXFP4 | FP8 E4M3 (`float8_e4m3fn`) | FP32 LM head; DSpark draft KV BF16 (`dtypes.draft = "bfloat16"`) | 7 DSpark drafts (`draft_sample_method = "probabilistic"`): `synthetic` `3.0` matching `SGLANG_SIMULATE_ACC_LEN=3` (3 tokens/step) |
| `MiniMax-H3` (`FastH3`) | `FastVideo/FastVideo-FastH3-8-Step-V2` | BF16 | Video/audio latents | Byte-exact native media workspace parity | Video/audio diffusion (no token drafter) |

## 2. Correctness Gate Results (`<RELEASE_COMMIT>`)

### 2.1 Fresh Baseline Greedy Near-Tie Parity (Token-ID Comparator, 64 Prompts)

| Model & Layout | Reference Baseline & Path | Concurrency | Exact Match | Near-Tie Pass | FAIL Rows | Evidence Path |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| Qwen3.6-35B-A3B TP4 (`rank-0`) | vLLM 0.34.0 (`kv-migration/live-r3/vllm-reference.json`) | c1 / c8 | `<PENDING>` | `<PENDING 64/64>` | `<PENDING 0>` | `<PENDING>` |
| Qwen3.6-35B-A3B TP4 (`fastvideo-dev-r2`) | vLLM 0.34.0 (`kv-migration/live-r3/vllm-reference.json`) | c1 / c8 | `<PENDING>` | `<PENDING 64/64>` | `<PENDING 0>` | `<PENDING>` |
| Qwen3.6-35B-A3B TP8 (`fastvideo-rsi`) | vLLM 0.34.0 (`gates/vllm-reference/qwen36-tp8/reference.json`) | c1 / c8 | `<PENDING>` | `<PENDING 64/64>` | `<PENDING 0>` | `<PENDING>` |
| DeepSeek V4.1 Flash TP4 / TP8 | vLLM 0.34.0 (`dsv41-tp4-release/vllm/reference-64.jsonl` / TP8) | c1 / c8 | `<PENDING>` | `<PENDING 64/64>` | `<PENDING 0>` | `<PENDING>` |
| Qwen3.8 Flash-Next NVFP4 TP4 / TP8 | vLLM 0.34.0 (`fn-ref-3aa3303a28/reference.json` / TP8) | c1 / c8 | `<PENDING>` | `<PENDING 64/64>` | `<PENDING 0>` | `<PENDING>` |
| Amazon-FMR/Ergo TEP8 | SGLang (`sglang:ergo`) | c1 | `<PENDING>` | `<PENDING>` | `<PENDING 0>` | `<PENDING>` |

### 2.2 Pre-Switch `Sanitizer` `B/2` Self-Calibrated `NumericGate` Records

| Gate / Transition | Host(s) | Verdict | `d_max` / `max_bound` (nats) | `eps_nat_max` (nats) | `d_mean` / `mean_bound` (nats) | `eps_nat_mean` (nats) | `poison_tampered_bytes` | `non_finite_rows` | Residual Workers | Evidence Path |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| Same-layout TP4 epoch (`verified ↔ q5`) | `rank-0` | `<PENDING Admitted>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING>` |
| Same-layout TP4 generation (`verified ↔ gen`) | `rank-0` | `<PENDING Admitted>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING>` |
| Cross-host `TP4 → TP8` | `fastvideo-rsi` | `<PENDING Admitted>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING>` |
| Cross-host `TP8 → TP4` | `fastvideo-rsi` | `<PENDING Admitted>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING>` |
| Post-switchover generation + epoch (`dev-r2`) | `fastvideo-dev-r2` | `<PENDING Admitted>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING 0>` | `<PENDING>` |

## 3. Disclosed Order-Only Numerics Landings

Every change landed via the order-only disclosure path (identical math, precision, and operands; only reduction/tiling summation order changed; validated by both an order-only control and fresh vLLM 0.34.0 greedy near-tie at c1 and c8) is disclosed below:

| Commit | Model / Operator | Mathematical Basis (Summation / Tiling Order Only) | Order-Only Control Evidence | Fresh vLLM Greedy Near-Tie (c1 / c8) |
| --- | --- | --- | --- | --- |
| `<POPULATE_ON_RELEASE_CUT>` | `<e.g. Qwen3.6 fused route_lin / TP reduction order>` | `<PENDING>` | `<PENDING>` | `<PENDING>` |

## 4. Disclosed Stop-Token & Boundary Differences

| Model | Stop Tokens Stripped in Comparator | Observed Difference vs Baseline | Handling & Impact |
| --- | --- | --- | --- |
| `Qwen3.6-35B-A3B` | `<|im_end|>` (`248046`), `<|endoftext|>` (`248044`) | `<PENDING: record any trailing stop-token rendering/omission difference vs vLLM 0.34.0>` | Comparator operates on integer token IDs and strips trailing stop tokens on both sides before near-tie comparison; where one side stops early, the other side's top-5 candidates at the stop position are scored directly. |
| `DeepSeek-V4.1-Flash` | Model `generation_config.json` EOS IDs | `<PENDING>` | Identical token-ID comparison with trailing stop token stripped. |
| `Qwen3.8-Flash-Next` | Model `generation_config.json` EOS IDs | `<PENDING>` | Identical token-ID comparison with trailing stop token stripped. |
| `Amazon-FMR/Ergo` | Model `generation_config.json` EOS IDs | `<PENDING>` | Identical token-ID comparison; synthetic acceptance mapping `3.0` ↔ `SGLANG_SIMULATE_ACC_LEN=3` verified on first slice (`tokens_per_chunk_mean` within 1% of `server_committed_per_step`). |
