# models

The model families the engine executable registers (`models::FAMILIES`). A family is a value of `nn::family::Family`: its request side, which `crates/processing` states, and the model execution loads for it. The crate depends on `nn` and `processing` only and owns no device, stream, buffer, scheduler or request state (`AGENTS.md`, Model Library Boundary).

| Module | Family |
| --- | --- |
| `qwen3` | The registrations of the Qwen text families: `FAMILY` (`Qwen3ForCausalLM`, `Qwen3MoeForCausalLM`), `HYBRID_FAMILY` (`Qwen3_5MoeForConditionalGeneration`) and `QWEN4_EXP_FAMILY` (`Qwen4ExpForConditionalGeneration`), each a request side of `processing::qwen` whose model (`nn::family::Model::Text`) is the model package registered for the architecture (`packages/qwen3`, `packages/qwen36`, `packages/qwen36-mtp`, `packages/qwen4-exp`, built into the base) |

MiniMax-H3 and FastH3 are the package `packages/minimax-h3`: a checkpoint whose pipeline class the deployment's module registers a video model for resolves to the family the engine makes of the module (`crates/engine/src/package/pipeline.rs`).

## Fixtures

The development feature `fixtures` adds `models::fixtures`, the paths of the tiny checkpoints under [`tests/it/qwen3/data`](tests/it/qwen3/data) that the engine's tests load: the Qwen3-MoE and Qwen3.5-MoE checkpoints at their smallest, each a configuration and one FP32 safetensors shard of seeded random weights, and their BF16 roundings. The generator of [`python`](python) writes them beside the outputs transformers computed from them; it is a console program of its own project, whose `reference` group pins the reference implementations by its lock (`python/uv.lock`), and it writes under `--out`, runs on `--device` and draws from `--seed` under `torch.use_deterministic_algorithms(True)`:

```bash
UV_PROJECT_ENVIRONMENT=<directory> uv sync --locked --project crates/models/python --group reference
<directory>/bin/qwen3-fixtures --out crates/models/tests/it/qwen3/data
```
