"""Writes the tiny Qwen3-MoE fixture (`qwen3_moe`) the engine's tests load.

The fixture is a random checkpoint of transformers' `Qwen3MoeForCausalLM`,
saved with one module per expert as the released Qwen3-30B-A3B stores them:

- `model/`: `config.json` and `model.safetensors` in FP32;
- `bf16/`: the same checkpoint rounded to BF16, which the engine serves;
- `reference.safetensors`: the hidden states and logits transformers computes
  from the FP32 checkpoint on the CPU for two rows of text.

Its widths are the smallest the routed products' layout holds: trtllm-gen's
`BlockMajorK` arrangement of a BF16 expert stack shuffles rows within
128-row epilogue tiles and blocks the contraction by 64 elements, so the
hidden width and twice an expert's width are multiples of 128 and both
contractions multiples of 64 (`hidden_size = 128`,
`moe_intermediate_size = 64`). Every other extent is as small as the
attention kernels take.

Run from the repository root with the repository's interpreter:

    .venv/bin/python tests/crates/testkit/data/qwen3/generate_qwen3_moe.py

The script is deterministic: every weight and input is drawn from a seeded
generator, so a rerun on the same PyTorch build writes the same bytes.
"""

import json
import pathlib
import sys

import torch
from safetensors.torch import save_file
from torch import nn
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

# The fixture's directory: `qwen3_moe` beside this script, or the one given.
DATA = (
    pathlib.Path(sys.argv[1])
    if len(sys.argv) > 1
    else pathlib.Path(__file__).parent / "qwen3_moe"
)

# The tokens of the two text rows of the reference: one that crosses a
# 64-token cache page, and a short one.
ROWS = (70, 7)

CONFIG = {
    "vocab_size": 32,
    "hidden_size": 128,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "hidden_act": "silu",
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "attention_bias": False,
    "tie_word_embeddings": False,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "norm_topk_prob": True,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [],
}


def randomize(model: nn.Module, seed: int) -> None:
    """Draws every parameter of `model` from a generator seeded by `seed`.

    Transformers initializes matrices at a standard deviation of 0.02, under
    which a tiny model's attention is uniform and its router's scores tie. A
    matrix is drawn at `1 / sqrt(fan_in)`, an embedding at one, a gain around
    one and a bias around zero, so every operation of a forward moves its
    input.
    """
    generator = torch.Generator().manual_seed(seed)

    def normal(parameter: torch.Tensor, std: float) -> torch.Tensor:
        return torch.randn(parameter.shape, generator=generator) * std

    with torch.no_grad():
        for module in model.modules():
            kind = type(module).__name__
            for name, parameter in module.named_parameters(recurse=False):
                if kind.endswith("RMSNorm"):
                    centre = 1.0 if name == "weight" else 0.0
                    value = centre + normal(parameter, 0.1)
                elif isinstance(module, nn.Embedding):
                    value = normal(parameter, 1.0)
                elif parameter.ndim == 1:
                    value = normal(parameter, 0.1)
                else:
                    # A stack of experts reduces over the extents after its
                    # experts' and output channels'.
                    stacked = parameter.ndim == 3 and name.endswith("_proj")
                    fan_in = parameter[0, 0] if stacked else parameter[0]
                    value = normal(parameter, fan_in.numel() ** -0.5)
                parameter.copy_(value)


def token_ids(count: int, seed: int) -> torch.Tensor:
    """`count` token ids of the vocabulary, as `[1, count]`."""
    generator = torch.Generator().manual_seed(seed)
    vocabulary = CONFIG["vocab_size"]
    return torch.randint(0, vocabulary, (1, count), generator=generator)


def checkpoint(model: nn.Module) -> dict[str, torch.Tensor]:
    """The model's tensors as the released checkpoints store them.

    The checkpoints store one module per expert, where transformers stacks
    them with each expert's gate rows before its up rows.
    """
    weights = {}
    for name, value in model.state_dict().items():
        if name.endswith("experts.gate_up_proj"):
            gates, ups = value.chunk(2, dim=1)
            for expert, (gate, up) in enumerate(zip(gates, ups, strict=True)):
                prefix = f"{name.removesuffix('gate_up_proj')}{expert}"
                weights[f"{prefix}.gate_proj.weight"] = gate
                weights[f"{prefix}.up_proj.weight"] = up
        elif name.endswith("experts.down_proj"):
            for expert, down in enumerate(value):
                prefix = f"{name.removesuffix('down_proj')}{expert}"
                weights[f"{prefix}.down_proj.weight"] = down
        else:
            weights[name] = value
    return {key: value.contiguous() for key, value in weights.items()}


def main() -> None:
    model = Qwen3MoeForCausalLM(Qwen3MoeConfig(**CONFIG)).eval()
    randomize(model, 1)
    weights = checkpoint(model)

    reference = {}
    with torch.no_grad():
        for row, count in enumerate(ROWS):
            ids = token_ids(count, 10 + row)
            hidden = model.model(input_ids=ids).last_hidden_state[0]
            reference[f"rows.{row}.ids"] = ids[0].to(torch.int32)
            reference[f"rows.{row}.hidden"] = hidden
            reference[f"rows.{row}.logits"] = model.lm_head(hidden)

    config = CONFIG | {"architectures": ["Qwen3MoeForCausalLM"]}
    stored = [("model", torch.float32), ("bf16", torch.bfloat16)]
    for directory, dtype in stored:
        target = DATA / directory
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        save_file(
            {key: value.to(dtype) for key, value in weights.items()},
            target / "model.safetensors",
        )
    save_file(
        {key: value.contiguous() for key, value in reference.items()},
        DATA / "reference.safetensors",
    )


if __name__ == "__main__":
    main()
