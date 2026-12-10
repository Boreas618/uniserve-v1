"""The released checkpoints and adapters the end-to-end cases serve.

Every asset is a Hugging Face repository at a pinned commit, and a folder of
it where the repository holds several (``docs/configuration.md``: a model is
``<owner>/<name>[@<revision>][/<folder>]``). A case names the asset by its
entry in :data:`CHECKPOINTS`, and the server it starts resolves it into the
standard Hugging Face cache as every deployment does; a test that reads one
of the asset's files itself fetches it through ``huggingface_hub`` into the
same cache. A host without network access populates the cache beforehand
and sets the standard ``HF_HUB_OFFLINE``; a mirror is named by the standard
``HF_ENDPOINT``, and a private repository's token by ``HF_TOKEN``.

An asset that no repository publishes yet has no repository in its entry.
An input set of that kind may be provisioned into a local directory, which
the environment variable its entry names states; a case that needs it reads
its files there, fails when one is missing, and is skipped with the entry's
reason when the variable is unset.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import huggingface_hub
import pytest


@dataclasses.dataclass(frozen=True)
class Checkpoint:
    """A released checkpoint, adapter or input set: its repository, the
    commit it is pinned at, the folder of the repository that holds it, and
    the repository's kind (``model`` or ``dataset``, as the Hugging Face Hub
    names them).

    ``repository`` is ``None`` for an asset no repository publishes, and
    ``unpublished`` then states what the asset is and why it has no entry;
    ``directory`` names the environment variable that states the local
    directory such an asset is provisioned into, if it may be.
    """  # noqa: D205

    repository: str | None
    revision: str = ""
    folder: str = ""
    kind: str = "model"
    unpublished: str = ""
    directory: str = ""

    @property
    def model(self) -> str:
        """The asset as a package's ``model`` and ``lora`` name it.

        Skips the calling case when no repository publishes the asset.
        """
        if self.repository is None:
            pytest.skip(self.unpublished)
        model = f"{self.repository}@{self.revision}"
        return f"{model}/{self.folder}" if self.folder else model

    def file(self, name: str) -> Path:
        """The asset's file `name`, fetched into the Hugging Face cache, or
        read from the directory it is provisioned into.

        Fails the calling case when the provisioned directory lacks the file,
        and skips it when no repository publishes the asset and no directory
        is stated for it.
        """  # noqa: D205
        if self.repository is None:
            local = os.environ.get(self.directory) if self.directory else None
            if not local:
                pytest.skip(self.unpublished)
            path = Path(local) / name
            if not path.is_file():
                pytest.fail(f"{self.directory}={local} holds no {name}")
            return path
        return Path(
            huggingface_hub.hf_hub_download(
                self.repository,
                name,
                subfolder=self.folder or None,
                revision=self.revision,
                repo_type=self.kind,
            )
        )


#: Every asset an end-to-end case serves, by the name the cases use.
CHECKPOINTS: dict[str, Checkpoint] = {
    # Qwen3-MoE in BF16, the text cases' model.
    "qwen3": Checkpoint(
        "Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
    ),
    # Qwen3.6-35B-A3B in BF16, a checkpoint of the Qwen3.5-MoE family
    # (`Qwen3_5MoeForConditionalGeneration`), which the processing program
    # case serves after an epoch change brings its request side.
    "qwen3.6": Checkpoint(
        "Qwen/Qwen3.6-35B-A3B", "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
    ),
    # Qwen3-32B in BF16, a dense Qwen3 (`Qwen3ForCausalLM`), which the model
    # package cases serve natively and as a package.
    "qwen3-dense": Checkpoint(
        "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"
    ),
    # Qwen3.8 Flash Next with its routed experts in NVFP4
    # (`Qwen4ExpForConditionalGeneration`), the n-gram family's chat case.
    "qwen3.8-flash-next-nvfp4": Checkpoint(
        "RadixArk/Qwen3.8-Flash-Next-NVFP4",
        "7b719225242aacd3dbd3f9407468c2ee9a9d2594",
    ),
    # The same model's files with other weight values, which a weight
    # update moves a deployment to: Qwen3-30B-A3B after GRPO reinforcement
    # learning, whose configuration, generation configuration and tokenizer
    # are the base release's byte for byte and whose weights alone differ.
    "qwen3-other-weights": Checkpoint(
        "HansBug/Qwen3-30B-A3B-OpenClaw-RL-iter335",
        "ad15b6954da1778cdf9ba5d041aea9ac0587f5b5",
    ),
    # FastH3, the distilled MiniMax-H3 the video cases serve.
    "fasth3": Checkpoint(
        "FastVideo/FastVideo-FastH3-8-Step-V2",
        "3da2ddfe1954d9cda4c05b643dc0f26007a655c5",
    ),
    # The MiniMax-H3 diffusers root.
    "minimax-h3": Checkpoint(
        "MiniMaxAI/MiniMax-H3", "42ed227ee7df40d41602854ae760620d6eb651fe"
    ),
    # A FastH3 OmniRef export, which reads the parts it omits from the
    # MiniMax-H3 revision it pins.
    "fasth3-omniref": Checkpoint(
        "FastVideo/FastVideo-FastH3-Omni-8-Step-V1",
        "88d512c5e7cc38dda499fbb65688ce58611f9c80",
    ),
    # A FastH3 Preview v1 adapter, and the distilled student whose inference
    # contract it is trained for: the adapter release ships the weights
    # alone (:func:`adapter_directory`).
    "fasth3-adapter": Checkpoint(
        "FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA",
        "bcf40ca6f457ed66f8badf13514943e390205fca",
        folder="vsa-datafree",
    ),
    "fasth3-adapter-student": Checkpoint(
        "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree",
        "5ea076f35b84da4c3c82217112fa733d8eea2ae1",
    ),
    # The reference media of the MiniMax-H3 referenced workloads
    # (`tests/python/e2e/data/minimax_h3`).
    "minimax-h3-inputs": Checkpoint(
        None,
        kind="dataset",
        directory="MINIMAX_H3_INPUTS",
        unpublished="the MiniMax-H3 protocol's reference media are "
        "published under no dataset repository: provision them locally and "
        "name the directory in MINIMAX_H3_INPUTS",
    ),
}

#: The file a video family reads an adapter's weights from
#: (``lora``, ``docs/configuration.md``).
ADAPTER_WEIGHTS = "adapter_model.safetensors"

#: JSON schedule keys required by MiniMax-H3's ``StudentContract``
#: (``packages/models/minimax-h3/src/config.rs``: ``dmd_denoising_steps`` or
#: ``pdd_step_indices``). Generic scheduler/model configs lack both.
_STUDENT_CONTRACT_KEYS = frozenset({"dmd_denoising_steps", "pdd_step_indices"})


def _student_contract_files(student: Checkpoint) -> list[Path]:
    """Top-level student inference contract JSON files published by `student`,
    resolved from the Hugging Face cache (honouring ``HF_HUB_OFFLINE``) or its
    local directory environment variable when unpublished.
    """  # noqa: D205
    folder = student.folder.strip("/")
    if student.repository is None:
        local = os.environ.get(student.directory) if student.directory else None
        if not local:
            pytest.skip(student.unpublished)
        root = Path(local) / folder if folder else Path(local)
        origin = f"{student.directory}={local}"
    else:
        pattern = f"{folder}/*.json" if folder else "*.json"
        snapshot = Path(
            huggingface_hub.snapshot_download(
                student.repository,
                revision=student.revision,
                repo_type=student.kind,
                allow_patterns=[pattern],
            )
        )
        root = snapshot / folder if folder else snapshot
        origin = f"{student.repository}@{student.revision}"
    contracts: list[Path] = []
    for candidate in sorted(root.glob("*.json")):
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and (
            _STUDENT_CONTRACT_KEYS & payload.keys()
        ):
            contracts.append(candidate)
    if not contracts:
        raise FileNotFoundError(
            f"{origin} contains no student inference contract JSON under {root}"
        )
    return contracts


def adapter_directory(directory: Path) -> Path:
    """A directory holding the FastH3 adapter's weights beside its
    student's inference contract, which a package's ``lora_dir`` serves.

    The adapter release ships its weights alone, and the family reads the
    contract of the student the adapter is trained for beside them, so the
    directory links the weights and discovered student contract JSON file(s)
    from the Hugging Face cache, each fetched at its pinned revision.
    """  # noqa: D205
    directory.mkdir(parents=True, exist_ok=True)
    weights = CHECKPOINTS["fasth3-adapter"].file(ADAPTER_WEIGHTS)
    (directory / ADAPTER_WEIGHTS).symlink_to(weights)
    for contract in _student_contract_files(
        CHECKPOINTS["fasth3-adapter-student"]
    ):
        (directory / contract.name).symlink_to(contract)
    return directory
