"""Unit tests for test-asset adapter contract discovery."""

from __future__ import annotations

import json
from pathlib import Path

import huggingface_hub
import pytest
from hlse_testing import assets

pytestmark = pytest.mark.unit


def test_adapter_directory_discovers_dmd_student_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`adapter_directory` links adapter weights and DMD student contracts
    (``dmd_denoising_steps``) while ignoring generic manifests and
    ``scheduler_config.json`` (``num_inference_steps`` / ``flow_shift``).
    """  # noqa: D205
    weights_file = tmp_path / "cache" / assets.ADAPTER_WEIGHTS
    weights_file.parent.mkdir(parents=True)
    weights_file.write_bytes(b"weights")

    student_snapshot = tmp_path / "student"
    student_snapshot.mkdir()
    (student_snapshot / "config.json").write_text(json.dumps({"model": "base"}))
    (student_snapshot / "model_index.json").write_text(
        json.dumps({"_class": "X"})
    )
    (student_snapshot / "scheduler_config.json").write_text(
        json.dumps({"num_inference_steps": 4, "flow_shift": 12.0})
    )
    contract_file = student_snapshot / "student_schedule.json"
    contract_file.write_text(
        json.dumps(
            {"task": "t2av", "dmd_denoising_steps": [1000, 750, 500, 250]}
        )
    )

    seen_patterns: list[list[str]] = []

    def fake_snapshot(*_args: object, **kwargs: object) -> str:
        seen_patterns.append(list(kwargs["allow_patterns"]))  # type: ignore[arg-type]
        return str(student_snapshot)

    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda *_args, **_kwargs: str(weights_file),
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)

    out = assets.adapter_directory(tmp_path / "adapter")
    assert seen_patterns == [["*.json"]]
    assert (out / assets.ADAPTER_WEIGHTS).resolve() == weights_file
    assert (out / "student_schedule.json").resolve() == contract_file
    assert not (out / "config.json").exists()
    assert not (out / "model_index.json").exists()
    assert not (out / "scheduler_config.json").exists()


def test_student_contract_discovery_honors_subfolder_and_pdd_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`folder` restricts both `snapshot_download`'s `allow_patterns` and scan
    root, and PDD student contracts (``pdd_step_indices``) are matched.
    """  # noqa: D205
    snapshot = tmp_path / "pdd-repo"
    sub = snapshot / "vsa-pdd"
    sub.mkdir(parents=True)
    pdd_contract = sub / "pdd_contract.json"
    pdd_contract.write_text(
        json.dumps({"model_type": "ref2va", "pdd_step_indices": [0, 4, 8]})
    )
    (snapshot / "root_contract.json").write_text(
        json.dumps({"dmd_denoising_steps": [1000]})
    )

    seen_patterns: list[list[str]] = []

    def fake_snapshot(*_args: object, **kwargs: object) -> str:
        seen_patterns.append(list(kwargs["allow_patterns"]))  # type: ignore[arg-type]
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    student = assets.Checkpoint("Org/PddStudent", "deadbeef", folder="vsa-pdd/")
    assert assets._student_contract_files(student) == [pdd_contract]
    assert seen_patterns == [["vsa-pdd/*.json"]]


def test_student_contract_discovery_uses_local_directory_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpublished students (`repository=None`) resolve from `directory` env
    var when set and skip when unset.
    """  # noqa: D205
    local_dir = tmp_path / "local-student"
    local_dir.mkdir()
    contract = local_dir / "contract.json"
    contract.write_text(json.dumps({"dmd_denoising_steps": [1000, 500]}))

    student = assets.Checkpoint(
        None, directory="TEST_STUDENT_DIR", unpublished="no repo published"
    )
    monkeypatch.setenv("TEST_STUDENT_DIR", str(local_dir))
    assert assets._student_contract_files(student) == [contract]

    monkeypatch.delenv("TEST_STUDENT_DIR", raising=False)
    with pytest.raises(pytest.skip.Exception, match="no repo published"):
        assets._student_contract_files(student)


def test_adapter_directory_fails_when_student_has_no_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights_file = tmp_path / "cache" / assets.ADAPTER_WEIGHTS
    weights_file.parent.mkdir(parents=True)
    weights_file.write_bytes(b"weights")

    student_snapshot = tmp_path / "empty-student"
    student_snapshot.mkdir()
    (student_snapshot / "config.json").write_text(json.dumps({"model": "base"}))
    (student_snapshot / "scheduler_config.json").write_text(
        json.dumps({"num_inference_steps": 4, "flow_shift": 12.0})
    )

    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda *_args, **_kwargs: str(weights_file),
    )
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda *_args, **_kwargs: str(student_snapshot),
    )

    with pytest.raises(
        FileNotFoundError, match="no student inference contract"
    ):
        assets.adapter_directory(tmp_path / "adapter")
