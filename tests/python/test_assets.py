"""Unit tests for test-asset adapter contract discovery."""

from __future__ import annotations

import json
from pathlib import Path

import huggingface_hub
import pytest
from hlse_testing import assets

pytestmark = pytest.mark.unit


def test_adapter_directory_discovers_student_contract_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`adapter_directory` links adapter weights and any student inference
    contract JSON discovered in the student snapshot without hardcoding a
    vendor filename.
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
    contract_file = student_snapshot / "student_schedule.json"
    contract_file.write_text(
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

    out = assets.adapter_directory(tmp_path / "adapter")
    assert (out / assets.ADAPTER_WEIGHTS).resolve() == weights_file
    assert (out / "student_schedule.json").resolve() == contract_file
    assert not (out / "config.json").exists()
    assert not (out / "model_index.json").exists()


def test_adapter_directory_fails_when_student_has_no_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights_file = tmp_path / "cache" / assets.ADAPTER_WEIGHTS
    weights_file.parent.mkdir(parents=True)
    weights_file.write_bytes(b"weights")

    student_snapshot = tmp_path / "empty-student"
    student_snapshot.mkdir()
    (student_snapshot / "config.json").write_text(json.dumps({"model": "base"}))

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
