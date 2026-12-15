from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from mlops_my.api import app
from mlops_my.config import DatasetConfig, TrainConfig
from mlops_my.data import generate, prepare
from mlops_my.evaluate import evaluate_model
from mlops_my.export import export_model
from mlops_my.model import Predictor, SimpleClassifier, save_checkpoint
from mlops_my.runtime import create_session, load_metadata, predict_logits
from mlops_my.train import train_model
from mlops_my.utils import read_json, write_json


@pytest.fixture
def exported(prepared: Path) -> Path:
    torch.manual_seed(42)
    with np.load(prepared / "splits.npz") as data:
        predictor = Predictor(
            SimpleClassifier(8, 8, dropout=0),
            torch.from_numpy(data["mean"]),
            torch.from_numpy(data["scale"]),
        ).eval()
    metadata = read_json(prepared / "metadata.json")
    metadata.update({"train_config": {"hidden_size": 8, "dropout": 0.0}, "run_id": "test-run"})
    checkpoint = prepared.parent / "model.pt"
    save_checkpoint(checkpoint, predictor, metadata)
    target = prepared.parent / "export"
    result = export_model(checkpoint, prepared, target, version="test-v1")
    assert set(result["parity_max_abs_error"]) == {"1", "4", "40"}
    assert max(result["parity_max_abs_error"].values()) < 1e-5
    return Path(result["model_path"])


@pytest.mark.integration
def test_api_health_predictions_key_and_validation(
    exported: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_PATH", str(exported))
    monkeypatch.setenv("MODEL_METADATA_PATH", str(exported.with_suffix(".json")))
    monkeypatch.setenv("MODEL_API_KEY", "secret")
    with TestClient(app) as client:
        assert client.get("/health").json()["model_version"] == "test-v1"
        assert client.post("/predict", json={"features": [1.0] * 8}).status_code == 401
        headers = {"X-API-Key": "secret"}
        response = client.post("/predict", json={"features": [1.0] * 8}, headers=headers)
        logits = predict_logits(create_session(exported), np.ones((1, 8), dtype=np.float32))
        assert response.status_code == 200
        assert response.json()["class_id"] == int(logits.argmax(1)[0])
        assert sum(response.json()["probabilities"]) == pytest.approx(1.0)
        assert response.headers["X-Model-Version"] == "test-v1"
        for invalid in ([1.0] * 7, [1.0] * 9, ["NaN"] * 8, [1e100] * 8, []):
            assert (
                client.post("/predict", json={"features": invalid}, headers=headers).status_code
                == 422
            )


@pytest.mark.integration
def test_evaluate_checks_lineage_and_artifact_pair(exported: Path, prepared: Path) -> None:
    result = evaluate_model(exported, prepared, prepared.parent / "evaluation.json")
    assert result["test_samples"] == 40
    assert 0 <= result["test_accuracy"] <= 1
    metadata = read_json(exported.with_suffix(".json"))
    write_json(exported.with_suffix(".json"), metadata | {"dataset_sha256": "mismatched"})
    with pytest.raises(ValueError, match="разным"):
        evaluate_model(exported, prepared, prepared.parent / "evaluation.json")
    write_json(exported.with_suffix(".json"), metadata | {"onnx_sha256": "wrong"})
    with pytest.raises(ValueError, match="разным"):
        load_metadata(exported, exported.with_suffix(".json"))


@pytest.mark.unit
def test_runtime_rejects_invalid_features(exported: Path) -> None:
    session = create_session(exported)
    for features in (np.ones((1, 7)), np.ones(8), np.empty((0, 8)), np.full((1, 8), np.nan)):
        with pytest.raises(ValueError):
            predict_logits(session, features)


@pytest.mark.integration
def test_evaluation_rejects_modified_test_labels(exported: Path, prepared: Path) -> None:
    with np.load(prepared / "splits.npz") as data:
        arrays = {name: data[name].copy() for name in data.files}
    arrays["test_y"] = 1 - arrays["test_y"]
    np.savez_compressed(prepared / "splits.npz", **arrays)
    with pytest.raises(ValueError, match="целостность splits"):
        evaluate_model(exported, prepared, prepared.parent / "invalid-evaluation.json")


@pytest.mark.integration
@pytest.mark.parametrize("n_features", [1024, 1025])
def test_wide_model_trains_exports_and_accepts_matching_http_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_features: int
) -> None:
    config = DatasetConfig(n_samples=200, n_features=n_features)
    generate(config, tmp_path / "raw.csv")
    prepared = tmp_path / "prepared"
    prepare(config, tmp_path / "raw.csv", prepared)
    training = tmp_path / "training"
    train_model(TrainConfig(epochs=1, hidden_size=8), prepared, training, track=False)
    exported = export_model(training / "model.pt", prepared, tmp_path / "export")
    monkeypatch.setenv("MODEL_PATH", exported["model_path"])
    monkeypatch.delenv("MODEL_METADATA_PATH", raising=False)
    monkeypatch.setenv("MODEL_API_KEY", "")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        valid = client.post("/predict", json={"features": [0.0] * n_features})
        assert valid.status_code == 200
        assert sum(valid.json()["probabilities"]) == pytest.approx(1)
        assert (
            client.post("/predict", json={"features": [0.0] * (n_features - 1)}).status_code == 422
        )
        assert (
            client.post("/predict", json={"features": [0.0] * (n_features + 1)}).status_code == 422
        )
