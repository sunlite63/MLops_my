from pathlib import Path

import pytest

from mlops_my import container_train
from mlops_my.bundle import resolve_model_path
from mlops_my.config import TrainConfig
from mlops_my.demo import run_demo
from mlops_my.runtime import create_session, load_metadata
from mlops_my.train_autolog import run_autolog


@pytest.mark.e2e
def test_complete_demo_with_registry_and_http(tracking: Path) -> None:
    params = tracking / "params.yaml"
    params.write_text(
        "dataset:\n  n_samples: 400\ntrain:\n  epochs: 8\ntracking:\n  experiment: demo-test\n",
        encoding="utf-8",
    )
    report = run_demo(params, tracking / "demo")
    assert len(report["runs"]) == 3
    assert report["api"]["positive"]["class_id"] == 1
    assert report["api"]["negative"]["class_id"] == 0
    assert report["test"]["test_samples"] == 80
    assert report["test"]["run_id"] == report["selection"]["run_id"]


@pytest.mark.integration
def test_container_entrypoint_publishes_matched_pair(
    tracking: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = tracking / "params.yaml"
    params.write_text("dataset:\n  n_samples: 200\ntrain:\n  epochs: 2\n", encoding="utf-8")
    destination = tracking / "published"
    monkeypatch.setenv("PARAMS_PATH", str(params))
    monkeypatch.setenv("MODEL_DIR", str(destination))
    monkeypatch.setenv("MODEL_VERSION", "container-test")
    container_train.main()
    model = resolve_model_path(destination / "current.json")
    metadata = load_metadata(model, model.with_suffix(".json"))
    assert metadata["model_version"] == "container-test"
    assert create_session(destination / "current.json").get_inputs()[0].shape[1] == 8


@pytest.mark.integration
def test_lightning_autolog_produces_validation_metrics(prepared: Path, tracking: Path) -> None:
    result = run_autolog(TrainConfig(epochs=2, hidden_size=8), prepared, tracking / "lightning")
    assert 0 <= result["metrics"]["val_accuracy"] <= 1
    assert result["metrics"]["val_loss"] > 0
    assert not any("test" in key for key in result["metrics"])
