import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse
from urllib.request import url2pathname

import mlflow
import pytest
import torch
from mlflow import MlflowClient

from mlops_my.bundle import resolve_model_path
from mlops_my.config import TrainConfig
from mlops_my.export import export_model
from mlops_my.model import load_checkpoint, save_checkpoint
from mlops_my.publication import main, model_requirements, publish_training
from mlops_my.tracking import ranked_runs
from mlops_my.train import train_model
from mlops_my.train_autolog import run_autolog
from mlops_my.utils import file_hash, read_json


@pytest.mark.integration
def test_cached_training_republished_to_new_backend_without_training(
    prepared: Path, tracking: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = tracking / "training"
    local = train_model(TrainConfig(epochs=1), prepared, training, track=False)
    before = file_hash(training / "model.pt")
    assert local["run_id"] is None
    first = publish_training(training, prepared, "recovery")
    assert not first["reused"]
    assert publish_training(training, prepared, "recovery")["reused"]
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///" + (tracking / "second.db").as_posix())
    with patch("mlops_my.trainer.Trainer.fit", side_effect=AssertionError("Unexpected retraining")):
        restored = publish_training(training, prepared, "recovery")
        repeated = publish_training(training, prepared, "recovery")
    assert restored["run_id"] != first["run_id"]
    assert repeated["run_id"] == restored["run_id"] and repeated["reused"]
    assert restored["training_id"] == local["training_id"]
    assert before == file_hash(training / "model.pt")
    client = MlflowClient()
    record = client.get_experiment_by_name("recovery")
    assert record is not None
    assert len(client.search_runs([record.experiment_id])) == 1
    artifact = mlflow.artifacts.download_artifacts(
        run_id=restored["run_id"], artifact_path="model.pt", dst_path=str(tracking / "download")
    )
    _, metadata = load_checkpoint(Path(artifact))
    assert metadata["run_id"] == restored["run_id"]


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["manual", "lightning"])
def test_saved_model_loads_without_source_checkout(
    prepared: Path, tracking: Path, kind: str
) -> None:
    config = TrainConfig(epochs=1, hidden_size=8)
    if kind == "manual":
        result = train_model(config, prepared, tracking / "training", experiment="portable")
    else:
        result = run_autolog(config, prepared, tracking / "training")
    artifact = Path(mlflow.artifacts.download_artifacts(artifact_uri=result["model_uri"]))
    requirements = (artifact / "requirements.txt").read_text()
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in requirements
    if kind == "lightning":
        assert "pytorch-lightning==" in requirements
    project = Path(__file__).resolve().parents[1]
    code = """
import importlib.util, json, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() not in {root,root/'src'}]
assert importlib.util.find_spec('mlops_my') is None
import mlflow.pytorch
import torch
model = mlflow.pytorch.load_model(sys.argv[2])
with torch.no_grad():
    result = model(torch.ones(1,8))
assert tuple(result.shape) == (1,2)
print('PORTABLE_MODEL_OK')
"""
    loaded = subprocess.run(
        [sys.executable, "-c", code, str(project), str(artifact)],
        cwd=tracking,
        env=os.environ | {"MLFLOW_DISABLE_AGENT_HINT": "1"},
        text=True,
        capture_output=True,
        check=True,
    )
    assert "PORTABLE_MODEL_OK" in loaded.stdout


@pytest.mark.unit
def test_runtime_dependencies_are_explicit() -> None:
    manual = model_requirements()
    lightning = model_requirements(lightning=True)
    assert any("sys_platform != 'darwin'" in item and "+cpu" in item for item in manual)
    assert any(item.startswith("cloudpickle==") for item in manual)
    for package in ("pytorch-lightning", "scikit-learn", "pyyaml"):
        assert any(item.startswith(package + "==") for item in lightning)


@pytest.mark.integration
def test_cli_publishes_cache_to_independent_serving_directory(
    prepared: Path, tracking: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = tracking / "training"
    train_model(TrainConfig(epochs=1), prepared, training, track=False)
    cached = tracking / "cached-export"
    export_model(training / "model.pt", prepared, cached)
    params = tracking / "params.yaml"
    params.write_text("{}")
    serving = tracking / "serving"
    receipt = tracking / "receipt.json"
    arguments = [
        "publication",
        "--training-dir",
        str(training),
        "--prepared",
        str(prepared),
        "--params",
        str(params),
        "--export-dir",
        str(cached),
        "--serve-dir",
        str(serving),
        "--output",
        str(receipt),
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    main()
    first = json.loads(receipt.read_text())
    main()
    second = json.loads(receipt.read_text())
    assert first["run_id"] == second["run_id"] and second["reused"]
    model = resolve_model_path(serving)
    before = file_hash(model)
    shutil.rmtree(cached)  # DVC может очищать только каталог сборки.
    assert file_hash(resolve_model_path(serving)) == before


@pytest.mark.integration
@pytest.mark.parametrize(
    "damage",
    [
        "model_corrupt",
        "model_missing",
        "checkpoint_corrupt",
        "checkpoint_missing",
        "checkpoint_changed",
        "checkpoint_metadata",
    ],
)
def test_damaged_publication_is_rebuilt_without_training(
    prepared: Path, tracking: Path, damage: str
) -> None:
    training = tracking / "training"
    train_model(TrainConfig(epochs=1, hidden_size=8), prepared, training, track=False)
    checkpoint_hash = file_hash(training / "model.pt")
    first = publish_training(training, prepared, "damaged")
    if damage.startswith("model_"):
        artifact = Path(mlflow.artifacts.download_artifacts(artifact_uri=first["model_uri"]))
        target = next((artifact / "data").glob("model.*"))
    else:
        # download_artifacts(run_id=...) возвращает копию. Повреждаем сам backend.
        uri = MlflowClient().get_run(first["run_id"]).info.artifact_uri
        assert isinstance(uri, str)
        assert urlparse(uri).scheme == "file"
        target = Path(url2pathname(urlparse(uri).path)) / "model.pt"
    if damage.endswith("missing"):
        target.unlink()
    elif damage in ("checkpoint_changed", "checkpoint_metadata"):
        predictor, metadata = load_checkpoint(target)
        if damage == "checkpoint_changed":
            with torch.no_grad():
                next(predictor.parameters()).add_(1)
        else:
            metadata = metadata | {"training_id": "unrelated-training"}
        save_checkpoint(target, predictor, metadata)
    else:
        target.write_bytes(b"corrupted artifact")
    with patch("mlops_my.trainer.Trainer.fit", side_effect=AssertionError("Unexpected retraining")):
        repaired = publish_training(training, prepared, "damaged")
        repeated = publish_training(training, prepared, "damaged")
    assert not repaired["reused"] and repaired["run_id"] != first["run_id"]
    assert repeated["reused"] and repeated["run_id"] == repaired["run_id"]
    assert file_hash(training / "model.pt") == checkpoint_hash
    assert MlflowClient().get_run(first["run_id"]).data.tags["publication_valid"] == "false"
    metadata = read_json(prepared / "metadata.json")
    runs = ranked_runs(
        "damaged", metadata["dataset_sha256"], metadata["split_sha256"], metadata["prepared_sha256"]
    )
    assert [run.info.run_id for run in runs] == [repaired["run_id"]]
