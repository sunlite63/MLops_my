import os
import subprocess
import sys
from pathlib import Path

import mlflow.pytorch
import numpy as np
import pytest
import torch

from mlops_my.config import TrainConfig
from mlops_my.export import export_model
from mlops_my.model import load_checkpoint
from mlops_my.profile import profile_model
from mlops_my.registry import promote
from mlops_my.tracking import ranked_runs
from mlops_my.train import train_model
from mlops_my.utils import read_json


@pytest.mark.e2e
def test_training_registry_export_and_profile(prepared: Path, tracking: Path) -> None:
    config = TrainConfig(epochs=3, hidden_size=8, dropout=0.0)
    first = train_model(config, prepared, tracking / "first", experiment="e2e", name="first")
    second = train_model(config, prepared, tracking / "second", experiment="e2e", name="second")
    assert first["metrics"] == second["metrics"]
    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert not any("test" in key for key in first["metrics"])
    data_meta = read_json(prepared / "metadata.json")
    runs = ranked_runs("e2e", data_meta["dataset_sha256"], data_meta["split_sha256"])
    assert len(runs) == 2
    assert ranked_runs("e2e", "wrong-dataset", data_meta["split_sha256"]) == []
    selection = promote("e2e", "e2e-classifier", prepared, tracking / "registry")
    model, metadata = load_checkpoint(tracking / "registry/champion.pt")
    assert metadata["run_id"] == selection["run_id"]
    registered = mlflow.pytorch.load_model("models:/e2e-classifier@champion")
    with torch.inference_mode():
        torch.testing.assert_close(model(torch.ones(1, 8)), registered(torch.ones(1, 8)))
    result = export_model(tracking / "registry/champion.pt", prepared, tracking / "export")
    assert max(result["parity_max_abs_error"].values()) < 1e-5
    profile = profile_model(tracking / "registry/champion.pt", prepared, tracking / "profile")
    assert profile["ms_per_batch"] > 0
    assert (tracking / "profile/trace.json").is_file()
    with np.load(prepared / "splits.npz") as data:
        assert len(data["test_x"]) == 40


@pytest.mark.smoke
def test_cli_help_and_generation(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1]
    params = tmp_path / "params.yaml"
    params.write_text("dataset:\n  n_samples: 40\n", encoding="utf-8")
    raw = tmp_path / "raw.csv"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlops_my.data",
            "generate",
            "--params",
            str(params),
            "--raw",
            str(raw),
        ],
        cwd=source,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=os.environ | {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
        check=True,
    )
    assert raw.is_file() and "40" in result.stdout
    result = subprocess.run(
        [sys.executable, "-m", "mlops_my.train", "--help"],
        capture_output=True,
        text=True,
        env=os.environ | {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
        check=True,
    )
    assert "--epochs" in result.stdout
