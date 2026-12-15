from pathlib import Path

import pytest
import torch

from mlops_my.config import DatasetConfig
from mlops_my.data import generate, prepare


@pytest.fixture(scope="session", autouse=True)
def cpu_threads() -> None:
    torch.set_num_threads(1)


@pytest.fixture
def prepared(tmp_path: Path) -> Path:
    config = DatasetConfig(n_samples=200, n_features=8)
    generate(config, tmp_path / "raw.csv")
    target = tmp_path / "prepared"
    prepare(config, tmp_path / "raw.csv", target)
    return target


@pytest.fixture
def tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///" + (tmp_path / "tracking.db").as_posix())
    return tmp_path
