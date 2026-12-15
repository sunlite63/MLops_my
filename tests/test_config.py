from pathlib import Path

import pytest

from mlops_my import calculate_sum
from mlops_my.config import DatasetConfig, TrainConfig, load_config


@pytest.mark.unit
@pytest.mark.parametrize(
    "override",
    [
        {"epochs": 0},
        {"batch_size": -1},
        {"hidden_size": 0},
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"dropout": 1},
        {"dropout": -0.1},
        {"seed": -1},
        {"seed": 2**32},
        {"epochs": True},
    ],
)
def test_invalid_training_config(override: dict) -> None:
    with pytest.raises(ValueError):
        TrainConfig(**override)


@pytest.mark.unit
@pytest.mark.parametrize(
    "override",
    [
        {"n_samples": 10},
        {"n_features": 0},
        {"test_size": 0},
        {"validation_size": 1},
        {"test_size": 0.6, "validation_size": 0.5},
        {"split_seed": -3},
    ],
)
def test_invalid_dataset_config(override: dict) -> None:
    with pytest.raises(ValueError):
        DatasetConfig(**override)


@pytest.mark.unit
def test_defaults_and_yaml_validation(tmp_path: Path) -> None:
    params = tmp_path / "params.yaml"
    params.write_text("{}", encoding="utf-8")
    assert load_config(params)["dataset"]["n_features"] == 8
    params.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(params)
    params.write_text("tracking:\n  experiment: ''", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(params)
    assert calculate_sum(2, 3) == 5
