"""Параметры, общие для CLI, DVC и контейнерного обучения."""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from mlops_my.utils import positive_integer


def valid_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed должен быть целым числом от 0 до 2**32 - 1")


@dataclass(frozen=True)
class DatasetConfig:
    n_samples: int = 2000
    n_features: int = 8
    seed: int = 42
    split_seed: int = 42
    test_size: float = 0.2
    validation_size: float = 0.2

    def __post_init__(self) -> None:
        positive_integer(self.n_samples, "n_samples")
        positive_integer(self.n_features, "n_features")
        if self.n_samples < 30:
            raise ValueError("Нужно хотя бы 30 объектов для стратифицированного разбиения")
        valid_seed(self.seed)
        valid_seed(self.split_seed)
        if not (0 < self.test_size < 1 and 0 < self.validation_size < 1):
            raise ValueError("Доли validation и test должны лежать между 0 и 1")
        if self.test_size + self.validation_size >= 1:
            raise ValueError("Сумма долей validation и test должна быть меньше 1")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 25
    batch_size: int = 32
    learning_rate: float = 0.01
    hidden_size: int = 32
    dropout: float = 0.1
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "hidden_size"):
            positive_integer(getattr(self, name), name)
        valid_seed(self.seed)
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate должен быть конечным и положительным")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout должен лежать в диапазоне [0, 1)")


def load_config(path: Path = Path("params.yaml")) -> dict[str, Any]:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Файл параметров должен содержать YAML-словарь")
    dataset = DatasetConfig(**values.get("dataset", {}))
    train = TrainConfig(**values.get("train", {}))
    experiment = values.get("tracking", {}).get("experiment", "synthetic-classifier")
    if not isinstance(experiment, str) or not experiment.strip():
        raise ValueError("tracking.experiment должен быть непустой строкой")
    return {
        "dataset": asdict(dataset),
        "train": asdict(train),
        "tracking": {"experiment": experiment},
    }
