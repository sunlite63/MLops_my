"""CSV → фиксированные train/validation/test; стандартизация только по train."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from mlops_my.config import DatasetConfig, load_config, positive_integer
from mlops_my.utils import file_hash, value_hash, write_json

type Loader = DataLoader[tuple[Tensor, ...]]


@dataclass(frozen=True)
class Standardizer:
    mean: Tensor
    scale: Tensor

    @classmethod
    def fit(cls, features: Tensor) -> "Standardizer":
        if features.ndim != 2 or not features.numel() or not torch.isfinite(features).all():
            raise ValueError("Нужна непустая конечная матрица признаков")
        values = features.float()
        scale = values.std(dim=0, correction=0)
        return cls(values.mean(dim=0), torch.where(scale == 0, 1.0, scale))

    def transform(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[1] != len(self.mean):
            raise ValueError("Число признаков не соответствует стандартизатору")
        if not torch.isfinite(features).all():
            raise ValueError("Признаки должны быть конечными")
        return (features.float() - self.mean) / self.scale


def generate(config: DatasetConfig, output: Path) -> None:
    rng = np.random.default_rng(config.seed)
    features = rng.standard_normal((config.n_samples, config.n_features)).astype(np.float32)
    labels = (features.sum(axis=1) > 0).astype(np.int64)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([f"feature_{i}" for i in range(config.n_features)] + ["label"])
        for row, label in zip(features.tolist(), labels.tolist(), strict=True):
            writer.writerow([format(float(v), ".9g") for v in row] + [int(label)])


def read_csv(path: Path, n_features: int) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        expected = [f"feature_{i}" for i in range(n_features)] + ["label"]
        if next(reader, None) != expected:
            raise ValueError(f"Ожидаются столбцы {expected}")
        rows = list(reader)
    if not rows or any(len(row) != n_features + 1 for row in rows):
        raise ValueError("CSV пуст или содержит строки неверной длины")
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all() or np.max(np.abs(values[:, :-1])) > np.finfo(np.float32).max:
        raise ValueError("CSV содержит недопустимые значения")
    if not np.isin(values[:, -1], [0, 1]).all():
        raise ValueError("Метки должны быть 0 или 1")
    return values[:, :-1].astype(np.float32), values[:, -1].astype(np.int64)


def prepare(config: DatasetConfig, raw: Path, output: Path) -> dict:
    features, labels = read_csv(raw, config.n_features)
    if len(features) != config.n_samples:
        raise ValueError("Количество строк CSV не совпадает с dataset.n_samples")
    all_indices = np.arange(len(labels))
    train_val, test = train_test_split(
        all_indices, test_size=config.test_size, stratify=labels, random_state=config.split_seed
    )
    train, val = train_test_split(
        train_val,
        test_size=config.validation_size / (1 - config.test_size),
        stratify=labels[train_val],
        random_state=config.split_seed,
    )
    scaler = Standardizer.fit(torch.from_numpy(features[train]))
    splits = {"train": train.tolist(), "val": val.tolist(), "test": test.tolist()}
    metadata = {
        "schema_version": 2,
        "dataset_sha256": file_hash(raw),
        "split_sha256": value_hash(splits),
        "n_features": config.n_features,
        "sizes": {name: len(indices) for name, indices in splits.items()},
        "indices": splits,
        "mean": scaler.mean.tolist(),
        "scale": scaler.scale.tolist(),
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "splits.npz",
        **{f"{name}_x": features[idx] for name, idx in splits.items()},
        **{f"{name}_y": labels[idx] for name, idx in splits.items()},
        mean=scaler.mean.numpy(),
        scale=scaler.scale.numpy(),
    )
    metadata["prepared_sha256"] = file_hash(output / "splits.npz")
    write_json(output / "metadata.json", metadata)
    return metadata


def build_loader(
    features: Tensor, labels: Tensor, batch_size: int, *, shuffle: bool = False, seed: int = 42
) -> Loader:
    positive_integer(batch_size, "batch_size")
    if features.ndim != 2 or labels.shape != (len(features),) or not len(features):
        raise ValueError("Ожидаются непустые features[N, D] и labels[N]")
    return DataLoader(
        TensorDataset(features.float(), labels.long()),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "prepare"])
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/synthetic.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    config = DatasetConfig(**load_config(args.params)["dataset"])
    if args.stage == "generate":
        generate(config, args.raw)
        print(f"Создан {args.raw}: {config.n_samples} строк")
    else:
        print(prepare(config, args.raw, args.output)["sizes"])


if __name__ == "__main__":
    main()
