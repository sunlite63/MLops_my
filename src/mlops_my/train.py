"""Обучение MLP; история, лучшая validation-эпоха и модель сохраняются в MLflow."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import matplotlib
import numpy as np
import torch

from mlops_my.config import TrainConfig, load_config
from mlops_my.data import build_loader
from mlops_my.integrity import LINEAGE_KEYS, validate_prepared
from mlops_my.model import Predictor, SimpleClassifier, save_checkpoint
from mlops_my.publication import publish_training
from mlops_my.trainer import Trainer
from mlops_my.utils import git_revision, write_json


def learning_curves(history: list[dict[str, float]], path: Path) -> None:
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9, 3))
    for axis, name in zip(axes, ("loss", "accuracy"), strict=True):
        for split in ("train", "val"):
            axis.plot(
                range(1, len(history) + 1), [m[f"{split}_{name}"] for m in history], label=split
            )
        axis.set(xlabel="Epoch", ylabel=name)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def train_model(
    config: TrainConfig,
    prepared: Path,
    output: Path,
    *,
    experiment: str = "synthetic-classifier",
    name: str = "baseline",
    track: bool = True,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    data_meta = validate_prepared(prepared)
    with np.load(prepared / "splits.npz", allow_pickle=False) as data:
        # Test-массивы намеренно не читаются в обучающем сценарии.
        train_x = torch.from_numpy(data["train_x"])
        train_y = torch.from_numpy(data["train_y"])
        val_x = torch.from_numpy(data["val_x"])
        val_y = torch.from_numpy(data["val_y"])
        mean = torch.from_numpy(data["mean"])
        scale = torch.from_numpy(data["scale"])
    train_loader = build_loader(train_x, train_y, config.batch_size, shuffle=True, seed=config.seed)
    val_loader = build_loader(val_x, val_y, config.batch_size)
    predictor = Predictor(
        SimpleClassifier(data_meta["n_features"], config.hidden_size, dropout=config.dropout),
        mean,
        scale,
    )
    trainer = Trainer(predictor, lr=config.learning_rate)
    output.mkdir(parents=True, exist_ok=True)
    history = trainer.fit(train_loader, val_loader, epochs=config.epochs)
    metadata = {
        **{key: data_meta[key] for key in LINEAGE_KEYS},
        "git_commit": git_revision(),
        "training_id": uuid4().hex,
        "run_id": None,
        "train_config": asdict(config),
        "best_epoch": trainer.best_epoch,
        "best_val_accuracy": trainer.best_metrics["val_accuracy"],
        "best_val_loss": trainer.best_metrics["val_loss"],
    }
    metrics = {
        "best_val_accuracy": metadata["best_val_accuracy"],
        "best_val_loss": metadata["best_val_loss"],
        "best_epoch": trainer.best_epoch,
        "train_loss_first": history[0]["train_loss"],
        "train_loss_last": history[-1]["train_loss"],
    }
    save_checkpoint(output / "model.pt", predictor, metadata)
    write_json(output / "history.json", history)
    write_json(output / "metrics.json", metrics)
    learning_curves(history, output / "learning-curves.png")
    result = metadata | {"name": name, "metrics": metrics}
    write_json(output / "run.json", result)
    if track:
        result |= publish_training(output, prepared, experiment)
        write_json(output / "tracking.json", result)
        write_json(output / "run.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/train"))
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--experiment")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--no-track", action="store_true", help="Только локальные результаты (DVC)")
    args = parser.parse_args()
    values = load_config(args.params)
    config = TrainConfig(**values["train"])
    overrides = {
        key: getattr(args, key)
        for key in ("epochs", "learning_rate", "hidden_size")
        if getattr(args, key) is not None
    }
    config = replace(config, **overrides)
    result = train_model(
        config,
        args.prepared,
        args.output,
        name=args.name,
        experiment=args.experiment or values["tracking"]["experiment"],
        track=not args.no_track,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
