"""Альтернативное обучение PyTorch Lightning с MLflow autolog и validation."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pytorch_lightning as pl
import torch
from torch import Tensor, nn

from mlops_my.config import TrainConfig, load_config
from mlops_my.data import build_loader
from mlops_my.integrity import validate_prepared
from mlops_my.model import Predictor, SimpleClassifier
from mlops_my.publication import log_portable_model
from mlops_my.tracking import configure_tracking
from mlops_my.utils import write_json


class LightningClassifier(pl.LightningModule):
    def __init__(self, n_features: int, config: TrainConfig, mean: Tensor, scale: Tensor) -> None:
        super().__init__()
        self.save_hyperparameters({"n_features": n_features, **asdict(config)})
        self.predictor = Predictor(
            SimpleClassifier(n_features, config.hidden_size, dropout=config.dropout), mean, scale
        )
        self.learning_rate = config.learning_rate
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, features: Tensor) -> Tensor:
        return self.predictor(features)

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        features, labels = batch
        logits = self(features)
        loss = self.loss_fn(logits, labels)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels))
        self.log(
            "train_accuracy",
            (logits.argmax(1) == labels).float().mean(),
            on_step=False,
            on_epoch=True,
            batch_size=len(labels),
        )
        return loss

    def validation_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> None:
        features, labels = batch
        logits = self(features)
        self.log("val_loss", self.loss_fn(logits, labels), on_epoch=True, batch_size=len(labels))
        self.log(
            "val_accuracy",
            (logits.argmax(1) == labels).float().mean(),
            on_epoch=True,
            batch_size=len(labels),
        )

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)


def run_autolog(config: TrainConfig, prepared: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    pl.seed_everything(config.seed, workers=True)
    metadata = validate_prepared(prepared)
    with np.load(prepared / "splits.npz", allow_pickle=False) as data:
        train = build_loader(
            torch.from_numpy(data["train_x"]),
            torch.from_numpy(data["train_y"]),
            config.batch_size,
            shuffle=True,
            seed=config.seed,
        )
        val = build_loader(
            torch.from_numpy(data["val_x"]), torch.from_numpy(data["val_y"]), config.batch_size
        )
        model = LightningClassifier(
            metadata["n_features"],
            config,
            torch.from_numpy(data["mean"]),
            torch.from_numpy(data["scale"]),
        )
    configure_tracking("synthetic-classifier-autolog")
    mlflow.pytorch.autolog(log_models=False, checkpoint=False)
    trainer = pl.Trainer(
        max_epochs=config.epochs,
        accelerator="cpu",
        devices=1,
        deterministic=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=str(output),
    )
    try:
        with mlflow.start_run(run_name="lightning") as run:
            mlflow.set_tags({key: metadata[key] for key in ("dataset_sha256", "split_sha256")})
            trainer.fit(model, train, val)
            with np.load(prepared / "splits.npz", allow_pickle=False) as data:
                info = log_portable_model(model, data["train_x"][:2], lightning=True)
            mlflow.set_tag("model_uri", info.model_uri)
            metrics = {key: float(value) for key, value in trainer.callback_metrics.items()}
            result = {"run_id": run.info.run_id, "model_uri": info.model_uri, "metrics": metrics}
            write_json(output / "autolog.json", result)
            mlflow.log_artifact(str(output / "autolog.json"))
    finally:
        mlflow.pytorch.autolog(disable=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/lightning"))
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    config = replace(TrainConfig(**load_config(args.params)["train"]), epochs=args.epochs)
    print(json.dumps(run_autolog(config, args.prepared, args.output), indent=2))


if __name__ == "__main__":
    main()
