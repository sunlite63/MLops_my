"""Обучение в Docker: создаёт ONNX и metadata в подключённом томе /models."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from mlops_my.bundle import publish_bundle
from mlops_my.config import DatasetConfig, TrainConfig, load_config
from mlops_my.data import generate, prepare
from mlops_my.export import export_model
from mlops_my.train import train_model


def main() -> None:
    values = load_config(Path(os.getenv("PARAMS_PATH", "/app/params.yaml")))
    destination = Path(os.getenv("MODEL_DIR", "/models"))
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as directory:
        work = Path(directory)
        generate(DatasetConfig(**values["dataset"]), work / "raw.csv")
        prepare(DatasetConfig(**values["dataset"]), work / "raw.csv", work / "prepared")
        run = train_model(
            TrainConfig(**values["train"]),
            work / "prepared",
            work / "train",
            experiment="synthetic-compose",
            name="container",
        )
        exported = export_model(
            work / "train/model.pt",
            work / "prepared",
            work / "export",
            version=os.getenv("MODEL_VERSION", "container"),
        )
        publish_bundle(Path(exported["model_path"]).parent, destination)
    print(json.dumps({"run_id": run["run_id"], "output": str(destination)}))


if __name__ == "__main__":
    main()
