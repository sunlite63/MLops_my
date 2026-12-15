"""Одна команда: три эксперимента → Registry → ONNX → test → проверка HTTP API."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from mlops_my.api import app
from mlops_my.config import DatasetConfig, TrainConfig, load_config
from mlops_my.data import generate, prepare
from mlops_my.evaluate import evaluate_model
from mlops_my.export import export_model
from mlops_my.profile import profile_model
from mlops_my.registry import promote
from mlops_my.train import train_model
from mlops_my.utils import write_json


def run_demo(params: Path, output: Path) -> dict:
    values = load_config(params)
    raw = output / "demo-data/raw.csv"
    prepared = output / "demo-data/prepared"
    dataset_config = DatasetConfig(**values["dataset"])
    generate(dataset_config, raw)
    prepare(dataset_config, raw, prepared)
    config = TrainConfig(**values["train"])
    experiment = values["tracking"]["experiment"]
    variants = [
        ("short", replace(config, epochs=4, hidden_size=8, learning_rate=0.001)),
        ("baseline", config),
        ("fast", replace(config, epochs=35, learning_rate=0.02)),
    ]
    runs = []
    for name, variant in variants:
        print(f"Обучение: {name}", flush=True)
        runs.append(
            train_model(
                variant, prepared, output / "experiments" / name, experiment=experiment, name=name
            )
        )
    selected = promote(
        experiment,
        "synthetic-classifier",
        prepared,
        output / "registry",
        run_ids={run["run_id"] for run in runs},
    )
    checkpoint = output / "registry/champion.pt"
    exported = export_model(
        checkpoint, prepared, output / "export", version=f"registry-v{selected['champion_version']}"
    )
    profile_result = profile_model(checkpoint, prepared, output / "profile")
    test = evaluate_model(output / "export/current.json", prepared, output / "evaluation.json")
    settings = {
        "MODEL_PATH": exported["model_path"],
        "MODEL_METADATA_PATH": str(Path(exported["model_path"]).with_suffix(".json")),
        "MODEL_API_KEY": "",
    }
    original = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        with TestClient(app) as client:
            health = client.get("/health")
            positive = client.post("/predict", json={"features": [1.0] * dataset_config.n_features})
            negative = client.post(
                "/predict", json={"features": [-1.0] * dataset_config.n_features}
            )
            if (
                health.status_code != 200
                or positive.status_code != 200
                or negative.status_code != 200
            ):
                raise RuntimeError("Проверка API завершилась ошибкой")
            if positive.json()["class_id"] != 1 or negative.json()["class_id"] != 0:
                raise RuntimeError("API вернул неверный класс для контрольного примера")
            api_result = {
                "health": health.json(),
                "positive": positive.json(),
                "negative": negative.json(),
            }
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    result = {
        "runs": [{"name": run["name"], **run["metrics"]} for run in runs],
        "selection": selected,
        "export": exported,
        "profile": profile_result,
        "test": test,
        "api": api_result,
    }
    write_json(output / "demo-report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    print(json.dumps(run_demo(args.params, args.output), indent=2))


if __name__ == "__main__":
    main()
