"""Публикация локальных результатов в MLflow, в том числе после DVC checkout."""

import argparse
import json
import logging
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from mlflow import MlflowClient

from mlops_my.bundle import publish_bundle, resolve_model_path
from mlops_my.config import load_config
from mlops_my.integrity import LINEAGE_KEYS, require_lineage, validate_prepared
from mlops_my.model import load_checkpoint, save_checkpoint
from mlops_my.tracking import configure_tracking, iter_runs
from mlops_my.utils import file_hash, read_json, write_json


def model_requirements(*, lightning: bool = False) -> list[str]:
    base = torch.__version__.split("+")[0]
    packages = ["cloudpickle", "numpy"]
    if lightning:
        packages += ["pytorch-lightning", "scikit-learn", "pyyaml"]
    return [
        "--extra-index-url https://download.pytorch.org/whl/cpu",
        f"torch=={base}+cpu; sys_platform != 'darwin'",
        f"torch=={base}; sys_platform == 'darwin'",
        *[f"{name}=={version(name)}" for name in packages],
    ]


def log_portable_model(model: torch.nn.Module, example: np.ndarray, *, lightning: bool = False):
    return mlflow.pytorch.log_model(
        model.eval(),
        name="classifier",
        input_example=example,
        code_paths=[str(Path(__file__).parent.resolve())],
        pip_requirements=model_requirements(lightning=lightning),
    )


def verify_publication(
    run_id: str, uri: str, predictor: torch.nn.Module, metadata: dict, batch: torch.Tensor
) -> None:
    """Запись в БД недостаточна: проверяем checkpoint и загружаемую модель."""
    with TemporaryDirectory() as directory:
        checkpoint = Path(
            mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="model.pt", dst_path=directory
            )
        )
        restored, restored_meta = load_checkpoint(checkpoint)
        if restored_meta != metadata | {"run_id": run_id}:
            raise ValueError("Метаданные опубликованного checkpoint не совпадают с обучением")
        torch.testing.assert_close(restored.state_dict(), predictor.state_dict(), rtol=0, atol=0)
        published = mlflow.pytorch.load_model(uri)
        with torch.inference_mode():
            torch.testing.assert_close(published(batch), predictor(batch))


def publish_training(training: Path, prepared: Path, experiment: str) -> dict:
    data_meta = validate_prepared(prepared)
    predictor, metadata = load_checkpoint(training / "model.pt")
    require_lineage(metadata, data_meta)
    local = read_json(training / "run.json")
    if local["training_id"] != metadata["training_id"]:
        raise ValueError("Локальные результаты и checkpoint относятся к разным обучениям")
    checkpoint_hash = file_hash(training / "model.pt")
    with np.load(prepared / "splits.npz", allow_pickle=False) as data:
        example = data["train_x"][:2]
        batch = torch.from_numpy(data["val_x"])
    configure_tracking(experiment)
    client = MlflowClient()
    record = client.get_experiment_by_name(experiment)
    if record is None:
        raise RuntimeError("Не создан эксперимент MLflow")
    previous = iter_runs(
        client,
        [record.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' "
            f"and tags.training_id = '{metadata['training_id']}' "
            f"and tags.source_checkpoint_sha256 = '{checkpoint_hash}'"
        ),
        order_by=["attributes.start_time DESC"],
    )
    # Не доверяем локальному receipt: в другом MLflow его run может отсутствовать.
    for existing in previous:
        uri = existing.data.tags.get("model_uri")
        if not uri or existing.data.tags.get("publication_valid") == "false":
            continue
        try:
            verify_publication(existing.info.run_id, uri, predictor, metadata, batch)
        except Exception as error:
            # Чтение/десериализация повреждённого артефакта может дать разные типы ошибок.
            # Помечаем его отдельно, чтобы Registry не выбрал эту публикацию по старым метрикам.
            logging.getLogger(__name__).warning(
                "Публикация %s непригодна для повторного использования: %s",
                existing.info.run_id,
                error,
            )
            client.set_tag(existing.info.run_id, "publication_valid", "false")
            continue
        return {
            "run_id": existing.info.run_id,
            "model_uri": uri,
            "training_id": metadata["training_id"],
            "reused": True,
        }
    history = json.loads((training / "history.json").read_text(encoding="utf-8"))
    with mlflow.start_run(run_name=local.get("name", "restored")) as run:
        mlflow.log_params(metadata["train_config"] | {"n_features": metadata["n_features"]})
        mlflow.set_tags(
            {key: str(metadata[key]) for key in LINEAGE_KEYS}
            | {
                "training_id": metadata["training_id"],
                "git_commit": metadata["git_commit"],
                "source_checkpoint_sha256": checkpoint_hash,
            }
        )
        for epoch, metrics in enumerate(history, start=1):
            mlflow.log_metrics(metrics, step=epoch)
        mlflow.log_metrics(local["metrics"])
        with TemporaryDirectory() as directory:
            tracked_checkpoint = Path(directory) / "model.pt"
            save_checkpoint(tracked_checkpoint, predictor, metadata | {"run_id": run.info.run_id})
            mlflow.log_artifact(str(tracked_checkpoint))
        for name in ("history.json", "metrics.json", "learning-curves.png"):
            mlflow.log_artifact(str(training / name))
        info = log_portable_model(predictor, example)
        mlflow.set_tag("model_uri", info.model_uri)
        verify_publication(run.info.run_id, info.model_uri, predictor, metadata, batch)
        mlflow.set_tag("publication_valid", "true")
        result = {
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "training_id": metadata["training_id"],
            "reused": False,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--training-dir", type=Path, default=Path("artifacts/train"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/tracking/run.json"))
    parser.add_argument("--experiment")
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--serve-dir", type=Path, default=Path("artifacts/export"))
    args = parser.parse_args()
    experiment = args.experiment or load_config(args.params)["tracking"]["experiment"]
    result = publish_training(args.training_dir, args.prepared, experiment)
    if args.export_dir is not None:
        model = resolve_model_path(args.export_dir)
        metadata = read_json(model.with_suffix(".json"))
        require_lineage(metadata, validate_prepared(args.prepared))
        if metadata["training_id"] != result["training_id"]:
            raise ValueError("Экспорт и обучение относятся к разным training_id")
        active = publish_bundle(model.parent, args.serve_dir)
        result["model_path"] = str(active.resolve())
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
