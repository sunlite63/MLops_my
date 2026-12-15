"""Проверка кандидатов до переключения alias; откат при ошибке фиксации."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from mlops_my.config import load_config
from mlops_my.integrity import require_lineage, validate_prepared
from mlops_my.model import load_checkpoint
from mlops_my.tracking import iter_model_versions, ranked_runs
from mlops_my.utils import file_hash, read_json, write_json


def _alias(client: MlflowClient, name: str, alias: str) -> str | None:
    try:
        value = client.get_registered_model(name).aliases.get(alias)
        return str(value) if value is not None else None
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return None


def _version(client: MlflowClient, name: str, run) -> str:
    for existing in iter_model_versions(client, f"name = '{name}'"):
        if existing.tags.get("source_run") == run.info.run_id:
            return str(existing.version)
    version = mlflow.register_model(run.data.tags["model_uri"], name)
    client.set_model_version_tag(name, version.version, "source_run", run.info.run_id)
    return str(version.version)


def _restore_file(path: Path, contents: bytes | None) -> None:
    if contents is None:
        path.unlink(missing_ok=True)
    else:
        temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
        try:
            temporary.write_bytes(contents)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def promote(
    experiment: str,
    model_name: str,
    prepared: Path,
    output: Path,
    *,
    run_ids: set[str] | None = None,
) -> dict:
    metadata = validate_prepared(prepared)
    runs = ranked_runs(
        experiment,
        metadata["dataset_sha256"],
        metadata["split_sha256"],
        metadata["prepared_sha256"],
    )
    if run_ids is not None:
        runs = [run for run in runs if run.info.run_id in run_ids]
        if {run.info.run_id for run in runs} != run_ids:
            raise ValueError("Не все указанные запуски завершены на выбранных данных")
    if len(runs) < 2:
        raise ValueError("Для сравнения нужны минимум два завершённых запуска на одних данных")
    client = MlflowClient()
    with np.load(prepared / "splits.npz", allow_pickle=False) as data:
        batch = torch.from_numpy(data["val_x"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory)
        candidates = []
        # Сеть, checkpoint и соответствие данных проверяются до любых изменений alias.
        for index, run in enumerate(reversed(runs[:2])):
            predictor = mlflow.pytorch.load_model(run.data.tags["model_uri"])
            target = stage / str(index)
            target.mkdir()
            checkpoint = Path(
                mlflow.artifacts.download_artifacts(
                    run_id=run.info.run_id, artifact_path="model.pt", dst_path=str(target)
                )
            )
            local, candidate_meta = load_checkpoint(checkpoint)
            require_lineage(candidate_meta, metadata)
            if candidate_meta["run_id"] != run.info.run_id:
                raise ValueError("Checkpoint не соответствует выбранному MLflow run")
            with torch.inference_mode():
                torch.testing.assert_close(local(batch), predictor(batch))
            version = _version(client, model_name, run)
            by_version = mlflow.pytorch.load_model(f"models:/{model_name}/{version}")
            with torch.inference_mode():
                torch.testing.assert_close(local(batch), by_version(batch))
            candidates.append((version, checkpoint, local))
        challenger, champion = candidates[0][0], candidates[1][0]
        checkpoint = candidates[1][1]
        result = {
            "model_name": model_name,
            "champion_version": champion,
            "champion_uri": f"models:/{model_name}@champion",
            "versions": [challenger, champion],
            "run_id": runs[0].info.run_id,
            "checkpoint_sha256": file_hash(checkpoint),
            "ranking": [
                {
                    "name": run.info.run_name,
                    "run_id": run.info.run_id,
                    "val_accuracy": run.data.metrics["best_val_accuracy"],
                    "val_loss": run.data.metrics["best_val_loss"],
                }
                for run in runs
            ],
        }
        write_json(stage / "selection.json", result)
        output.mkdir(parents=True, exist_ok=True)
        previous = {
            alias: _alias(client, model_name, alias) for alias in ("champion", "challenger")
        }
        backups = {
            name: (output / name).read_bytes() if (output / name).exists() else None
            for name in ("champion.pt", "selection.json")
        }
        changed = []
        try:
            _restore_file(output / "champion.pt", checkpoint.read_bytes())
            _restore_file(output / "selection.json", (stage / "selection.json").read_bytes())
            for alias, version in (("challenger", challenger), ("champion", champion)):
                # Учитываем и неоднозначный сетевой сбой после принятого запроса.
                changed.append(alias)
                client.set_registered_model_alias(model_name, alias, version)
            by_alias = mlflow.pytorch.load_model(f"models:/{model_name}@champion")
            with torch.inference_mode():
                torch.testing.assert_close(candidates[1][2](batch), by_alias(batch))
        except Exception as failure:
            rollback_errors = []
            for alias in reversed(changed):
                try:
                    old_version = previous[alias]
                    if old_version is None:
                        if _alias(client, model_name, alias) is not None:
                            client.delete_registered_model_alias(model_name, alias)
                    else:
                        client.set_registered_model_alias(model_name, alias, old_version)
                except Exception as error:
                    rollback_errors.append(str(error))
            for name, contents in backups.items():
                try:
                    _restore_file(output / name, contents)
                except Exception as error:
                    rollback_errors.append(str(error))
            if rollback_errors:
                raise RuntimeError(
                    "Ошибка promotion и неполный откат: " + "; ".join(rollback_errors)
                ) from failure
            raise
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/registry"))
    parser.add_argument("--model-name", default="synthetic-classifier")
    parser.add_argument("--experiment")
    parser.add_argument("--run-file", type=Path, action="append", default=[])
    args = parser.parse_args()
    experiment = args.experiment or load_config(args.params)["tracking"]["experiment"]
    run_ids = {read_json(path)["run_id"] for path in args.run_file} if args.run_file else None
    print(
        json.dumps(
            promote(experiment, args.model_name, args.prepared, args.output, run_ids=run_ids),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
