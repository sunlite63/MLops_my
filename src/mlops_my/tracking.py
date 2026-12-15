"""MLflow: локальная SQLite по умолчанию или внешний tracking server."""

import os
from collections.abc import Iterator
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion


def iter_runs(
    client: MlflowClient, experiment_ids: list[str], *, filter_string: str, order_by: list[str]
) -> Iterator[Run]:
    token = None
    while True:
        page = client.search_runs(
            experiment_ids,
            filter_string=filter_string,
            order_by=order_by,
            max_results=1000,
            page_token=token,
        )
        yield from page
        token = page.token
        if not token:
            return


def iter_model_versions(client: MlflowClient, filter_string: str) -> Iterator[ModelVersion]:
    token = None
    while True:
        page = client.search_model_versions(filter_string, max_results=1000, page_token=token)
        yield from page
        token = page.token
        if not token:
            return


def configure_tracking(experiment: str) -> str:
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        root = Path("artifacts/mlflow").resolve()
        root.mkdir(parents=True, exist_ok=True)
        uri = "sqlite:///" + (root / "tracking.db").as_posix()
    mlflow.set_tracking_uri(uri)
    if uri.startswith("sqlite:"):
        client = MlflowClient()
        if client.get_experiment_by_name(experiment) is None:
            artifacts = Path("artifacts/mlflow/store").resolve()
            artifacts.mkdir(parents=True, exist_ok=True)
            client.create_experiment(experiment, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(experiment)
    return uri


def ranked_runs(
    experiment: str, dataset_hash: str, split_hash: str, prepared_hash: str | None = None
) -> list[Run]:
    configure_tracking(experiment)
    client = MlflowClient()
    record = client.get_experiment_by_name(experiment)
    if record is None:
        raise ValueError(f"Не найден эксперимент {experiment}")
    # Сравниваются только модели, обученные на одних данных и одном разбиении.
    runs = iter_runs(
        client,
        [record.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' "
            f"and tags.dataset_sha256 = '{dataset_hash}' "
            f"and tags.split_sha256 = '{split_hash}'"
            + (f" and tags.prepared_sha256 = '{prepared_hash}'" if prepared_hash else "")
        ),
        order_by=["metrics.best_val_accuracy DESC", "metrics.best_val_loss ASC"],
    )
    return [
        run
        for run in runs
        if run.data.tags.get("model_uri") and run.data.tags.get("publication_valid") != "false"
    ]
