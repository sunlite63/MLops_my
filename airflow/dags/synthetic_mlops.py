"""Airflow управляет теми же CLI, что используются локально и в DVC."""

import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from airflow.operators.python import PythonOperator  # ty: ignore[unresolved-import]

from airflow import DAG  # ty: ignore[unresolved-import]

WORKDIR = Path(os.getenv("MLOPS_WORKDIR", "/opt/mlops"))
PYTHON = os.getenv("MLOPS_PYTHON", "/opt/mlops/.venv/bin/python")
PREPARED = "artifacts/airflow/data/prepared"
RAW = "artifacts/airflow/data/raw.csv"
ROOT = "artifacts/airflow"


def run_project_command(*arguments: str) -> None:
    # Не используется shell=True: аргументы и пути передаются без shell-интерполяции.
    subprocess.run([PYTHON, *arguments], cwd=WORKDIR, check=True)


with DAG(
    dag_id="synthetic_mlops",
    description="CSV → PyTorch → MLflow Registry → ONNX → test и HTTP-проверка",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "arseny", "retries": 1, "retry_delay": timedelta(seconds=20)},
    tags=["mlops", "pytorch", "mlflow", "onnx"],
    doc_md="""
    Учебный MLOps DAG. Запускается вручную кнопкой Trigger DAG.
    Три конфигурации сравниваются по validation. Test используется после выбора модели.
    Результаты: `/opt/mlops/artifacts/airflow/`. DAG не развёртывает API в Kubernetes.
    """,
) as dag:

    def command(task_id: str, *arguments: str) -> PythonOperator:
        return PythonOperator(
            task_id=task_id, python_callable=run_project_command, op_args=list(arguments)
        )

    generate = command("generate", "-m", "mlops_my.data", "generate", "--raw", RAW)
    prepare = command(
        "prepare", "-m", "mlops_my.data", "prepare", "--raw", RAW, "--output", PREPARED
    )
    short = command(
        "train_short",
        "-m",
        "mlops_my.train",
        "--prepared",
        PREPARED,
        "--output",
        f"{ROOT}/short",
        "--name",
        "airflow-short",
        "--experiment",
        "synthetic-airflow",
        "--epochs",
        "4",
        "--learning-rate",
        "0.001",
        "--hidden-size",
        "8",
    )
    baseline = command(
        "train_baseline",
        "-m",
        "mlops_my.train",
        "--prepared",
        PREPARED,
        "--output",
        f"{ROOT}/baseline",
        "--name",
        "airflow-baseline",
        "--experiment",
        "synthetic-airflow",
    )
    fast = command(
        "train_fast",
        "-m",
        "mlops_my.train",
        "--prepared",
        PREPARED,
        "--output",
        f"{ROOT}/fast",
        "--name",
        "airflow-fast",
        "--experiment",
        "synthetic-airflow",
        "--epochs",
        "35",
        "--learning-rate",
        "0.02",
    )
    registry = command(
        "select_champion",
        "-m",
        "mlops_my.registry",
        "--prepared",
        PREPARED,
        "--output",
        f"{ROOT}/registry",
        "--model-name",
        "synthetic-airflow",
        "--experiment",
        "synthetic-airflow",
        "--run-file",
        f"{ROOT}/short/run.json",
        "--run-file",
        f"{ROOT}/baseline/run.json",
        "--run-file",
        f"{ROOT}/fast/run.json",
    )
    export = command(
        "export_onnx",
        "-m",
        "mlops_my.export",
        "--prepared",
        PREPARED,
        "--checkpoint",
        f"{ROOT}/registry/champion.pt",
        "--output",
        f"{ROOT}/export",
        "--version",
        "airflow-champion",
    )
    evaluate = command(
        "evaluate_test",
        "-m",
        "mlops_my.evaluate",
        "--prepared",
        PREPARED,
        "--model",
        f"{ROOT}/export/current.json",
        "--output",
        f"{ROOT}/evaluation.json",
    )
    profile = command(
        "profile_cpu",
        "-m",
        "mlops_my.profile",
        "--prepared",
        PREPARED,
        "--checkpoint",
        f"{ROOT}/registry/champion.pt",
        "--output",
        f"{ROOT}/profile",
    )
    api = command(
        "check_http_api", "scripts/smoke_api.py", "--model", f"{ROOT}/export/current.json"
    )

    generate >> prepare >> short >> baseline >> fast >> registry >> export
    export >> [evaluate, profile, api]
