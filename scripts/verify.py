"""Повторяемая проверка Python/DVC; --containers также запускает Docker Compose."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen


def run(arguments: list[str], cwd: Path) -> None:
    print("+ " + " ".join(arguments), flush=True)
    subprocess.run(arguments, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--containers", action="store_true")
    parser.add_argument("--airflow", action="store_true", help="Проверить Airflow Compose и DAG")
    parser.add_argument("--infrastructure-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if shutil.which("uv") is None:
        raise RuntimeError("Установите uv и добавьте его в PATH")
    checks = [
        ["uv", "lock", "--check"],
        ["uv", "run", "--locked", "ruff", "check", "."],
        ["uv", "run", "--locked", "ruff", "format", "--check", "."],
        ["uv", "run", "--locked", "ty", "check", "src", "scripts", "tests"],
        [sys.executable, "-m", "pytest", "--cov=src/mlops_my", "--cov-report=term-missing"],
        ["uv", "run", "--locked", "dvc", "repro"],
        ["uv", "run", "--locked", "dvc", "status"],
        [sys.executable, "scripts/smoke_api.py"],
    ]
    if args.infrastructure_only and not (args.containers or args.airflow):
        parser.error("--infrastructure-only требует --containers или --airflow")
    if not args.infrastructure_only:
        for command in checks:
            run(command, root)
    results = {}
    if args.containers:
        if shutil.which("docker") is None:
            raise RuntimeError("Установите и запустите Docker Desktop")
        run(["docker", "compose", "config", "--quiet"], root)
        run(["docker", "compose", "up", "--build", "-d", "--wait", "--wait-timeout", "600"], root)
        with urlopen("http://127.0.0.1:8000/health", timeout=5) as response:
            before = json.load(response)
            if before["status"] != "ok":
                raise RuntimeError("Docker API не готов")
        run(["docker", "compose", "restart", "inference"], root)
        run(["docker", "compose", "up", "-d", "--wait", "--no-deps", "inference"], root)
        with urlopen("http://127.0.0.1:8000/health", timeout=5) as response:
            after = json.load(response)
        if before["model_sha256"] != after["model_sha256"]:
            raise RuntimeError("После перезапуска Docker API изменилась модель")
        results["compose"] = {"health": after, "restart_preserves_model": True}
    if args.airflow:
        if shutil.which("docker") is None:
            raise RuntimeError("Установите и запустите Docker Desktop")
        run([sys.executable, "scripts/init_airflow.py"], root)
        compose = ["docker", "compose", "--env-file", ".env.airflow", "-f", "compose.airflow.yaml"]
        run(compose + ["config", "--quiet"], root)
        run(compose + ["up", "--build", "-d", "--wait", "--wait-timeout", "900"], root)
        code = (
            "from airflow.models import DagBag; "
            "bag=DagBag('/opt/airflow/dags', include_examples=False); "
            "assert not bag.import_errors, bag.import_errors; "
            "assert 'synthetic_mlops' in bag.dags"
        )
        run(compose + ["exec", "-T", "airflow-scheduler", "python", "-c", code], root)
        run(
            compose
            + ["exec", "-T", "airflow-scheduler", "airflow", "dags", "test", "synthetic_mlops"],
            root,
        )
        code = (
            "from airflow.models import DagRun; "
            "from airflow.utils.session import create_session; "
            "from sqlalchemy import desc; "
            "session=create_session(); db=session.__enter__(); "
            "run=db.query(DagRun).filter(DagRun.dag_id=='synthetic_mlops')."
            "order_by(desc(DagRun.execution_date)).first(); "
            "assert run and run.state=='success'; "
            "tasks=run.get_task_instances(session=db); "
            "assert len(tasks)==10 and all(t.state=='success' for t in tasks); "
            "session.__exit__(None,None,None)"
        )
        run(compose + ["exec", "-T", "airflow-scheduler", "python", "-c", code], root)
        results["airflow_compose"] = {"dag": "synthetic_mlops", "successful_tasks": 10}
    if results:
        output = root / "artifacts/infrastructure-verification.json"
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Все выбранные проверки завершились успешно")


if __name__ == "__main__":
    main()
