"""Проверяет настоящий MLflow HTTP server, обучение и сохранение артефактов."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

from mlflow import MlflowClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    uri = f"http://127.0.0.1:{port}"
    with (
        TemporaryDirectory() as directory,
        TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as log,
    ):
        work = Path(directory)
        env = os.environ | {
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false",
            "PYTHONIOENCODING": "utf-8",
        }
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mlflow",
                "server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
                "--backend-store-uri",
                "sqlite:///" + (work / "tracking.db").as_posix(),
                "--artifacts-destination",
                str(work / "store"),
            ],
            stdout=log,
            stderr=log,
            env=env,
        )
        try:
            deadline = time.monotonic() + 60
            while True:
                try:
                    with urlopen(uri + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, OSError):
                    pass
                if server.poll() is not None or time.monotonic() > deadline:
                    log.seek(0)
                    raise RuntimeError("MLflow не запустился: " + log.read())
                time.sleep(0.2)
            output = work / "train"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mlops_my.train",
                    "--epochs",
                    "2",
                    "--experiment",
                    "http-server-check",
                    "--output",
                    str(output),
                    "--prepared",
                    str(args.prepared),
                ],
                env=env | {"MLFLOW_TRACKING_URI": uri},
                check=True,
            )
            result = json.loads((output / "run.json").read_text(encoding="utf-8"))
            client = MlflowClient(tracking_uri=uri)
            run = client.get_run(result["run_id"])
            artifacts = [entry.path for entry in client.list_artifacts(result["run_id"])]
            if run.info.status != "FINISHED" or "model.pt" not in artifacts:
                raise RuntimeError("MLflow HTTP не сохранил завершённый запуск с моделью")
            print(
                json.dumps(
                    {"http_tracking": True, "status": run.info.status, "artifacts": artifacts},
                    indent=2,
                )
            )
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)


if __name__ == "__main__":
    main()
