"""Проверяет настоящий HTTP-сервер. Работает и в окружении serve без torch."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from mlops_my.bundle import resolve_model_path


def request_json(url: str, features: list[float] | None = None, key: str = "") -> tuple[int, dict]:
    headers = {"Content-Type": "application/json", "X-API-Key": key}
    data = json.dumps({"features": features}).encode() if features is not None else None
    try:
        with urlopen(Request(url, data=data, headers=headers), timeout=3) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def smoke(model: Path) -> dict:
    model = resolve_model_path(model)
    metadata = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = "local-smoke-test"
    env = os.environ | {
        "MODEL_PATH": str(model.resolve()),
        "MODEL_METADATA_PATH": str(model.with_suffix(".json").resolve()),
        "MODEL_API_KEY": key,
        "PYTHONIOENCODING": "utf-8",
    }
    with TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "mlops_my.api:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            env=env,
            stdout=log,
            stderr=log,
        )
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 40
            while True:
                try:
                    status, health = request_json(url + "/health")
                    if status == 200:
                        break
                except (URLError, TimeoutError, OSError):
                    pass
                if process.poll() is not None or time.monotonic() > deadline:
                    log.seek(0)
                    raise RuntimeError("API не запустился: " + log.read())
                time.sleep(0.2)
            n_features = metadata["n_features"]
            status, positive = request_json(url + "/predict", [1.0] * n_features, key)
            if status != 200 or positive["class_id"] != 1:
                raise RuntimeError(f"Ошибка положительного примера: {positive}")
            status, negative = request_json(url + "/predict", [-1.0] * n_features, key)
            if status != 200 or negative["class_id"] != 0:
                raise RuntimeError(f"Ошибка отрицательного примера: {negative}")
            if request_json(url + "/predict", [1.0] * n_features)[0] != 401:
                raise RuntimeError("API принял запрос без ключа")
            if request_json(url + "/predict", [1.0] * (n_features + 1), key)[0] != 422:
                raise RuntimeError("API принял неверное число признаков")
            return {
                "health": health,
                "positive": positive,
                "negative": negative,
                "missing_key_status": 401,
                "invalid_shape_status": 422,
            }
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/export/current.json"))
    args = parser.parse_args()
    print(json.dumps(smoke(args.model), indent=2))


if __name__ == "__main__":
    main()
