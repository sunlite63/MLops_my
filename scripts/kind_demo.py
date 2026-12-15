"""Локальный kind: две модели, replicas, rollout/rollback, ConfigMap, Secret и PVC."""

import argparse
import json
import secrets
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

from mlops_my.config import DatasetConfig, TrainConfig, load_config
from mlops_my.data import generate, prepare
from mlops_my.export import export_model
from mlops_my.train import train_model
from mlops_my.utils import write_json

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts/kind"
KUBECONFIG = WORK / "kubeconfig"


def run(arguments: list[str], *, stdin: str | None = None, capture: bool = False) -> str:
    print("+ " + " ".join(arguments), flush=True)
    result = subprocess.run(
        arguments,
        cwd=ROOT,
        input=stdin,
        text=True,
        encoding="utf-8",
        capture_output=capture,
        check=True,
    )
    return result.stdout.strip() if capture else ""


def kubectl(*arguments: str, stdin: str | None = None, capture: bool = False) -> str:
    return run(
        ["kubectl", "--kubeconfig", str(KUBECONFIG), *arguments], stdin=stdin, capture=capture
    )


def in_client(code: str) -> dict:
    output = kubectl(
        "-n",
        "mlops-my",
        "exec",
        "-i",
        "mlops-client",
        "--",
        "python",
        "-",
        stdin=code,
        capture=True,
    )
    return json.loads(output)


def check_service(url: str, *, key: str = "", expected: int = 200) -> dict:
    code = f"""
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError
try:
    request = Request({url!r}, data=b'{{"features":[1,1,1,1,1,1,1,1]}}',
                      headers={{'Content-Type':'application/json','X-API-Key':{key!r}}})
    with urlopen(request, timeout=5) as response:
        result = {{'status':response.status, 'body':json.load(response)}}
except HTTPError as error:
    result = {{'status':error.code}}
print(json.dumps(result))
"""
    result = in_client(code)
    if result["status"] != expected:
        raise RuntimeError(f"Сервис {url}: ожидался HTTP {expected}, получено {result}")
    return result


def create_cluster() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    storage = WORK / "storage"
    storage.mkdir(exist_ok=True)
    config = {
        "kind": "Cluster",
        "apiVersion": "kind.x-k8s.io/v1alpha4",
        "nodes": [
            {
                "role": "control-plane",
                "extraMounts": [
                    {"hostPath": storage.as_posix(), "containerPath": "/var/local/mlops-my"}
                ],
            }
        ],
    }
    write_json(WORK / "cluster.json", config)
    clusters = run(["kind", "get", "clusters"], capture=True).splitlines()
    if "mlops-lab" not in clusters:
        run(
            [
                "kind",
                "create",
                "cluster",
                "--name",
                "mlops-lab",
                "--config",
                str(WORK / "cluster.json"),
                "--kubeconfig",
                str(KUBECONFIG),
            ]
        )
    else:
        run(
            ["kind", "export", "kubeconfig", "--name", "mlops-lab", "--kubeconfig", str(KUBECONFIG)]
        )
    mounts = json.loads(
        run(
            ["docker", "inspect", "--format", "{{json .Mounts}}", "mlops-lab-control-plane"],
            capture=True,
        )
    )
    if not any(mount.get("Destination") == "/var/local/mlops-my" for mount in mounts):
        raise RuntimeError(
            "Кластер mlops-lab создан без постоянного host mount. "
            "Сохраните его данные и пересоздайте кластер через этот скрипт."
        )
    run(["docker", "exec", "mlops-lab-control-plane", "mkdir", "-p", "/var/local/mlops-my"])


def build_models() -> None:
    values = load_config(ROOT / "params.yaml")
    if values["dataset"]["n_features"] != 8:
        raise ValueError("Демонстрационные Kubernetes-запросы рассчитаны на 8 признаков")
    raw, prepared = WORK / "raw.csv", WORK / "prepared"
    generate(DatasetConfig(**values["dataset"]), raw)
    prepare(DatasetConfig(**values["dataset"]), raw, prepared)
    base = TrainConfig(**values["train"])
    variants = {"v1": replace(base, epochs=4, hidden_size=8, learning_rate=0.001), "v2": base}
    for version, config in variants.items():
        target = WORK / "models" / version
        train_model(config, prepared, target / "train", experiment="synthetic-kind", name=version)
        exported = export_model(target / "train/model.pt", prepared, target, version=version)
        image_dir = target / "image"
        image_dir.mkdir(exist_ok=True)
        for name in ("model.onnx", "model.json"):
            shutil.copyfile(Path(exported["model_path"]).parent / name, image_dir / name)
    run(["docker", "build", "-f", "Dockerfile.inference", "-t", "mlops-my-inference:local", "."])
    for version in variants:
        run(
            [
                "docker",
                "build",
                "-f",
                str(ROOT / "k8s/Dockerfile.model"),
                "-t",
                f"mlops-my-model:{version}",
                str(WORK / "models" / version / "image"),
            ]
        )
    run(
        [
            "kind",
            "load",
            "docker-image",
            "mlops-my-inference:local",
            "mlops-my-model:v1",
            "mlops-my-model:v2",
            "--name",
            "mlops-lab",
        ]
    )


def deploy_and_rollout() -> dict:
    kubectl("apply", "-f", "k8s/inference.yaml")
    kubectl("-n", "mlops-my", "rollout", "status", "deployment/classifier", "--timeout=180s")
    # Стабильный клиент обращается к ClusterIP, а не к одному проброшенному Pod.
    kubectl("-n", "mlops-my", "delete", "pod", "mlops-client", "--ignore-not-found")
    kubectl(
        "-n",
        "mlops-my",
        "run",
        "mlops-client",
        "--image=mlops-my-model:v1",
        "--image-pull-policy=Never",
        "--restart=Never",
        "--command",
        "--",
        "python",
        "-c",
        "import time; time.sleep(36000)",
    )
    kubectl("-n", "mlops-my", "wait", "pod/mlops-client", "--for=condition=Ready", "--timeout=90s")
    initial = check_service("http://classifier/predict")
    pod = kubectl(
        "-n",
        "mlops-my",
        "get",
        "pod",
        "-l",
        "app=classifier",
        "-o",
        "jsonpath={.items[0].metadata.name}",
        capture=True,
    )
    kubectl("-n", "mlops-my", "delete", "pod", pod)
    kubectl("-n", "mlops-my", "scale", "deployment/classifier", "--replicas=5")
    kubectl("-n", "mlops-my", "rollout", "status", "deployment/classifier", "--timeout=180s")
    kubectl(
        "-n", "mlops-my", "set", "image", "deployment/classifier", "inference=mlops-my-model:v2"
    )
    kubectl("-n", "mlops-my", "rollout", "status", "deployment/classifier", "--timeout=180s")
    updated = check_service("http://classifier/predict")
    version = in_client(
        "import json; from urllib.request import urlopen; "
        "print(json.dumps(json.load(urlopen('http://classifier/health'))))"
    )
    if version["model_version"] != "v2":
        raise RuntimeError("После rollout сервис не использует v2")
    kubectl("-n", "mlops-my", "rollout", "undo", "deployment/classifier")
    kubectl("-n", "mlops-my", "rollout", "status", "deployment/classifier", "--timeout=180s")
    rollback = in_client(
        "import json; from urllib.request import urlopen; "
        "print(json.dumps(json.load(urlopen('http://classifier/health'))))"
    )
    if rollback["model_version"] != "v1":
        raise RuntimeError("После rollback сервис не использует v1")
    return {
        "initial": initial,
        "updated": updated,
        "v2_health": version,
        "rollback_health": rollback,
        "replicas": 5,
    }


def configured_deployment() -> dict:
    kubectl("apply", "-f", "k8s/config.yaml")
    key = secrets.token_urlsafe(32)
    secret = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": "classifier-api", "namespace": "mlops-config"},
        "type": "Opaque",
        "stringData": {"key": key},
    }
    kubectl("apply", "-f", "-", stdin=json.dumps(secret))
    kubectl("apply", "-f", "k8s/configured-inference.yaml")
    kubectl("-n", "mlops-config", "rollout", "restart", "deployment/classifier")
    kubectl("-n", "mlops-config", "rollout", "status", "deployment/classifier", "--timeout=180s")
    url = "http://classifier.mlops-config/predict"
    unauthorized = check_service(url, expected=401)
    authorized = check_service(url, key=key)
    before = kubectl(
        "-n",
        "mlops-config",
        "exec",
        "deployment/classifier",
        "--",
        "python",
        "-c",
        "from pathlib import Path; from mlops_my.bundle import resolve_model_path,digest; "
        "print(digest(resolve_model_path(Path('/models/current.json'))))",
        capture=True,
    ).split()[0]
    pod = kubectl(
        "-n",
        "mlops-config",
        "get",
        "pod",
        "-l",
        "app=classifier-config",
        "-o",
        "jsonpath={.items[0].metadata.name}",
        capture=True,
    )
    kubectl("-n", "mlops-config", "delete", "pod", pod)
    kubectl("-n", "mlops-config", "rollout", "status", "deployment/classifier", "--timeout=180s")
    after = kubectl(
        "-n",
        "mlops-config",
        "exec",
        "deployment/classifier",
        "--",
        "python",
        "-c",
        "from pathlib import Path; from mlops_my.bundle import resolve_model_path,digest; "
        "print(digest(resolve_model_path(Path('/models/current.json'))))",
        capture=True,
    ).split()[0]
    if before != after:
        raise RuntimeError("После замены Pod изменился файл модели")
    check_service(url, key=key)
    return {
        "without_key": unauthorized["status"],
        "with_key": authorized["status"],
        "persistent_sha256_before": before,
        "persistent_sha256_after": after,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-build", action="store_true", help="Использовать уже загруженные образы"
    )
    args = parser.parse_args()
    for executable in ("git", "docker", "kind", "kubectl"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Установите {executable} и добавьте его в PATH")
    run(["docker", "info"], capture=True)
    create_cluster()
    if not args.skip_build:
        build_models()
    result = {"rollout": deploy_and_rollout(), "configured": configured_deployment()}
    write_json(WORK / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
