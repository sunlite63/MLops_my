"""Неизменяемые версии ONNX; единственная точка переключения — current.json."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_model_path(path: Path) -> Path:
    if path.is_dir():
        path = path / "current.json"
    elif path.name == "model.onnx" and (path.parent / "current.json").exists():
        # Поддержка прежнего CLI-пути; указатель имеет приоритет над старыми файлами.
        path = path.parent / "current.json"
    if path.name != "current.json":
        return path
    pointer = json.loads(path.read_text(encoding="utf-8"))
    release = pointer.get("release", "")
    if pointer.get("schema_version") != 1 or not re.fullmatch(r"[0-9a-f]{64}", release):
        raise ValueError("Неверный указатель версии модели")
    directory = path.parent / "releases" / release
    model, metadata = directory / "model.onnx", directory / "model.json"
    expected = hashlib.sha256((digest(model) + digest(metadata)).encode()).hexdigest()
    if release != expected:
        raise ValueError("Повреждена неизменяемая версия модели")
    return model


def publish_bundle(source: Path, destination: Path) -> Path:
    metadata = json.loads((source / "model.json").read_text(encoding="utf-8"))
    model_hash = digest(source / "model.onnx")
    if model_hash != metadata.get("onnx_sha256"):
        raise ValueError("Публикация отклонена: модель и metadata не совпадают")
    metadata_hash = digest(source / "model.json")
    destination.mkdir(parents=True, exist_ok=True)
    destination.chmod(0o755)
    releases = destination / "releases"
    releases.mkdir(exist_ok=True)
    releases.chmod(0o755)
    stage = Path(mkdtemp(prefix=".stage-", dir=releases))
    temporary = destination / (".current-" + uuid4().hex + ".tmp")
    try:
        for name in ("model.onnx", "model.json"):
            shutil.copyfile(source / name, stage / name)
            (stage / name).chmod(0o644)
        # Проверяем именно копии: источник мог измениться после исходной проверки.
        copied_model_hash = digest(stage / "model.onnx")
        copied_metadata_hash = digest(stage / "model.json")
        copied_metadata = json.loads((stage / "model.json").read_text(encoding="utf-8"))
        if (
            copied_model_hash != model_hash
            or copied_metadata_hash != metadata_hash
            or copied_metadata.get("onnx_sha256") != copied_model_hash
        ):
            raise ValueError("Публикация отклонена: источник изменился во время копирования")
        release = hashlib.sha256((copied_model_hash + copied_metadata_hash).encode()).hexdigest()
        target = releases / release
        stage.chmod(0o755)
        if target.exists():
            for name in ("model.onnx", "model.json"):
                if digest(target / name) != digest(stage / name):
                    raise ValueError("Существующая версия повреждена")
        else:
            try:
                stage.replace(target)
            except OSError:
                # Другой издатель мог одновременно опубликовать ту же версию.
                if not target.is_dir() or any(
                    digest(target / name) != digest(stage / name)
                    for name in ("model.onnx", "model.json")
                ):
                    raise
        pointer = {"schema_version": 1, "release": release}
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(pointer, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(0o644)
        # До этой операции старая версия полностью доступна читателям.
        temporary.replace(destination / "current.json")
        return target / "model.onnx"
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        temporary.unlink(missing_ok=True)
