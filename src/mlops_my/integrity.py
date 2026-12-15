"""Проверка подготовленных данных до обучения, регистрации и оценки."""

from pathlib import Path
from typing import Any

from mlops_my.utils import file_hash, read_json, value_hash

LINEAGE_KEYS = ("dataset_sha256", "split_sha256", "prepared_sha256", "n_features")


def validate_prepared(prepared: Path) -> dict[str, Any]:
    metadata = read_json(prepared / "metadata.json")
    if metadata.get("schema_version") != 2 or not metadata.get("prepared_sha256"):
        raise ValueError("Устаревший metadata.json: выполните заново data prepare или dvc repro")
    if file_hash(prepared / "splits.npz") != metadata["prepared_sha256"]:
        raise ValueError("Нарушена целостность splits.npz: SHA-256 не совпадает с metadata.json")
    indices = metadata.get("indices", {})
    if set(indices) != {"train", "val", "test"} or value_hash(indices) != metadata["split_sha256"]:
        raise ValueError("Нарушена целостность индексов разбиения")
    combined = []
    for name in ("train", "val", "test"):
        values = indices[name]
        if not values or len(values) != metadata["sizes"][name]:
            raise ValueError("Размеры выборок не совпадают с метаданными")
        combined.extend(values)
    if sorted(combined) != list(range(len(combined))):
        raise ValueError("Индексы разбиения пересекаются или содержат пропуски")
    return metadata


def require_lineage(model: dict, data: dict) -> None:
    if any(model.get(key) != data.get(key) or key not in model for key in LINEAGE_KEYS):
        raise ValueError("Модель и выборки относятся к разным данным или разбиениям")
