"""ONNX Runtime без PyTorch, MLflow, scikit-learn и YAML."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from mlops_my.bundle import resolve_model_path


def create_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(resolve_model_path(path)), sess_options=options, providers=["CPUExecutionProvider"]
    )


def predict_logits(session: ort.InferenceSession, features: np.ndarray) -> np.ndarray:
    expected = session.get_inputs()[0].shape[1]
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or not len(values) or values.shape[1] != expected:
        raise ValueError(f"Ожидается непустая матрица с {expected} признаками")
    if not np.isfinite(values).all() or np.max(np.abs(values)) > np.finfo(np.float32).max:
        raise ValueError("Признаки должны быть конечными числами float32")
    logits = session.run(["logits"], {"features": values.astype(np.float32)})[0]
    if not isinstance(logits, np.ndarray) or not np.isfinite(logits).all():
        raise ValueError("Модель вернула недопустимые логиты")
    return logits


def load_metadata(model: Path, metadata: Path) -> dict:
    values = json.loads(metadata.read_text(encoding="utf-8"))
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if values["onnx_sha256"] != digest:
        raise ValueError("ONNX и model.json относятся к разным версиям модели")
    return values
