"""Отдельная оценка выбранной модели на test; не используется для её выбора."""

import argparse
import json
from pathlib import Path

import numpy as np

from mlops_my.bundle import resolve_model_path
from mlops_my.integrity import require_lineage, validate_prepared
from mlops_my.runtime import create_session, load_metadata, predict_logits
from mlops_my.utils import write_json


def evaluate_model(model: Path, prepared: Path, output: Path) -> dict:
    model = resolve_model_path(model)
    metadata = load_metadata(model, model.with_suffix(".json"))
    data_meta = validate_prepared(prepared)
    require_lineage(metadata, data_meta)
    with np.load(prepared / "splits.npz", allow_pickle=False) as data:
        features, labels = data["test_x"], data["test_y"]
    logits = predict_logits(create_session(model), features).astype(np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    result = {
        "test_accuracy": float(np.mean(logits.argmax(1) == labels)),
        "test_loss": float(-log_probs[np.arange(len(labels)), labels].mean()),
        "test_samples": len(labels),
        "run_id": metadata["run_id"],
        "training_id": metadata.get("training_id"),
        "model_sha256": metadata["onnx_sha256"],
    }
    write_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/export/current.json"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation.json"))
    args = parser.parse_args()
    print(json.dumps(evaluate_model(args.model, args.prepared, args.output), indent=2))


if __name__ == "__main__":
    main()
