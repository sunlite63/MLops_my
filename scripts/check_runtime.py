"""Запускать Python-интерпретатором окружения serve для проверки его изоляции."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from mlops_my.bundle import resolve_model_path
from mlops_my.runtime import create_session, load_metadata, predict_logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/export/current.json"))
    args = parser.parse_args()
    forbidden = [
        name
        for name in ("torch", "mlflow", "sklearn", "matplotlib", "onnx")
        if importlib.util.find_spec(name) is not None
    ]
    if forbidden:
        raise RuntimeError(f"Это не изолированное окружение serve: найдены {forbidden}")
    model = resolve_model_path(args.model)
    metadata = load_metadata(model, model.with_suffix(".json"))
    logits = predict_logits(
        create_session(model), np.ones((1, metadata["n_features"]), dtype=np.float32)
    )
    print(
        json.dumps(
            {
                "forbidden_packages_present": forbidden,
                "class_id": int(logits.argmax(1)[0]),
                "onnx_only": True,
            }
        )
    )


if __name__ == "__main__":
    main()
