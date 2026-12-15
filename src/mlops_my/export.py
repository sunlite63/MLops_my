"""Экспорт вместе со стандартизацией и проверкой совпадения PyTorch / ONNX."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from mlops_my.bundle import publish_bundle
from mlops_my.integrity import require_lineage, validate_prepared
from mlops_my.model import load_checkpoint
from mlops_my.runtime import create_session, predict_logits
from mlops_my.utils import file_hash, write_json


def export_model(checkpoint: Path, prepared: Path, output: Path, *, version: str = "local") -> dict:
    torch.set_num_threads(1)
    predictor, metadata = load_checkpoint(checkpoint)
    require_lineage(metadata, validate_prepared(prepared))
    with np.load(prepared / "splits.npz", allow_pickle=False) as data:
        features = torch.from_numpy(data["val_x"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        return _export(predictor, metadata, features, Path(directory), output, version)


def _export(
    predictor, metadata: dict, features: torch.Tensor, stage: Path, output: Path, version: str
) -> dict:
    path = stage / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            predictor,
            (features[:2],),
            str(path),
            dynamo=False,
            opset_version=17,
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        )
        session = create_session(path)
        errors = {}
        for size in sorted({1, min(4, len(features)), len(features)}):
            batch = features[:size]
            expected = predictor(batch).numpy()
            actual = predict_logits(session, batch.numpy())
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
            errors[str(size)] = float(np.max(np.abs(actual - expected)))
    result = metadata | {
        "model_version": version,
        "onnx_sha256": file_hash(path),
        "parity_max_abs_error": errors,
    }
    write_json(stage / "model.json", result)
    active = publish_bundle(stage, output)
    return result | {
        "model_path": str(active.resolve()),
        "pointer_path": str((output / "current.json").resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/train/model.pt"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/export"))
    parser.add_argument("--version", default="local")
    args = parser.parse_args()
    print(
        json.dumps(
            export_model(args.checkpoint, args.prepared, args.output, version=args.version),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
