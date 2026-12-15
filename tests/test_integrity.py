import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from mlops_my.config import TrainConfig
from mlops_my.integrity import validate_prepared
from mlops_my.train import train_model
from mlops_my.utils import read_json, write_json


@pytest.mark.integration
@pytest.mark.parametrize("field", ["train_x", "train_y", "val_y", "test_y", "mean", "scale"])
def test_changed_prepared_data_rejected_before_training(prepared: Path, field: str) -> None:
    with np.load(prepared / "splits.npz") as data:
        arrays = {key: data[key].copy() for key in data.files}
    arrays[field].flat[0] += 1
    np.savez_compressed(prepared / "splits.npz", **arrays)
    with patch("mlops_my.train.Trainer.fit") as fit:
        with pytest.raises(ValueError, match="целостность splits"):
            train_model(TrainConfig(epochs=1), prepared, prepared.parent / "out")
        fit.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("change", ["legacy", "indices", "sizes", "overlap"])
def test_invalid_metadata_rejected(prepared: Path, change: str) -> None:
    metadata = read_json(prepared / "metadata.json")
    if change == "legacy":
        del metadata["prepared_sha256"]
    elif change == "indices":
        metadata["indices"]["train"][0] = 9999
    elif change == "sizes":
        metadata["sizes"]["train"] = 1
    else:
        from mlops_my.utils import value_hash

        metadata["indices"]["train"][0] = metadata["indices"]["val"][0]
        metadata["split_sha256"] = value_hash(metadata["indices"])
    write_json(prepared / "metadata.json", metadata)
    with pytest.raises(ValueError):
        validate_prepared(prepared)


@pytest.mark.unit
def test_metadata_covers_npz(prepared: Path) -> None:
    metadata = validate_prepared(prepared)
    assert metadata["schema_version"] == 2
    assert len(metadata["prepared_sha256"]) == 64
    assert json.loads((prepared / "metadata.json").read_text())["sizes"]["test"] == 40
