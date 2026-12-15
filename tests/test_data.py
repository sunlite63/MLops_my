from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import example, given, settings
from hypothesis import strategies as st

from mlops_my.config import DatasetConfig
from mlops_my.data import Standardizer, build_loader, generate, prepare, read_csv
from mlops_my.utils import file_hash, read_json


@pytest.mark.integration
def test_csv_is_deterministic_and_labels_follow_rule(tmp_path: Path) -> None:
    config = DatasetConfig(n_samples=200)
    state = torch.random.get_rng_state().clone()
    generate(config, tmp_path / "a.csv")
    generate(config, tmp_path / "b.csv")
    assert file_hash(tmp_path / "a.csv") == file_hash(tmp_path / "b.csv")
    x, y = read_csv(tmp_path / "a.csv", config.n_features)
    np.testing.assert_array_equal(y, (x.sum(1) > 0).astype(np.int64))
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.integration
def test_splits_are_disjoint_and_scaler_uses_train_only(prepared: Path) -> None:
    metadata = read_json(prepared / "metadata.json")
    splits = metadata["indices"]
    train, val, test = map(set, (splits["train"], splits["val"], splits["test"]))
    assert len(train) == 120 and len(val) == len(test) == 40
    assert not train & val and not train & test and not val & test
    assert train | val | test == set(range(200))
    with np.load(prepared / "splits.npz") as data:
        expected = Standardizer.fit(torch.from_numpy(data["train_x"]))
        torch.testing.assert_close(expected.mean, torch.from_numpy(data["mean"]))
        torch.testing.assert_close(expected.scale, torch.from_numpy(data["scale"]))
        assert not np.allclose(data["mean"], data["test_x"].mean(0))
        for split in ("train", "val", "test"):
            assert set(data[f"{split}_y"].tolist()) == {0, 1}


@pytest.mark.integration
def test_preparation_is_reproducible(prepared: Path) -> None:
    old_meta = read_json(prepared / "metadata.json")
    old_hash = file_hash(prepared / "splits.npz")
    prepare(DatasetConfig(n_samples=200), prepared.parent / "raw.csv", prepared)
    assert old_hash == file_hash(prepared / "splits.npz")
    assert old_meta == read_json(prepared / "metadata.json")


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        "wrong,label\n1,0\n",
        "feature_0,label\n",
        "feature_0,label\n1\n",
        "feature_0,label\nnan,0\n",
        "feature_0,label\n1,0.5\n",
        "feature_0,label\n1e100,1\n",
    ],
)
def test_reject_bad_csv(tmp_path: Path, body: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv(path, 1)


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@example(rows=[[0, -16, 0], [0, -16, 0], [0, -17, 0]])
@given(st.lists(st.lists(st.integers(-20, 20), min_size=3, max_size=3), min_size=2, max_size=20))
def test_standardization_centers_nonconstant_columns(rows: list[list[int]]) -> None:
    values = torch.tensor(rows, dtype=torch.float32)
    scaler = Standardizer.fit(values)
    normalized = scaler.transform(values)
    # При близких значениях ошибка среднего усиливается делением на малый scale.
    # Допуск следует точности float32 и масштабу данных, а не случайному фиксированному 1e-6.
    bound = 4 * torch.finfo(values.dtype).eps * (values.abs().amax(dim=0) / scaler.scale + 1)
    assert torch.all(normalized.mean(0).abs() <= bound)
    expected_scale = (values.max(0).values != values.min(0).values).float()
    torch.testing.assert_close(normalized.std(0, correction=0), expected_scale)


@pytest.mark.metamorphic
def test_standardization_is_invariant_to_offsets() -> None:
    x = torch.tensor([[1.0, 3.0, 1.0], [3.0, 5.0, 1.0], [5.0, 9.0, 1.0]])
    shifted = x + torch.tensor([10.0, -20.0, 2.0])
    torch.testing.assert_close(
        Standardizer.fit(x).transform(x), Standardizer.fit(shifted).transform(shifted)
    )


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(0, 3), (3,), (2, 0)])
def test_scaler_rejects_bad_shapes(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        Standardizer.fit(torch.zeros(shape))


@pytest.mark.unit
def test_scaler_rejects_nonfinite_and_mismatched_features() -> None:
    with pytest.raises(ValueError):
        Standardizer.fit(torch.tensor([[float("nan")]]))
    scaler = Standardizer.fit(torch.ones(3, 2))
    with pytest.raises(ValueError):
        scaler.transform(torch.ones(3, 4))
    with pytest.raises(ValueError):
        scaler.transform(torch.full((3, 2), float("inf")))


@pytest.mark.unit
def test_dataloader_retains_last_batch_and_seed() -> None:
    x, y = torch.arange(20).reshape(10, 2).float(), torch.arange(10) % 2
    first = build_loader(x, y, 4, shuffle=True, seed=7)
    repeated = build_loader(x, y, 4, shuffle=True, seed=7)
    assert [len(batch[0]) for batch in build_loader(x, y, 4)] == [4, 4, 2]
    torch.testing.assert_close(next(iter(first))[0], next(iter(repeated))[0])
    with pytest.raises(ValueError):
        build_loader(x, y[:-1], 4)
