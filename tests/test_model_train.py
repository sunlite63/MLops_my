from pathlib import Path

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.utils.data import DataLoader, TensorDataset

from mlops_my.data import build_loader
from mlops_my.model import DenseBlock, Predictor, SimpleClassifier, load_checkpoint, save_checkpoint
from mlops_my.trainer import Trainer


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(batch=st.integers(1, 32), inputs=st.integers(1, 32), hidden=st.integers(1, 32))
def test_shapes(batch: int, inputs: int, hidden: int) -> None:
    model = SimpleClassifier(inputs, hidden, dropout=0.2)
    result = model(torch.randn(batch, inputs))
    assert result.shape == (batch, 2)
    assert torch.isfinite(result).all()


@pytest.mark.unit
@pytest.mark.parametrize("dropout", [-0.1, 1.0, float("nan")])
def test_invalid_dropout(dropout: float) -> None:
    with pytest.raises(ValueError):
        DenseBlock(4, 8, dropout)


@pytest.mark.overfit
def test_weights_gradients_and_overfitting_one_batch() -> None:
    torch.manual_seed(17)
    x = torch.tensor([[2.0, 1.0], [1.0, 2.0], [-2.0, -1.0], [-1.0, -2.0]])
    y = torch.tensor([1, 1, 0, 0])
    model = SimpleClassifier(2, 8, dropout=0)
    original = next(model.parameters()).detach().clone()
    trainer = Trainer(model, lr=0.03)
    loss = trainer.overfit_batch((x, y), steps=100)
    assert loss < 0.01
    assert not torch.equal(original, next(model.parameters()))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert trainer.evaluate(build_loader(x, y, 4))["accuracy"] == 1.0


@pytest.mark.integration
def test_validation_selects_and_restores_best_epoch() -> None:
    torch.manual_seed(42)
    x, y = torch.randn(100, 4), torch.arange(100) % 2
    model = SimpleClassifier(4, 8, dropout=0)
    trainer = Trainer(model)
    loader = build_loader(x, y, 20)
    history = trainer.fit(loader, loader, epochs=5)
    best = max(range(5), key=lambda i: (history[i]["val_accuracy"], -history[i]["val_loss"]))
    assert trainer.best_epoch == best + 1
    current = trainer.evaluate(loader)
    assert current["accuracy"] == pytest.approx(history[best]["val_accuracy"])
    assert current["loss"] == pytest.approx(history[best]["val_loss"])
    assert not model.training


@pytest.mark.unit
def test_empty_loaders_and_invalid_lr() -> None:
    trainer = Trainer(SimpleClassifier(4))
    empty = DataLoader(TensorDataset(torch.empty(0, 4), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError):
        trainer.evaluate(empty)
    with pytest.raises(ValueError):
        trainer.fit(empty, empty)
    with pytest.raises(ValueError):
        Trainer(SimpleClassifier(4), lr=0)


@pytest.mark.integration
def test_checkpoint_preserves_scaling_predictions_and_metadata(tmp_path: Path) -> None:
    torch.manual_seed(42)
    predictor = Predictor(
        SimpleClassifier(4, 8, dropout=0), torch.ones(4), torch.full((4,), 2.0)
    ).eval()
    metadata = {
        "n_features": 4,
        "train_config": {"hidden_size": 8, "dropout": 0.0},
        "run_id": "test",
    }
    path = tmp_path / "model.pt"
    save_checkpoint(path, predictor, metadata)
    restored, restored_meta = load_checkpoint(path)
    x = torch.randn(3, 4)
    torch.testing.assert_close(predictor(x), restored(x), rtol=0, atol=0)
    assert restored_meta == metadata
