"""Исходная MLP с Dropout; веса и стандартизация сохраняются вместе."""

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from mlops_my.utils import positive_integer


class DenseBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        positive_integer(input_dim, "input_dim")
        positive_integer(output_dim, "output_dim")
        if not 0 <= dropout < 1:
            raise ValueError("dropout должен лежать в [0, 1)")
        self.fc = nn.Linear(input_dim, output_dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, features: Tensor) -> Tensor:  # ty: ignore[invalid-mutable-override]
        return self.dropout(self.activation(self.fc(features)))


class SimpleClassifier(nn.Module):
    def __init__(
        self, input_features: int, hidden_size: int = 32, num_classes: int = 2, dropout: float = 0.1
    ) -> None:
        super().__init__()
        positive_integer(num_classes, "num_classes")
        self.hidden = DenseBlock(input_features, hidden_size, dropout)
        self.output = nn.Linear(hidden_size, num_classes)

    def forward(self, features: Tensor) -> Tensor:  # ty: ignore[invalid-mutable-override]
        return self.output(self.hidden(features))


class Predictor(nn.Module):
    mean: Tensor
    scale: Tensor

    def __init__(self, model: nn.Module, mean: Tensor, scale: Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", mean.float())
        self.register_buffer("scale", scale.float())

    def forward(self, features: Tensor) -> Tensor:  # ty: ignore[invalid-mutable-override]
        return self.model((features - self.mean) / self.scale)


def save_checkpoint(path: Path, predictor: Predictor, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": predictor.state_dict(), "metadata": metadata}, path)


def load_checkpoint(path: Path) -> tuple[Predictor, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    metadata = checkpoint["metadata"]
    config = metadata["train_config"]
    n_features = metadata["n_features"]
    predictor = Predictor(
        SimpleClassifier(n_features, config["hidden_size"], dropout=config["dropout"]),
        torch.zeros(n_features),
        torch.ones(n_features),
    )
    predictor.load_state_dict(checkpoint["state_dict"])
    return predictor.eval(), metadata
