"""Обучение с выбором эпохи по validation; test здесь не используется."""

from collections.abc import Callable
from copy import deepcopy
from math import isfinite

import torch
from torch import Tensor, nn

from mlops_my.config import positive_integer
from mlops_my.data import Loader


class Trainer:
    def __init__(self, model: nn.Module, lr: float = 0.01) -> None:
        if not isfinite(lr) or lr <= 0:
            raise ValueError("lr должен быть конечным и положительным")
        self.model = model
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.best_epoch = 0
        self.best_metrics: dict[str, float] = {}

    def _step(self, features: Tensor, labels: Tensor) -> float:
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.criterion(self.model(features), labels)
        if not torch.isfinite(loss):
            raise ValueError("Получено неконечное значение loss")
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    @torch.no_grad()
    def evaluate(self, loader: Loader) -> dict[str, float]:
        self.model.eval()
        total_loss, correct, count = 0.0, 0, 0
        for features, labels in loader:
            logits = self.model(features)
            total_loss += float(self.criterion(logits, labels).item()) * len(labels)
            correct += int((logits.argmax(1) == labels).sum().item())
            count += len(labels)
        if not count:
            raise ValueError("Пустая выборка для оценки")
        return {"loss": total_loss / count, "accuracy": correct / count}

    def fit(
        self,
        train_loader: Loader,
        validation_loader: Loader,
        epochs: int = 1,
        callback: Callable[[dict[str, float], int], None] | None = None,
    ) -> list[dict[str, float]]:
        positive_integer(epochs, "epochs")
        history = []
        best_state = None
        best_score = (-1.0, float("-inf"))
        for epoch in range(1, epochs + 1):
            self.model.train()
            count = 0
            for features, labels in train_loader:
                self._step(features, labels)
                count += len(labels)
            if not count:
                raise ValueError("Пустая обучающая выборка")
            train = self.evaluate(train_loader)
            val = self.evaluate(validation_loader)
            metrics = {
                "train_loss": train["loss"],
                "train_accuracy": train["accuracy"],
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
            }
            history.append(metrics)
            score = (val["accuracy"], -val["loss"])
            if score > best_score:
                best_score = score
                best_state = deepcopy(self.model.state_dict())
                self.best_epoch = epoch
                self.best_metrics = metrics.copy()
            if callback:
                callback(metrics, epoch)
        if best_state is None:
            raise RuntimeError("Не удалось выбрать модель")
        self.model.load_state_dict(best_state)
        self.model.eval()
        return history

    def overfit_batch(self, batch: tuple[Tensor, Tensor], steps: int = 200) -> float:
        positive_integer(steps, "steps")
        self.model.train()
        loss = float("inf")
        for _ in range(steps):
            loss = self._step(*batch)
        return loss
