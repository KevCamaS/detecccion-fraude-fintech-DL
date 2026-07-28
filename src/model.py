from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


@dataclass
class StandardScalerLite:
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "StandardScalerLite":
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ == 0] = 1
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise ValueError("Scaler is not fitted.")
        return (x - self.mean_) / self.std_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


class NumpyMLPClassifier:
    """Small deep neural network for binary fraud classification."""

    def __init__(
        self,
        input_dim: int,
        hidden_layers: tuple[int, int] = (32, 16),
        learning_rate: float = 0.015,
        epochs: int = 900,
        l2: float = 0.0008,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.weights: dict[str, np.ndarray] = {}
        self.history: list[float] = []
        self._init_weights()

    def _init_weights(self) -> None:
        rng = np.random.default_rng(self.seed)
        h1, h2 = self.hidden_layers
        self.weights["w1"] = rng.normal(0, np.sqrt(2 / self.input_dim), (self.input_dim, h1))
        self.weights["b1"] = np.zeros((1, h1))
        self.weights["w2"] = rng.normal(0, np.sqrt(2 / h1), (h1, h2))
        self.weights["b2"] = np.zeros((1, h2))
        self.weights["w3"] = rng.normal(0, np.sqrt(1 / h2), (h2, 1))
        self.weights["b3"] = np.zeros((1, 1))

    def _forward(self, x: np.ndarray) -> dict[str, np.ndarray]:
        z1 = x @ self.weights["w1"] + self.weights["b1"]
        a1 = relu(z1)
        z2 = a1 @ self.weights["w2"] + self.weights["b2"]
        a2 = relu(z2)
        z3 = a2 @ self.weights["w3"] + self.weights["b3"]
        a3 = sigmoid(z3)
        return {"z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3, "a3": a3}

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NumpyMLPClassifier":
        y = y.reshape(-1, 1).astype(float)
        n = x.shape[0]
        positive_weight = float(np.sqrt((len(y) - y.sum()) / max(y.sum(), 1)))

        for _ in range(self.epochs):
            cache = self._forward(x)
            y_hat = np.clip(cache["a3"], 1e-7, 1 - 1e-7)

            weights_per_sample = np.where(y == 1, positive_weight, 1.0)
            loss = -np.mean(weights_per_sample * (y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)))
            loss += self.l2 * (
                np.sum(self.weights["w1"] ** 2)
                + np.sum(self.weights["w2"] ** 2)
                + np.sum(self.weights["w3"] ** 2)
            )
            self.history.append(float(loss))

            dz3 = weights_per_sample * (y_hat - y) / n
            dw3 = cache["a2"].T @ dz3 + self.l2 * self.weights["w3"]
            db3 = np.sum(dz3, axis=0, keepdims=True)

            da2 = dz3 @ self.weights["w3"].T
            dz2 = da2 * relu_grad(cache["z2"])
            dw2 = cache["a1"].T @ dz2 + self.l2 * self.weights["w2"]
            db2 = np.sum(dz2, axis=0, keepdims=True)

            da1 = dz2 @ self.weights["w2"].T
            dz1 = da1 * relu_grad(cache["z1"])
            dw1 = x.T @ dz1 + self.l2 * self.weights["w1"]
            db1 = np.sum(dz1, axis=0, keepdims=True)

            self.weights["w3"] -= self.learning_rate * dw3
            self.weights["b3"] -= self.learning_rate * db3
            self.weights["w2"] -= self.learning_rate * dw2
            self.weights["b2"] -= self.learning_rate * db2
            self.weights["w1"] -= self.learning_rate * dw1
            self.weights["b1"] -= self.learning_rate * db1

        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self._forward(x)["a3"].ravel()

    def predict(self, x: np.ndarray, threshold: float = 0.50) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(int)


def save_model(path: str | Path, model: NumpyMLPClassifier, scaler: StandardScalerLite, threshold: float, feature_columns: list[str]) -> None:
    payload = {
        "model": model,
        "scaler": scaler,
        "threshold": threshold,
        "feature_columns": feature_columns,
    }
    with Path(path).open("wb") as f:
        pickle.dump(payload, f)


def load_model(path: str | Path) -> dict:
    with Path(path).open("rb") as f:
        return pickle.load(f)

