import numpy as np


class SoftmaxRegression:
    """Multinomial logistic regression implemented with NumPy."""

    def __init__(self, n_features: int, n_classes: int):
        self.w = np.zeros((n_classes, n_features), dtype=float)
        self.b = np.zeros(n_classes, dtype=float)

    def copy(self) -> "SoftmaxRegression":
        model = SoftmaxRegression(self.w.shape[1], self.w.shape[0])
        model.w = self.w.copy()
        model.b = self.b.copy()
        return model

    def logits(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w.T + self.b

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(x)
        z = z - z.max(axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)

    def per_sample_loss(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(x)
        chosen = proba[np.arange(len(y)), y]
        return -np.log(np.clip(chosen, 1e-12, 1.0))

    def loss_and_grad(self, x: np.ndarray, y: np.ndarray, l2: float = 1e-3):
        n = len(y)
        proba = self.predict_proba(x)
        one_hot = np.zeros_like(proba)
        one_hot[np.arange(n), y] = 1.0
        diff = (proba - one_hot) / n
        grad_w = diff.T @ x + l2 * self.w
        grad_b = diff.sum(axis=0)
        loss = -np.mean(np.log(np.clip(proba[np.arange(n), y], 1e-12, 1.0)))
        loss += 0.5 * l2 * np.sum(self.w * self.w)
        return float(loss), grad_w, grad_b

    def local_update(
        self,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int = 2,
        lr: float = 0.35,
        l2: float = 1e-3,
    ) -> "SoftmaxRegression":
        model = self.copy()
        for _ in range(epochs):
            _, grad_w, grad_b = model.loss_and_grad(x, y, l2=l2)
            model.w -= lr * grad_w
            model.b -= lr * grad_b
        return model


def aggregate_models(models: list[SoftmaxRegression], weights: np.ndarray) -> SoftmaxRegression:
    weights = np.asarray(weights, dtype=float)
    weights = weights / max(weights.sum(), 1e-12)
    out = models[0].copy()
    out.w = sum(weight * model.w for weight, model in zip(weights, models))
    out.b = sum(weight * model.b for weight, model in zip(weights, models))
    return out


def accuracy(model: SoftmaxRegression, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(model.predict(x) == y))
