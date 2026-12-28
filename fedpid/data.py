import numpy as np
from dataclasses import dataclass


@dataclass
class FederatedData:
    client_x: list[np.ndarray]
    client_y: list[np.ndarray]
    client_sizes: np.ndarray
    client_speeds: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    n_classes: int
    n_features: int


def make_synthetic_data(
    seed: int = 42,
    n_features: int = 8,
    n_classes: int = 5,
    n_val: int = 1600,
    n_test: int = 1200,
    class_sep: float = 1.9,
) -> FederatedData:
    """Create a small non-IID federated classification task.

    Five clients repeatedly cover classes 0/1 (redundant information), four
    clients specialize in classes 3/4/2 (unique information), and one client
    carries a broad mixture. Redundant clients are intentionally larger, which
    makes sample-size weighted aggregation over-weight repeated information.
    """
    rng = np.random.default_rng(seed)

    # Orthonormal class centers keep the synthetic task well-conditioned.
    q, _ = np.linalg.qr(rng.normal(size=(n_features, n_classes)))
    centers = (q * class_sep).T

    def sample_from_labels(labels: np.ndarray, noise: float = 0.85) -> np.ndarray:
        return centers[labels] + rng.normal(0.0, noise, size=(len(labels), n_features))

    def balanced_set(total: int) -> tuple[np.ndarray, np.ndarray]:
        labels = np.arange(total) % n_classes
        rng.shuffle(labels)
        return sample_from_labels(labels), labels

    val_x, val_y = balanced_set(n_val)
    test_x, test_y = balanced_set(n_test)

    label_mixes = np.array(
        [
            [0.55, 0.45, 0.00, 0.00, 0.00],
            [0.45, 0.55, 0.00, 0.00, 0.00],
            [0.60, 0.40, 0.00, 0.00, 0.00],
            [0.40, 0.60, 0.00, 0.00, 0.00],
            [0.50, 0.50, 0.00, 0.00, 0.00],
            [0.00, 0.00, 0.08, 0.92, 0.00],
            [0.00, 0.00, 0.05, 0.00, 0.95],
            [0.00, 0.00, 0.00, 0.95, 0.05],
            [0.00, 0.00, 0.95, 0.00, 0.05],
            [0.20, 0.20, 0.20, 0.20, 0.20],
        ],
        dtype=float,
    )
    client_sizes = np.array([140, 120, 100, 120, 110, 60, 60, 50, 50, 100])
    client_speeds = np.array([0.65, 0.75, 0.80, 0.70, 0.85, 1.45, 1.55, 1.60, 1.50, 1.20])

    client_x: list[np.ndarray] = []
    client_y: list[np.ndarray] = []
    for mix, size in zip(label_mixes, client_sizes):
        labels = rng.choice(n_classes, size=int(size), p=mix / mix.sum())
        # Guarantee that every active class in the mixture appears at least once.
        for c in np.flatnonzero(mix > 0.04):
            if not np.any(labels == c):
                labels[rng.integers(0, size)] = c
        x = sample_from_labels(labels)
        order = rng.permutation(size)
        client_x.append(x[order])
        client_y.append(labels[order])

    return FederatedData(
        client_x=client_x,
        client_y=client_y,
        client_sizes=client_sizes.copy(),
        client_speeds=client_speeds.copy(),
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
        n_classes=n_classes,
        n_features=n_features,
    )
