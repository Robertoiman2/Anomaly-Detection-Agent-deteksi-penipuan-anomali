import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import TrainingConfig


def generate_data(
    n_normal: int = None,
    n_anomaly: int = None,
    anomaly_scale: float = None,
    input_dim: int = None,
    random_seed: int = None,
) -> tuple:
    """
    Generate synthetic normal and anomaly data.

    Returns:
        X_train: standardized normal training samples
        X_test:  mixed normal + anomaly samples
        y_test:  ground-truth labels (0=normal, 1=anomaly)
        scaler:  fitted StandardScaler
    """
    cfg = TrainingConfig
    n_normal = n_normal or cfg.n_normal
    n_anomaly = n_anomaly or cfg.n_anomaly
    anomaly_scale = anomaly_scale or cfg.anomaly_scale
    input_dim = input_dim or cfg.input_dim
    random_seed = random_seed or cfg.random_seed

    rng = np.random.default_rng(random_seed)

    # ---- Normal data: correlated multivariate Gaussian ----
    mean = np.zeros(input_dim)
    cov = np.eye(input_dim) * 0.5 + 0.3  # off-diagonal correlation
    X_normal = rng.multivariate_normal(mean, cov, size=n_normal)

    # ---- Anomaly data: shifted / scaled outliers ----
    anomaly_mean = np.ones(input_dim) * 2.0
    anomaly_cov = np.eye(input_dim) * anomaly_scale
    X_anomaly = rng.multivariate_normal(anomaly_mean, anomaly_cov, size=n_anomaly)

    # ---- Split normal into train / test ----
    split = int(n_normal * (1 - cfg.val_split))
    X_train_raw = X_normal[:split]
    X_test_normal = X_normal[split:]
    X_test_anomaly = X_anomaly

    # ---- Standardise ----
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test_normal_s = scaler.transform(X_test_normal)
    X_test_anomaly_s = scaler.transform(X_test_anomaly)

    # ---- Combine test set ----
    X_test = np.vstack([X_test_normal_s, X_test_anomaly_s])
    y_test = np.hstack(
        [np.zeros(len(X_test_normal_s)), np.ones(len(X_test_anomaly_s))]
    )

    # Shuffle test set
    idx = rng.permutation(len(X_test))
    X_test, y_test = X_test[idx], y_test[idx]

    return X_train, X_test, y_test, scaler


def generate_sample_input(
    n_samples: int = 10, input_dim: int = 10, random_seed: int = 42
) -> np.ndarray:
    """Generate a small batch of random samples for quick tests."""
    rng = np.random.default_rng(random_seed)
    return rng.normal(size=(n_samples, input_dim))
