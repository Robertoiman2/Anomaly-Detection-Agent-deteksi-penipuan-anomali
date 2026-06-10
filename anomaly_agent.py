"""
Anomaly Detection Agent
Detect anomalies / fraud using an autoencoder neural network (PyTorch).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
import os

from config import config, get_device
from detector import Autoencoder
from data_gen import generate_data
from visualizer import plot_loss, plot_reconstruction_error, plot_anomaly_scores


class AnomalyDetectionAgent:
    """
    Main agent: trains an autoencoder, evaluates, and predicts anomalies.
    """

    def __init__(self, cfg=config):
        self.cfg = cfg
        self.device = get_device()
        self.model = Autoencoder(
            input_dim=cfg.input_dim,
            encoding_dims=cfg.encoding_dims,
            latent_dim=cfg.latent_dim,
            activation=cfg.activation,
        ).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self.threshold = None
        self.history = []
        self.scaler = None

    # ----------------------------------------------------------------- #
    #  Train                                                             #
    # ----------------------------------------------------------------- #
    def train(self, X_train: np.ndarray, X_val: np.ndarray = None):
        """Train autoencoder on normal data. Returns loss history."""
        self.model.train()
        dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=self.cfg.batch_size, shuffle=True)

        for epoch in range(1, self.cfg.epochs + 1):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                recon = self.model(batch)
                loss = self.criterion(recon, batch)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item() * batch.size(0)

            avg_loss = epoch_loss / len(X_train)
            self.history.append(avg_loss)

            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch:3d}/{self.cfg.epochs}  Loss: {avg_loss:.6f}")

        return self.history

    # ----------------------------------------------------------------- #
    #  Evaluate                                                          #
    # ----------------------------------------------------------------- #
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Compute reconstruction errors and classification metrics."""
        self.model.eval()
        errors = self._reconstruction_errors(X_test)

        if self.threshold is None:
            self.threshold = np.percentile(errors, self.cfg.threshold_percentile)

        y_pred = (errors > self.threshold).astype(int)

        metrics = {
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, errors),
            "threshold": self.threshold,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        return metrics

    # ----------------------------------------------------------------- #
    #  Predict                                                           #
    # ----------------------------------------------------------------- #
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly predictions (1=anomaly) for input samples."""
        if self.threshold is None:
            raise ValueError("Model not fitted. Call train() or set threshold.")
        errors = self._reconstruction_errors(X)
        return (errors > self.threshold).astype(int)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return continuous anomaly scores (reconstruction error)."""
        return self._reconstruction_errors(X)

    # ----------------------------------------------------------------- #
    #  Internal                                                          #
    # ----------------------------------------------------------------- #
    def _reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        """Compute per-sample MSE reconstruction error."""
        tensors = torch.tensor(X, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            recon = self.model(tensors)
            errors = ((recon - tensors) ** 2).mean(dim=1).cpu().numpy()
        return errors

    # ----------------------------------------------------------------- #
    #  Full pipeline                                                     #
    # ----------------------------------------------------------------- #
    def run_pipeline(self) -> dict:
        """Generate data, train, evaluate, plot, save model."""
        print(f"Device: {self.device}")
        os.makedirs(self.cfg.plots_dir, exist_ok=True)

        # 1. Data
        X_train, X_test, y_test, self.scaler = generate_data(
            n_normal=self.cfg.n_normal,
            n_anomaly=self.cfg.n_anomaly,
            anomaly_scale=self.cfg.anomaly_scale,
            input_dim=self.cfg.input_dim,
            random_seed=self.cfg.random_seed,
        )
        n_anomalies = int(y_test.sum())
        print(f"Train: {len(X_train)} normal | Test: {len(X_test)} ({n_anomalies} anomalies)")

        # 2. Train
        print("\n=== Training ===")
        self.train(X_train)

        # 3. Evaluate
        print("\n=== Evaluation ===")
        metrics = self.evaluate(X_test, y_test)
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")

        # 4. Plots
        loss_path = plot_loss(self.history, f"{self.cfg.plots_dir}/loss_curve.png")
        print(f"\nPlots saved:")
        print(f"  {loss_path}")

        errors = self.anomaly_score(X_test)
        recon_path = plot_reconstruction_error(
            errors, y_test, self.threshold, f"{self.cfg.plots_dir}/reconstruction_error.png"
        )
        print(f"  {recon_path}")

        score_path = plot_anomaly_scores(
            errors, y_test, f"{self.cfg.plots_dir}/anomaly_scores.png"
        )
        print(f"  {score_path}")

        # 5. Save model
        torch.save(self.model.state_dict(), self.cfg.model_save_path)
        print(f"\nModel saved: {self.cfg.model_save_path}")

        return metrics


# ----------------------------------------------------------------- #
#  CLI entry                                                         #
# ----------------------------------------------------------------- #
if __name__ == "__main__":
    agent = AnomalyDetectionAgent()
    agent.run_pipeline()
