import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

sns.set_style("darkgrid")
sns.set_palette("viridis")


def plot_loss(history: list, save_path: str = "outputs/loss_curve.png") -> str:
    """Plot training and validation loss over epochs."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history, label="Training Loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Autoencoder Training Loss")
    ax.legend()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_reconstruction_error(
    errors: np.ndarray,
    labels: np.ndarray,
    threshold: float = None,
    save_path: str = "outputs/reconstruction_error.png",
) -> str:
    """Bar plot of per-sample reconstruction error with anomaly threshold."""
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = np.where(labels == 1, "red", "steelblue")
    ax.bar(range(len(errors)), errors, color=colors, alpha=0.7, width=0.8)
    if threshold is not None:
        ax.axhline(threshold, color="orange", linestyle="--", linewidth=2, label=f"Threshold ({threshold:.3f})")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Reconstruction Error (MSE)")
    ax.set_title("Per-Sample Reconstruction Error")
    ax.legend()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_anomaly_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    save_path: str = "outputs/anomaly_scores.png",
) -> str:
    """Histogram of anomaly scores split by true class."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        scores[labels == 0],
        bins=40,
        alpha=0.6,
        label="Normal",
        color="steelblue",
        density=True,
    )
    ax.hist(
        scores[labels == 1],
        bins=40,
        alpha=0.6,
        label="Anomaly",
        color="red",
        density=True,
    )
    ax.set_xlabel("Anomaly Score (Reconstruction Error)")
    ax.set_ylabel("Density")
    ax.set_title("Anomaly Score Distribution")
    ax.legend()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
