import torch
import os
from dotenv import load_dotenv

load_dotenv()


class TrainingConfig:
    """Hyperparameters and settings for anomaly detection training."""

    # Architecture
    input_dim: int = 10
    encoding_dims: list = [16, 8, 4]
    latent_dim: int = 2
    activation: str = "relu"

    # Training
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5

    # Data
    n_normal: int = 5000
    n_anomaly: int = 100
    anomaly_scale: float = 3.0
    random_seed: int = 42
    val_split: float = 0.2

    # Detection
    contamination: float = 0.01
    threshold_percentile: float = 95.0

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Paths
    model_save_path: str = "anomaly_detector.pth"
    plots_dir: str = "outputs"


def get_device() -> torch.device:
    """Get the compute device (GPU if available)."""
    device_str = TrainingConfig.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device_str = "cpu"
    return torch.device(device_str)


config = TrainingConfig()
