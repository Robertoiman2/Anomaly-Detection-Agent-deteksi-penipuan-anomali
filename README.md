# Anomaly Detection Agent 🕵️

Detect anomalies and fraud using a deep **autoencoder** neural network built with PyTorch. GPU-accelerated.

## How it works

An autoencoder learns to reconstruct "normal" data. When it encounters anomalous/fraudulent samples, the reconstruction error is high — that's your anomaly signal.

```
Normal data ──→ Autoencoder ──→ Low reconstruction error ✅
Anomaly data ──→ Autoencoder ──→ High reconstruction error 🚨
```

## Project structure

```
├── anomaly_agent.py   # Main agent: train / evaluate / predict
├── config.py          # Hyperparameters & device auto-detection
├── detector.py        # Autoencoder model (PyTorch nn.Module)
├── data_gen.py        # Synthetic normal + anomaly data generator
├── visualizer.py      # Loss curves, reconstruction error, score histograms
├── setup.sh           # One-command setup
├── requirements.txt   # Dependencies
├── examples/
│   └── demo.py        # End-to-end demo on synthetic data
└── outputs/           # Saved plots (created on run)
```

## Quick start

```bash
# 1. Setup
bash setup.sh

# 2. Run demo
source .venv/bin/activate
python examples/demo.py

# Or directly
python anomaly_agent.py
```

## Configuration

Edit `config.py` or override via `TrainingConfig` attributes:

| Parameter          | Default | Description                    |
|--------------------|---------|--------------------------------|
| input_dim          | 10      | Feature dimensionality         |
| encoding_dims      | [16,8,4]| Hidden layer sizes             |
| latent_dim         | 2       | Bottleneck dimension           |
| epochs             | 100     | Training epochs                |
| batch_size         | 32      | Mini-batch size                |
| learning_rate      | 1e-3    | Adam learning rate             |
| threshold_percentile | 95.0  | Percentile for anomaly threshold |

## Metrics

Auto-generated on evaluation:
- Precision, Recall, F1 Score
- ROC-AUC
- Confusion matrix
- Reconstruction error per sample (with threshold)

## Plots

Saved to `outputs/`:
1. **loss_curve.png** — Training loss over epochs
2. **reconstruction_error.png** — Per-sample error with threshold
3. **anomaly_scores.png** — Score distribution (normal vs anomaly)

## Requirements

- Python 3.8+
- PyTorch ≥ 2.0 (GPU optional — auto-detected)
- See `requirements.txt` for full list

## License

MIT
