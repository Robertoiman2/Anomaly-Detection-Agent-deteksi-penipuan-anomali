"""
Demo: train autoencoder on synthetic data, detect anomalies, plot results.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anomaly_agent import AnomalyDetectionAgent


def main():
    print("=" * 60)
    print("Anomaly Detection Agent — Demo")
    print("=" * 60)

    agent = AnomalyDetectionAgent()
    metrics = agent.run_pipeline()

    print("\n" + "=" * 60)
    print("Demo complete. Summary:")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
