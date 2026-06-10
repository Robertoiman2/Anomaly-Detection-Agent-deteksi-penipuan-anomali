#!/usr/bin/env bash
set -euo pipefail

echo "=== Anomaly Detection Agent — Setup ==="

# Create virtual env if not exists
if [ ! -d ".venv" ]; then
    echo "[1/3] Creating Python virtual environment..."
    python3 -m venv .venv
fi

# Activate
source .venv/bin/activate

# Upgrade pip
echo "[2/3] Upgrading pip & installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "[3/3] Setup complete!"
echo ""
echo "Run demo:  python examples/demo.py"
echo "Run CLI:   python anomaly_agent.py"
