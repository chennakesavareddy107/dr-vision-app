#!/usr/bin/env bash
# DR Vision Startup Script for Linux / macOS / WSL
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "====================================================================="
echo "               DR VISION - CLINICAL RESEARCH WEB APP"
echo "          Hybrid ConvNeXt V2 + Swin Transformer Classifier"
echo "====================================================================="

if ! command -v python3 &> /dev/null; then
    if ! command -v python &> /dev/null; then
        echo "[ERROR] Python is not installed or not in PATH."
        exit 1
    else
        PY_CMD=python
    fi
else
    PY_CMD=python3
fi

echo "[1/3] Using Python: $($PY_CMD --version)"

if [ ! -f "checkpoints/best_hybrid_model.pth" ]; then
    echo "[ERROR] Missing checkpoint: checkpoints/best_hybrid_model.pth"
    exit 1
fi
echo "[2/3] Checkpoint found: checkpoints/best_hybrid_model.pth"

echo "[3/3] Starting server on http://127.0.0.1:8000..."
echo "Open your browser at: http://127.0.0.1:8000"
$PY_CMD -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
