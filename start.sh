#!/bin/bash

# Exit script if any command fails
set -e

echo "=========================================="
echo "    AI Image Generation API Setup"
echo "=========================================="

echo "[1/4] Setting up Python Virtual Environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate

echo "[2/4] Installing PyTorch with NVIDIA Support..."
echo "      (Warning: This is a ~2.5GB download. Please let it finish!)"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "[3/4] Installing API framework and Diffusers..."
pip install -r requirements.txt

echo ""
echo "[4/4] Starting the Server!"
echo "      (Warning: The first time this runs, it will download the 4GB AI Model.)"
echo "=========================================="
uvicorn main:app --host 0.0.0.0 --port 8000
