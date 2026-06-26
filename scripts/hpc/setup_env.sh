#!/bin/bash
# Run this ONCE after first login to set up the Python environment.
# Takes ~10 minutes.
#
# Usage:
#   bash scripts/hpc/setup_env.sh

set -e

echo "=== Setting up TRIDENT environment on Alliance Canada ==="

module purge
module load python/3.11
module load cuda/12.2
module load cudnn/8.9.5.29
module load opencv/4.13.0

# Create venv in $SCRATCH (fast NVMe, not backed up — code stays in git)
VENV=$SCRATCH/trident_venv
if [ -d "$VENV" ]; then
    echo "venv already exists at $VENV, skipping creation."
else
    python -m venv $VENV
    echo "Created venv at $VENV"
fi

source $VENV/bin/activate

# Alliance Canada pre-built wheel index is fastest; fall back to PyPI if not available
pip install --upgrade pip --quiet

# PyTorch with CUDA 12.2
pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu121 \
    --quiet

# Remaining deps (no GPU needed for these)
pip install \
    timm \
    opencv-python-headless \
    scikit-image \
    Pillow \
    numpy \
    pandas \
    scikit-learn \
    scipy \
    matplotlib \
    onnx \
    onnxruntime \
    --quiet

echo ""
echo "=== Testing installation ==="
python -c "
import torch, timm, cv2
print('torch:', torch.__version__, '  CUDA available:', torch.cuda.is_available())
print('timm:', timm.__version__)
print('cv2:', cv2.__version__)
"

echo ""
echo "=== Setup complete. Add this to ~/.bashrc (optional): ==="
echo "alias act-trident='module load python/3.11 cuda/12.2 cudnn/8.9 && source \$SCRATCH/trident_venv/bin/activate'"
