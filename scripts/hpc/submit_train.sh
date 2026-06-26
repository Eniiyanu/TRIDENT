#!/bin/bash
#SBATCH --account=YOUR_ALLOCATION          # dedicated GPU allocation (priority access)
#SBATCH --gres=gpu:a100:1              # 1x A100 80 GB (Narval); change to v100l:1 for Graham
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00                # 16 h: covers 3-seed single + 1-seed dual with headroom
#SBATCH --job-name=trident-train
#SBATCH --output=logs/trident_%j.out
#SBATCH --error=logs/trident_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL

# ── environment ───────────────────────────────────────────────────────────────
module purge
module load python/3.11
module load cuda/12.2
module load cudnn/8.9.5.29
module load opencv/4.13.0

source $SCRATCH/trident_venv/bin/activate

# Reproducibility
export PYTHONHASHSEED=42
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

# Point timm/HuggingFace at the pre-downloaded cache (compute nodes have no internet)
export HF_HOME=$SCRATCH/hf_cache
export HUGGINGFACE_HUB_VERBOSITY=warning

cd $SCRATCH/MICCAI

echo "Job $SLURM_JOB_ID  node $SLURMD_NODENAME  GPUs $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ── multi-seed single-branch training (3 seeds) ───────────────────────────────
echo "=== Single-branch multi-seed training ==="
python scripts/hpc/train_hpc.py \
    --arch single \
    --seeds 42 1 2 \
    --epochs 60 \
    --patience 15 \
    --out_dir results/hpc_single

# ── dual-branch training (seed 42 only — journal version) ─────────────────────
echo "=== Dual-branch training (seed 42) ==="
python scripts/hpc/train_hpc.py \
    --arch dual \
    --seeds 42 \
    --epochs 60 \
    --patience 15 \
    --out_dir results/hpc_dual

echo "=== Done. Results in results/hpc_single and results/hpc_dual ==="
