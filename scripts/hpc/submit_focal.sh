#!/bin/bash
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --job-name=trident-focal
#SBATCH --output=logs/trident_focal_%j.out
#SBATCH --error=logs/trident_focal_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL

# ── environment ───────────────────────────────────────────────────────────────
module purge
module load python/3.11
module load cuda/12.2
module load cudnn/8.9.5.29
module load opencv/4.13.0

source $SCRATCH/trident_venv/bin/activate

export PYTHONHASHSEED=42
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

export HF_HOME=$SCRATCH/hf_cache
export HUGGINGFACE_HUB_VERBOSITY=warning
export HUGGINGFACE_HUB_OFFLINE=1

cd $SCRATCH/MICCAI

echo "Job $SLURM_JOB_ID  node $SLURMD_NODENAME  GPUs $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ── focal-loss training (3 seeds) ────────────────────────────────────────────
# focal_gamma=2.0, focal_alpha=0.75: focus on hard positives, downweight easy negatives
# imp_pw_boost=1.0: pos_weight from data alone (focal handles imbalance directly)
echo "=== Focal-loss impetiginization training ==="
python scripts/hpc/train_hpc.py \
    --arch single \
    --seeds 42 1 2 \
    --epochs 80 \
    --patience 20 \
    --focal_gamma 2.0 \
    --focal_alpha 0.75 \
    --imp_pw_boost 1.0 \
    --out_dir results/hpc_focal

echo "=== Done. Results in results/hpc_focal ==="
