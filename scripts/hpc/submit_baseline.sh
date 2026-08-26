#!/bin/bash
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --job-name=trident-baseline
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err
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

# ── single-task disease-only baseline (3 seeds) ──────────────────────────────
# w_imp=0, w_q=0: same backbone/arch/optimizer/schedule as the multi-task model,
# but the impetig and quality heads receive no gradient. Isolates whether
# multi-task training costs disease-classification accuracy (Reviewer bXGs +
# Qcyi both asked for this; Table 1 currently has no in-pipeline single-task row).
echo "=== Single-task disease-only baseline training ==="
python scripts/hpc/train_hpc.py \
    --arch single \
    --seeds 42 1 2 \
    --epochs 80 \
    --patience 20 \
    --w_imp 0.0 \
    --w_q 0.0 \
    --out_dir results/hpc_baseline

echo "=== Done. Results in results/hpc_baseline ==="
