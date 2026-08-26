#!/bin/bash
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --job-name=trident-blur-diag
#SBATCH --output=logs/blur_diagnostic_%j.out
#SBATCH --error=logs/blur_diagnostic_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL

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
export HUGGINGFACE_HUB_OFFLINE=1

cd $SCRATCH/MICCAI

echo "=== TRIDENT blur-generalization diagnostic job $SLURM_JOB_ID ==="
python scripts/hpc/eval_blur_diagnostic.py
echo "=== Done ==="
