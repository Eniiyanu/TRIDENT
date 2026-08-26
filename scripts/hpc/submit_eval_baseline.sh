#!/bin/bash
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=trident-eval-baseline
#SBATCH --output=logs/eval_baseline_%j.out
#SBATCH --error=logs/eval_baseline_%j.err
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

echo "=== TRIDENT single-task baseline eval  job $SLURM_JOB_ID ==="
python scripts/hpc/eval_hpc.py \
    --ckpt_dir results/hpc_baseline \
    --best_seed 42 \
    --arch single \
    --ensemble \
    --out results/baseline_eval.json

echo "=== Done ==="
