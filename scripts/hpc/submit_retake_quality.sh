#!/bin/bash
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --job-name=trident-retakequal
#SBATCH --output=logs/trident_retakequal_%j.out
#SBATCH --error=logs/trident_retakequal_%j.err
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

# ── retake-correctable quality-head training (3 seeds) ───────────────────────
# Identical to submit_focal.sh (the current best config: focal impetig loss) except
# for ONE change -- quality_corruption=retake supervises q-hat on blur/under-/over-
# exposure severity instead of JPEG quality factor. Answers Reviewer FYCA's camera-ready
# question: does the retake policy change if q-hat is trained on retake-correctable
# failures rather than JPEG? Compare against results/hpc_focal (JPEG-trained) using
# scripts/hpc/eval_retake_generalization.py afterwards.
echo "=== Retake-correctable quality-head training ==="
python scripts/hpc/train_hpc.py \
    --arch single \
    --seeds 42 1 2 \
    --epochs 80 \
    --patience 20 \
    --focal_gamma 2.0 \
    --focal_alpha 0.75 \
    --imp_pw_boost 1.0 \
    --quality_corruption retake \
    --out_dir results/hpc_retake_quality

echo "=== Done. Results in results/hpc_retake_quality ==="
