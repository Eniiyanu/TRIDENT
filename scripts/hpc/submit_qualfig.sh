#!/bin/bash
#SBATCH --job-name=trident_qualfig
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:20:00
#SBATCH --output=logs/qualfig_%j.out

module load python/3.11 cuda/12.2 cudnn/8.9.5.29 opencv/4.13.0
source $SCRATCH/trident_venv/bin/activate
cd $SCRATCH/MICCAI

python scripts/hpc/qualitative_figure.py \
    --ckpt_dir results/hpc_single \
    --arch single \
    --out paper/figs/qualitative_triage.png
