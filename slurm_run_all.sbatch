#!/bin/bash
#SBATCH --job-name=eecs442-pneumonia
#SBATCH --account=REPLACE_WITH_COURSE_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi
python -c 'import torch; print("CUDA available:", torch.cuda.is_available()); assert torch.cuda.is_available()'
python run_all.py --epochs 6 --batch-size 16 --workers 4 --skip-existing
