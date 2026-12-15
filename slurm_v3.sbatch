#!/bin/bash
#SBATCH --job-name=eecs442-pneu-v3
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-v3-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load mamba/py3.11
source .venv/bin/activate
python -u -c 'import torch; print("CUDA:",torch.cuda.is_available(), flush=True); assert torch.cuda.is_available()'
python -u v3.py run --epochs 20 --patience 6 --lr-patience 2 \
  --batch-size 8 --workers 4 --seeds 42,123 --split-seed 42 --skip-existing
