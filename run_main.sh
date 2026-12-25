#!/bin/bash -l
# Main experiment as a SLURM array of 12 tasks:
#   tasks 0-2  : train ViT-B/16 and Swin-T with the three recipes (validation data only)
#   task  3    : final model on the hold-out test set (run 0)
#   tasks 4-8  : five cross-validation folds (runs 1-5)
#   tasks 9-11 : ResNet-50, EfficientNet-B0 and ConvNeXt-T on the same split (runs 6-8)
# Tasks 3-11 need the outputs of tasks 0-2; submit them after 0-2 have finished,
# e.g. sbatch --array=0-2 run_main.sh, then sbatch --array=3-11 run_main.sh
#SBATCH --job-name=fusion_main
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --array=0-11
#SBATCH --output=main_%a.txt

module load pytorch/2.3-cuda12.1      # site-specific: load PyTorch your way
cd "${RVIT:-$HOME/rvit}"
python -W ignore -u revision.py auto $SLURM_ARRAY_TASK_ID
