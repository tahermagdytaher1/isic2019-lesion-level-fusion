#!/bin/bash -l
# Writes splits/split_lesion_level.csv (a few minutes).
#SBATCH --job-name=fusion_split
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=export_split.txt

module load pytorch/2.3-cuda12.1      # site-specific
cd "${RVIT:-$HOME/rvit}"
python -W ignore -u export_split.py
