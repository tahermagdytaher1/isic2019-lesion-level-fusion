#!/bin/bash -l
# Same pipeline with a random image-level split (Section 4.7). Needs the outputs of the main experiment.
#SBATCH --job-name=fusion_img
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --output=image_split.txt

module load pytorch/2.3-cuda12.1      # site-specific
cd "${RVIT:-$HOME/rvit}"
python -W ignore -u image_split.py run
