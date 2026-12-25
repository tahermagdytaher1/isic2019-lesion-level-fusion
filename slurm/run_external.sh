#!/bin/bash -l
# External validation on Derm7pt (Section 4.9). Needs tune_0..2.json from the main experiment
# and the Derm7pt release_v0 folder in $RVIT/external/derm7pt/.
#SBATCH --job-name=fusion_ext
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --output=external.txt

module load pytorch/2.3-cuda12.1      # site-specific
cd "${RVIT:-$HOME/rvit}"
python -W ignore -u external.py run
