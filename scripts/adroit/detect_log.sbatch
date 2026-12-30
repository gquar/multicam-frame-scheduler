#!/bin/bash
# Saves what the detector finds in every picture of one Argoverse 2 log, on one
# 20 GB GPU slice of Princeton's Adroit cluster.
#
# Set up Python and the model weights first, as in detector_bench.sbatch. Then:
#   sbatch scripts/adroit/detect_log.sbatch /path/to/log

#SBATCH --job-name=mfs-boxes
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:1
#SBATCH --nodelist=adroit-h11g2
#SBATCH --output=mfs-boxes-%j.out

set -euo pipefail

log=${1:?give the folder of one log}
export HF_HUB_OFFLINE=1  # use only the weights that are already downloaded

date
nvidia-smi --query-gpu=name,driver_version,clocks.sm,power.draw --format=csv,noheader
sha256sum detector/detect_log.py detector/detectors.py
.venv/bin/python detector/detect_log.py "$log" "mfs-boxes-$SLURM_JOB_ID.csv"
