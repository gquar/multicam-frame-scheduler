#!/bin/bash
# Times the object detectors on one 20 GB GPU slice of Princeton's Adroit cluster.
#
# Compute nodes may have no internet access, so first run this on the login node,
# from the repository root:
#   python3 -m venv .venv && .venv/bin/pip install -r detector/requirements.txt pytest
#   .venv/bin/python detector/detectors.py    # downloads the model weights
#   .venv/bin/pytest detector --weights       # checks every model
# Then give it a folder of driving images:
#   sbatch scripts/adroit/detector_bench.sbatch /path/to/nuscenes/samples

#SBATCH --job-name=mfs-detector
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:1
#SBATCH --nodelist=adroit-h11g2
#SBATCH --output=mfs-detector-%j.out

set -euo pipefail

images=${1:?give the folder of images}
export HF_HUB_OFFLINE=1  # use only the weights that are already downloaded

echo "== setup"
date
lscpu | grep "Model name"
nvidia-smi
.venv/bin/pip freeze | grep -E "^(torch|torchvision|transformers|numpy)=="
sha256sum detector/detectors.py detector/benchmark.py

# Other jobs share this card's power limit, so repeat and record the clock.
for round in 1 2; do
    echo "== round $round"
    nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader || true
    .venv/bin/python detector/benchmark.py "$images" --csv "mfs-detector-$SLURM_JOB_ID-$round.csv"
done
