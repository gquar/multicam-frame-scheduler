#!/bin/bash
# Runs everything together for 10 minutes: seven cameras that send JPEGs over TCP, and
# motion estimation, the scheduler and the detector on one 20 GB GPU slice of Princeton's
# Adroit cluster. Then does a short run in which one camera is killed.
#
# Set up Python and the model weights first, as in detector_bench.sbatch. Then build on
# the login node:
#   module load cudatoolkit/12.8
#   cmake --preset cuda-torch && cmake --build --preset cuda-torch --parallel 4
# Then, from the repository root:
#   sbatch scripts/adroit/live_system.sbatch /path/to/log

#SBATCH --job-name=mfs-system
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --gres=gpu:1
#SBATCH --nodelist=adroit-h11g2
#SBATCH --output=mfs-system-%j.out

set -euo pipefail

log=${1:?give the folder of one log}
module load cudatoolkit/12.8
CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")  # for compiling the model
export CUDA_HOME
export HF_HUB_OFFLINE=1  # use only the weights that are already downloaded
model="mfs-detector-$SLURM_JOB_ID.pt2"
trap 'rm -f "$model"' EXIT

echo "== setup"
date
lscpu | grep "Model name"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,power.draw --format=csv,noheader
sha256sum apps/live_system.cpp apps/gpu_work.hpp src/net/*.cpp \
    src/torch/detector.cpp src/runtime/*.cpp simulator/motion.py src/cuda/block_matching.cu

echo "== PyTorch must not use the CUDA runtime inside this program"
visible=$(nm -D --defined-only build/cuda-torch/mfs_live_system)  # stops the job if it fails
if grep -E " (cuda|__cuda)" <<< "$visible"; then
    echo "it would: these are visible to it"
    exit 1
fi

echo "== tests"
ctest --preset cuda-torch

echo "== compile the detector for this GPU"
failed=0
.venv/bin/python detector/export.py "$model" || failed=1  # the live runs still say more

echo "== 10 minutes"
.venv/bin/python runtime/live_system.py "$log" "$model" --minutes 10 || failed=1

echo "== one camera is killed after 8 seconds"
.venv/bin/python runtime/live_system.py "$log" "$model" --kill 5 8 || failed=1

echo "== $([ "$failed" = 0 ] && echo passed || echo FAILED)"
exit "$failed"
