#!/bin/bash
# Times block matching on one 20 GB GPU slice of Princeton's Adroit cluster.
#
# Build first (see gpu_test.sbatch), then from the repository root:
#   sbatch scripts/adroit/gpu_bench.sbatch

#SBATCH --job-name=mfs-bench
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --gres=gpu:1
#SBATCH --nodelist=adroit-h11g2
#SBATCH --output=mfs-bench-%j.out

set -euo pipefail

module load cudatoolkit/12.8

echo "== setup"
date
lscpu | grep "Model name"
nvidia-smi
nvcc --version | tail -n 2
grep -E "^CMAKE_(BUILD_TYPE|CXX_FLAGS_RELEASE|CUDA_FLAGS_RELEASE|CUDA_ARCHITECTURES)" build/cuda/CMakeCache.txt
# Fingerprints that tie the timings to an exact version of the code.
sha256sum src/cpu/block_matching.cpp src/cuda/block_matching.cu bench/block_matching_bench.cpp

echo "== tests (timings from wrong code are useless)"
ctest --preset cuda

# Other jobs share this card's power limit, so repeat and record the clock.
for round in 1 2 3; do
    echo "== round $round"
    nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader || true
    ./build/cuda/mfs_bench
done

echo "== compared with the baseline (the job fails if it is slower)"
python3 checks/check_benchmark.py "mfs-bench-$SLURM_JOB_ID.out" --benchmark mfs_bench
