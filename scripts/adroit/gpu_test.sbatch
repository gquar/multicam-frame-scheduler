#!/bin/bash
# Runs the tests on one 20 GB GPU slice of Princeton's Adroit cluster.
#
# Build first, on the login node:
#   module load cudatoolkit/12.8
#   cmake --preset cuda && cmake --build --preset cuda --parallel 4
# Then, from the repository root:
#   sbatch scripts/adroit/gpu_test.sbatch

#SBATCH --job-name=mfs-test
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --gres=gpu:1
#SBATCH --nodelist=adroit-h11g2
#SBATCH --output=mfs-test-%j.out

set -euo pipefail

module load cudatoolkit/12.8
nvidia-smi
ctest --preset cuda
