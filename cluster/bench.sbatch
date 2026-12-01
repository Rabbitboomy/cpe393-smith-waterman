#!/bin/bash
# Benchmark sweep on the CPE Slurm cluster (comparison GPUs; headline numbers stay on the RTX 5060 laptop).
#
# From the repository root on the login node:
#   sbatch cluster/bench.sbatch                                         # RTX 4090 (default below)
#   sbatch -p gpu3060 --gres=gpu:rtx3060:1 cluster/bench.sbatch         # RTX 3060
#   sbatch -p poc --time=00:05:00 cluster/bench.sbatch --quick          # short test first (if poc has a GPU)
# Run one job at a time: both share build/. Results land in results/ with the GPU name in the file names.
#SBATCH --job-name=sw-bench
#SBATCH --partition=gpu4090
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/cluster_%j.out
#SBATCH --error=results/cluster_%j.err
set -euo pipefail

source /etc/profile
module purge
module load cuda/12.2            # nvcc 12.2: builds sm_75/86/89 (sm_120 needs >= 12.8 and is skipped automatically)

cd "$SLURM_SUBMIT_DIR"
echo "node: $(hostname)"
nvidia-smi --query-gpu=name,driver_version --format=csv
nvcc --version | tail -2

make clean
make all
./build/bin/devinfo
python3 scripts/verify.py --in data/smoke.txt --golden data/smoke.golden.txt
python3 bench/bench.py "$@"
