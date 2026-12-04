#!/bin/bash
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=../logs/%x_%j.out
#SBATCH --error=../logs/%x_%j.err

# Generic launcher, submitted from the code folder, e.g.
#   sbatch -J name -c 8 --mem=32G -t 12:00:00 slurm/run.sh 10_classical.py --sizes 800
# The logs go to ../logs (SLURM does not create it), named after the job name and id.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate qmlddos
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
# numpy and scipy use as many threads as cores were requested with -c (1 if none)
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

echo "node $(hostname)  start $(date)  args: $*"
python "$@"
echo "end $(date)"
