#!/bin/bash
# Submits the experiments of the revision (run from the code folder, after 00_extract.py).
# Small jobs are grouped; the slow ones (QNNs with 8,000 or 80,000 flows and the 16-qubit
# QNNs) are split by seed.
# The noise runs (near the end) read the results of the main experiment, so we submitted them
# by hand once those jobs had finished; running this file as it is would start them too early.
# 50_stats.py, commented out at the end, needs everything, including the IBM runs of
# 40_hardware.py.
#
# --nice=100 lowers the priority of most jobs, since the cluster is shared.
# A job that hits its time limit can be submitted again: 10_classical.py, 20_qsvm.py and
# 21_qnn.py skip the runs already saved.

sbatch -p short -J checks -c 8 --mem=32G -t 2:00:00 slurm/run.sh 01_checks.py

# main experiment: scenario A (SYN), 8 PCA components ------------------------
for n in 80,800 8000 80000; do
  sbatch --nice=100 -p medium -J cl_$n -c 16 --mem=64G -t 24:00:00 slurm/run.sh 10_classical.py --sizes $n --jobs 16
done
for n in 80,800 8000; do
  sbatch --nice=100 -p medium -J qsvm_$n -c 16 --mem=128G -t 24:00:00 slurm/run.sh 20_qsvm.py --sizes $n --jobs 16
done
# QNNs, for each feature map: one job for 80 and 800 flows, two for 8,000, one per seed for 80,000
for fm in angle amplitude zz; do
  sbatch --nice=100 -p medium -J qnn_small_$fm -c 4 --mem=16G -t 24:00:00 slurm/run.sh 21_qnn.py --sizes 80,800 --maps $fm
  for s in 0-4 5-9; do
    sbatch --nice=100 -p medium -J qnn_8000_${fm}_$s -c 4 --mem=16G -t 24:00:00 slurm/run.sh 21_qnn.py --sizes 8000 --maps $fm --seeds $s
  done
  for s in 0 1 2 3 4 5 6 7 8 9; do
    sbatch --nice=100 -p medium -J qnn_80k_${fm}_$s -c 4 --mem=32G -t 24:00:00 slurm/run.sh 21_qnn.py --sizes 80000 --maps $fm --seeds $s-$s
  done
done
# ZZ map of the first version (CZ), only to show its effect
sbatch --nice=100 -p medium -J qnn_zzcz -c 4 --mem=16G -t 24:00:00 slurm/run.sh 21_qnn.py --sizes 80,800,8000 --maps zz_cz
# classical SVMs with the surrogates of the angle and ZZ kernels (added after the main comparison)
sbatch -p short -J surrogates -c 16 --mem=128G -t 4:00:00 slurm/run.sh 20_qsvm.py --sizes 80,800,8000 --maps angle_gauss,zz_gauss --jobs 16

# PCA ablation ------------------------------------------------------------
# n = 8000 for the classical models and QSVMs, n = 800 for the QNNs; with 16 qubits
# the QNNs are slow, so that case goes to the long partition, two seeds per job
for d in 4 16 32 none; do
  sbatch --nice=100 -p medium -J pca_cl_$d -c 16 --mem=64G -t 24:00:00 slurm/run.sh 10_classical.py --experiment pca --sizes 8000 --pca $d --jobs 16
  sbatch --nice=100 -p medium -J pca_qsvm_$d -c 16 --mem=256G -t 24:00:00 slurm/run.sh 20_qsvm.py --experiment pca --sizes 8000 --pca $d --maps angle,amplitude,zz --jobs 16
done
for d in 4 32 none; do
  sbatch --nice=100 -p medium -J pca_qnn_$d -c 4 --mem=16G -t 24:00:00 slurm/run.sh 21_qnn.py --experiment pca --sizes 800 --pca $d
done
for s in 0-1 2-3 4-5 6-7 8-9; do
  sbatch --nice=100 -p long -J pca_qnn_16_$s -c 8 --mem=32G -t 3-00:00:00 slurm/run.sh 21_qnn.py --experiment pca --sizes 800 --pca 16 --seeds $s
done

# scenarios B and C ---------------------------------------------------------
for sc in ddos multi; do
  for d in 8 16; do
    sbatch --nice=100 -p medium -J sc_cl_${sc}_$d -c 16 --mem=64G -t 24:00:00 slurm/run.sh 10_classical.py --experiment scenarios --scenario $sc --sizes 8000 --pca $d --jobs 16
    sbatch --nice=100 -p medium -J sc_qsvm_${sc}_$d -c 16 --mem=256G -t 24:00:00 slurm/run.sh 20_qsvm.py --experiment scenarios --scenario $sc --sizes 8000 --pca $d --maps angle,amplitude,zz --jobs 16
  done
done
for fm in angle zz; do
  sbatch --nice=100 -p medium -J sc_qnn_ddos_$fm -c 4 --mem=16G -t 24:00:00 slurm/run.sh 21_qnn.py --experiment scenarios --scenario ddos --sizes 8000 --maps $fm --ansatze two_local_last,tree_tensor
  sbatch --nice=100 -p medium -J sc_qnn_multi_$fm -c 4 --mem=16G -t 24:00:00 slurm/run.sh 21_qnn.py --experiment scenarios --scenario multi --sizes 8000 --maps $fm --ansatze two_local_last
done

# noise (after the main experiment) -----------------------------------------
sbatch --nice=100 -p short -J noise_shots -c 16 --mem=64G -t 04:00:00 slurm/run.sh 30_noise.py --part shots --n 800 --seeds 0-9 --jobs 16
sbatch --nice=100 -p short -J noise_device -c 32 --mem=64G -t 04:00:00 slurm/run.sh 30_noise.py --part device --seeds 0-0 --jobs 32
# same flows, fixed bandwidths, kernels only (the ZZ kernel with c = 1 in its own job,
# with 32 cores)
sbatch -p medium -J noise_dev_angle -c 16 --mem=64G -t 12:00:00 slurm/run.sh 30_noise.py --part device --seeds 0-0 --maps angle --bandwidths 0.25,1 --no_qnn
sbatch -p medium -J noise_dev_zz -c 16 --mem=64G -t 12:00:00 slurm/run.sh 30_noise.py --part device --seeds 0-0 --maps zz --bandwidths 0.25 --no_qnn
sbatch -p medium -J noise_dev_zz1 -c 32 --mem=64G -t 12:00:00 slurm/run.sh 30_noise.py --part device --seeds 0-0 --maps zz --bandwidths 1 --no_qnn --jobs 32

# tables, figures and tests (after everything else, including the IBM runs) ----
# sbatch -p short -J stats -c 8 --mem=64G -t 1:00:00 slurm/run.sh 50_stats.py
