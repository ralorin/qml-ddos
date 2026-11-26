# Revision (R1) experiments

Code used for the revised version of the article. The notebooks of the first version are still in `dev/`.

## Steps

| Script | What it does |
|---|---|
| `00_extract.py` | Reads the original CSV files of both captures (`01-12`, `03-11`), removes the network-dependent columns, NaN/inf rows and duplicates, pools the benign flows of all files and keeps the attacks present in both days. Writes `data/day_01-12.parquet`, `data/day_03-11.parquet` and the counts per class. |
| `01_checks.py` | Checks: closed forms of the kernels, entanglement of the ZZ map with CZ and CNOT, light cone of the QNN readouts, PennyLane vs Qiskit, classical sampling of the ZZ kernel, accuracy of the kernel surrogates, and the factor cos(x_r) in the output of the angle QNNs. Writes `results/checks.txt`. |
| `10_classical.py` | Classical models (majority, decision stump, LR, SVM, RF, XGB, ANN, small ANN, 1D-CNN, LSTM). |
| `20_qsvm.py` | QSVMs with angle, amplitude, ZZ and ZZ-CZ kernels; with `--maps angle_gauss,zz_gauss`, classical SVMs with the surrogates of the angle and ZZ kernels. |
| `21_qnn.py` | QNNs: three feature maps x three variational forms (`--maps zz_cz` for the ZZ map of the first version). |
| `30_noise.py` | Shot noise and the noise model of `ibm_fez` (Qiskit Aer); `--bandwidths` evaluates the kernels with fixed bandwidths on the same flows. |
| `40_hardware.py` | Runs on IBM hardware (prepare on the cluster, run on a machine with the IBM account, collect). The kernels were run with the bandwidth chosen by CV and, in a second session (`--only kernel_angle_c1,kernel_zz_c1`), with c = 1. |
| `50_stats.py` | Tables, figures and statistical tests of the article. |

`common.py` has the data handling, preprocessing and metrics, `circuits.py` the PennyLane circuits, `qcircuits.py` the Qiskit ones and `nets.py` the PyTorch models and the training loop.

Every run is identified by its scenario, model, training size, number of PCA components and seed, and is written as one line in `results/<experiment>/results_<job>.jsonl`; the predictions on the test set are saved in `results/<experiment>/pred/`. Runs already present are skipped, so a job can be resubmitted after a timeout.

## Running on the cluster

On our cluster the contents of `r1/` were in `~/qml-ddos-r1/code`, and the logs go to `~/qml-ddos-r1/logs`. All the jobs of the article are in `slurm/submit_all.sh`; for example:

```
cd ~/qml-ddos-r1/code
sbatch -J extract -c 8 --mem=200G -t 04:00:00 slurm/run.sh 00_extract.py
sbatch -J classical -c 16 --mem=64G -t 24:00:00 slurm/run.sh 10_classical.py --sizes 800 --jobs 16
```

The environment is in `requirements-freeze.txt` (Python 3.11). The base folder is `~/qml-ddos-r1` unless `QMLDDOS_BASE` is set; the raw CSV files go in `data/raw/01-12` and `data/raw/03-11`.

The CICDDoS2019 files can be obtained from https://www.unb.ca/cic/datasets/ddos-2019.html.
