# Changes in the revised version (R1)

The notebooks in `dev/` are the ones used for the first submission and are kept unchanged. The revision uses the scripts in `r1/`. Main differences:

**Errors found in the first version**

- `ZZFeatureMap` placed `CZ` gates around each `RZ`. Since the three gates are diagonal, `CZ RZ CZ = RZ` and the circuit prepares a product state (no entanglement). The revision uses `CNOT` gates, as in Havlicek et al. (2019). The old version is kept as `zz_cz` to show its effect.
- The AUC of the SVM and the QSVMs was computed from the predicted labels (`model.predict`), which gives the balanced accuracy. It is now computed from `decision_function`.
- The weighted F1-score of the QSVM with the ZZ map on the *tiny* dataset is 0.85 in the notebook output, but 0.95 was copied to the results table.

**Design changes**

- Benign flows are pooled from all the files of each capture. Before, only the 374 benign flows of `01-12/Syn.csv` were used, resampled with replacement.
- All models use the same training samples (80 to 80,000 flows, 10 seeds) and the same fixed test set from the second capture. Validation data come from the training sample (cross-validation or early stopping), not from the second capture.
- New classical baselines: decision stump, logistic regression, random forest, XGBoost, small ANN, 1D-CNN and LSTM.
- The two-local QNN reads qubit 0, and with one repetition only qubits 0 and 1 can affect that qubit. A variant reading the last qubit was added.
- Kernels are computed from exact statevectors (one Gram matrix instead of one circuit per entry) and the kernel bandwidth is tuned.
- Macro F1 and MCC are the main metrics; attack is now the positive class.
- New scenarios (the five attacks present in both captures vs benign, and multi-class; UDP-Lag is left out because the testing day has only 455 unique UDP-Lag flows), PCA ablation, shot noise, the noise model of an IBM Heron device and small runs on IBM hardware (kernels with two bandwidths on the same flows).
- Classical SVMs with surrogates of the angle and ZZ kernels (`angle_gauss`, `zz_gauss` in `circuits.kernel_closed_form`), tuned with the same grid as the QSVMs. With 80 flows the angle QSVM was ahead of the RBF SVM only because the grid of gamma of the SVM did not reach the wide kernels of the angle map.
- The ZZ map with one repetition can be estimated classically by sampling bit strings (check 5 in `01_checks.py`). The hardness conjectured by Havlicek et al. is for two repetitions.
