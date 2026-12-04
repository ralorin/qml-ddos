# Changes in the revised version (R1)

The notebooks in `dev/` are the ones used for the first submission and are kept unchanged. The revision uses the scripts in `r1/`. Main differences:

## Errors found in the first version

- `ZZFeatureMap` placed `CZ` gates around each `RZ`. Since the three gates are diagonal, `CZ RZ CZ = RZ` and the circuit prepares a product state (no entanglement). The revision uses `CNOT` gates, as in Havlicek et al. (2019). The old version is kept as `zz_cz` to show its effect.
- The AUC of the SVM and the QSVMs was computed from the predicted labels (`model.predict`), which gives the balanced accuracy. It is now computed from `decision_function`.
- The weighted F1-score of the QSVM with the ZZ map on the *tiny* dataset is 0.85 in the notebook output, but 0.95 was copied to the results table.

## Design changes

- Benign flows are pooled from all the files of each capture. Before, only the 374 benign flows of `01-12/Syn.csv` were used, resampled with replacement.
- All models use the same training samples (80 to 80,000 flows, up to 8,000 for the QSVMs, 10 seeds) and the same fixed test set from the testing day (`03-11`). Validation data come from the training sample (cross-validation or early stopping), not from the testing day.
- New classical baselines: majority classifier, decision stump, logistic regression, random forest, XGBoost, small ANN, 1D-CNN and LSTM.
- The two-local QNN reads qubit 0, and with one repetition only qubits 0 and 1 of the variational form can affect that qubit, so with angle embedding or the ZZ-CZ map its output depends only on the first two components (x_0 and x_1 in the code; check 3 in `01_checks.py`). A variant reading the last qubit was added.
- Kernels are computed from exact statevectors (one statevector per flow instead of one circuit per kernel entry) and the kernel bandwidth is tuned.
- Macro F1 and MCC are the main metrics; attack is now the positive class.
- New scenarios: five attacks present in both captures (SYN, UDP, LDAP, MSSQL and NetBIOS) against benign traffic, and multi-class. UDP-Lag, also present in both, is left out because the testing day has only 455 unique UDP-Lag flows.
- PCA ablation, shot noise, the noise model of an IBM Heron device and small runs on IBM hardware (three QNNs, and the angle and ZZ kernels with two bandwidths on the same flows).
- Classical SVMs with surrogates of the angle and ZZ kernels (`angle_gauss`, `zz_gauss` in `circuits.kernel_closed_form`), tuned with the same grid as the QSVMs. With 80 flows the angle QSVM was ahead of the RBF SVM mainly because the gamma grid of the RBF SVM did not reach the wide kernels of the angle map.
- The ZZ kernel with one repetition can be estimated classically by sampling bit strings (check 5 in `01_checks.py`). The hardness conjectured by Havlicek et al. is for two repetitions.

## Note on the angle QNNs

With angle embedding and any of the three variational forms, the expectation value of Z on the readout qubit r is cos(x_r) times a function of the other inputs (check 8 in `01_checks.py`). The output probability is therefore exactly 1/2 on the plane x_r = pi/2, which is part of the decision boundary whatever the trained parameters, and its position on the data is fixed by the encoding scale. In every run, the predictions of the two-local (qubit 0) and tree tensor QNNs are exactly a threshold at that position of the first principal component (`50_stats.py`), which is why the two models gave identical results in the first version.
