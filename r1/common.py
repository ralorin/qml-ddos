# Shared by all the R1 scripts: where data and results live, how the training and test
# samples are drawn from the two captures, the preprocessing and the metrics.

import glob
import os
import json
import time

import numpy as np
import pandas as pd

# Everything lives under one base folder (~/qml-ddos-r1 on our cluster):
#   data/raw/<day>/*.csv     original CICDDoS2019 files
#   data/day_<day>.parquet   what 00_extract.py keeps of each day
#   results/<experiment>/    one jsonl file per job, and the test predictions in pred/
BASE_PATH = os.environ.get("QMLDDOS_BASE", os.path.expanduser("~/qml-ddos-r1"))
RAW_PATH = BASE_PATH + "/data/raw"
DATA_PATH = BASE_PATH + "/data"
RESULTS_PATH = BASE_PATH + "/results"

# training flows always come from the training day (01-12), test flows from the testing day (03-11)
TRAIN_DAY = "01-12"
TEST_DAY = "03-11"

# Same columns removed in the first version (they depend on the network where the data was
# captured). "Unnamed: 0" is the row number of the CSV files, and SimillarHTTP is spelled
# like that in the dataset.
COLUMNS_TO_REMOVE = ["Unnamed: 0", "Flow ID", "Source IP", "Source Port", "Destination IP",
                     "Destination Port", "Timestamp", "SimillarHTTP"]

# The two days do not always use the same names for the same attack (01-12 says DrDoS_UDP
# and UDP-lag, 03-11 says UDP and UDPLag). Labels that are not here are dropped by
# 00_extract.py.
LABELS = {
    "BENIGN": "BENIGN",
    "Syn": "Syn",
    "DrDoS_UDP": "UDP", "UDP": "UDP",
    "UDP-lag": "UDPLag", "UDPLag": "UDPLag",
    "DrDoS_LDAP": "LDAP", "LDAP": "LDAP",
    "DrDoS_MSSQL": "MSSQL", "MSSQL": "MSSQL",
    "DrDoS_NetBIOS": "NetBIOS", "NetBIOS": "NetBIOS",
}
# attacks present in both days; UDP-Lag is also in both, but the testing day only has
# 455 unique UDP-Lag flows, too few for a test set, so it is left out of the scenarios
ATTACKS = ["Syn", "UDP", "LDAP", "MSSQL", "NetBIOS"]
CLASSES = ["BENIGN"] + ATTACKS

# the test set is drawn once, with this seed, and shared by every model and training seed
TEST_SEED = 1234
BENIGN_FRACTION = 0.1   # as in the first version (90 % attack, 10 % benign)
N_TEST = 20000


def load_day(day):
    return pd.read_parquet(f"{DATA_PATH}/day_{day}.parquet")


def scenario_rows(df, scenario):
    # syn: Syn vs BENIGN; ddos: the five attacks of ATTACKS vs BENIGN; multi: BENIGN + the
    # five attacks. They are scenarios A, B and C of the article.
    if scenario == "syn":
        return df[df["label"].isin(["BENIGN", "Syn"])]
    return df[df["label"].isin(CLASSES)]


def draw(df, n, scenario, rng):
    """Draws n rows without replacement. Binary scenarios keep 10 % benign
    and spread the attack part evenly over the attack types; multi is balanced."""
    df = scenario_rows(df, scenario)

    # how many rows of each label we want
    if scenario == "syn":
        counts = {"BENIGN": round(n * BENIGN_FRACTION), "Syn": n - round(n * BENIGN_FRACTION)}
    elif scenario == "ddos":
        n_benign = round(n * BENIGN_FRACTION)
        per_attack = (n - n_benign) // len(ATTACKS)
        counts = {"BENIGN": n_benign, **{a: per_attack for a in ATTACKS}}
        # what is left after the integer division goes to Syn, so the total is n
        counts[ATTACKS[0]] += n - n_benign - per_attack * len(ATTACKS)
    else:
        # n // 6 per class, so the sample can be a few flows smaller than n
        per_class = n // len(CLASSES)
        counts = {c: per_class for c in CLASSES}

    parts = []
    for label, k in counts.items():
        idx = np.flatnonzero(df["label"].to_numpy() == label)
        if k > len(idx):
            raise ValueError(f"not enough {label} rows: {k} > {len(idx)}")
        parts.append(rng.choice(idx, size=k, replace=False))
    return df.iloc[np.concatenate(parts)]


def targets(labels, scenario):
    labels = np.asarray(labels)
    if scenario == "multi":
        return np.array([CLASSES.index(l) for l in labels])
    # attack is the positive class (1) in this version
    return (labels != "BENIGN").astype(int)


def test_set(scenario):
    """Fixed test set from the testing day, the same for every model and seed."""
    df = load_day(TEST_DAY)
    n = N_TEST if scenario != "multi" else 2000 * len(CLASSES)   # multi: 2,000 flows per class
    rows = draw(df, n, scenario, np.random.default_rng(TEST_SEED))
    x = rows.drop(columns="label").to_numpy(dtype=np.float64)
    return x, targets(rows["label"], scenario)


def train_set(n, scenario, seed):
    """n flows of the training day. Every model gets the same sample for a given (n, seed)."""
    df = load_day(TRAIN_DAY)
    rows = draw(df, n, scenario, np.random.default_rng(seed))
    x = rows.drop(columns="label").to_numpy(dtype=np.float64)
    return x, targets(rows["label"], scenario)


def preprocess(x_tr, x_test, n_components):
    """Min-max scaling fitted on training data, PCA (with n_components=None there is no PCA
    and the 79 features are only centred) and a second min-max so that every classical model
    receives values in [0, 1].
    Also returns the centred PCA output, which is what amplitude embedding uses."""
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.decomposition import PCA

    # test flows can fall outside the range seen in training, hence the clipping
    scaler = MinMaxScaler()
    x_tr = scaler.fit_transform(x_tr)
    x_test = np.clip(scaler.transform(x_test), 0, 1)

    if n_components is not None:
        pca = PCA(n_components=n_components, random_state=0)
        p_tr = pca.fit_transform(x_tr)
        p_test = pca.transform(x_test)
    else:
        # no PCA: only centre the features, as PCA would do
        p_tr = x_tr - x_tr.mean(axis=0)
        p_test = x_test - x_tr.mean(axis=0)

    scaler2 = MinMaxScaler()
    xs_tr = scaler2.fit_transform(p_tr)
    xs_test = np.clip(scaler2.transform(p_test), 0, 1)
    return xs_tr, xs_test, p_tr, p_test


def metrics(y_true, y_pred, scores, scenario):
    # y_pred gives the threshold metrics; scores (decision values or P(attack), or one
    # column per class in multi) are only used for the AUCs
    from sklearn import metrics as m

    out = {
        "accuracy": m.accuracy_score(y_true, y_pred),
        "balanced_accuracy": m.balanced_accuracy_score(y_true, y_pred),
        "f1_macro": m.f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": m.f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": m.matthews_corrcoef(y_true, y_pred),
    }
    if scenario == "multi":
        out["recall_per_class"] = m.recall_score(y_true, y_pred, average=None,
                                                 zero_division=0).tolist()
        if scores is not None:
            # one-vs-rest AUC averaged over classes; works with probabilities or decision values
            out["roc_auc"] = np.mean([m.roc_auc_score(y_true == k, scores[:, k])
                                      for k in range(scores.shape[1])])
    else:
        tn, fp, fn, tp = m.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out.update({
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "detection_rate": tp / (tp + fn),       # attack recall
            "false_alarm_rate": fp / (fp + tn),     # benign flows flagged as attack
            "f1_benign": m.f1_score(y_true, y_pred, pos_label=0, zero_division=0),
            "f1_attack": m.f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        })
        if scores is not None:
            out["roc_auc"] = m.roc_auc_score(y_true, scores)
            # benign is the minority class, so its precision-recall curve is the informative one;
            # the scores rank attack, hence 1 - y_true and -scores
            out["pr_auc_benign"] = m.average_precision_score(1 - y_true, -scores)

    # numpy scalars to plain floats before they go to json
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def save_result(experiment, config, result, scores=None, y_pred=None):
    # one file per SLURM job, so that parallel jobs never write to the same file
    os.makedirs(f"{RESULTS_PATH}/{experiment}", exist_ok=True)
    # run_id joins the config values in alphabetical order of the keys,
    # e.g. mlp_800_8_syn_0 (model, n, pca, scenario, seed)
    run_id = "_".join(str(config[k]) for k in sorted(config))
    job = os.environ.get("SLURM_JOB_ID", "local")
    with open(f"{RESULTS_PATH}/{experiment}/results_{job}.jsonl", "a") as f:
        f.write(json.dumps({"run_id": run_id, **config, **result}) + "\n")

    # predictions on the test set, used later for McNemar and for the agreement between models
    if scores is not None or y_pred is not None:
        os.makedirs(f"{RESULTS_PATH}/{experiment}/pred", exist_ok=True)
        np.savez_compressed(f"{RESULTS_PATH}/{experiment}/pred/{run_id}.npz",
                            scores=scores if scores is not None else [],
                            y_pred=y_pred if y_pred is not None else [])


def load_results(experiment):
    # all the runs of an experiment, from the jsonl files of every job
    rows = []
    for path in sorted(glob.glob(f"{RESULTS_PATH}/{experiment}/results_*.jsonl")):
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def done_runs(experiment):
    # 10_classical.py, 20_qsvm.py and 21_qnn.py skip these, so a job can be resubmitted
    # after a timeout
    return {r["run_id"] for r in load_results(experiment)}


class Timer:
    # with Timer() as t: ...   then t.seconds is the wall time of the block
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.seconds = time.time() - self.start
