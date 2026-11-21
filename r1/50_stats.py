# Tables, figures and statistical tests for the article, from the results of all runs.
# Writes LaTeX tables to results/paper/tables and PDF figures to results/paper/figs.
# Tests and numbers that are not in a table go to results/paper/report.txt.
#
# Most sections below only run if their experiment has results, so the script can be run
# at any point; the article uses the output after all the jobs and the IBM runs.

import json
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common

OUT = common.RESULTS_PATH + "/paper"
os.makedirs(OUT + "/tables", exist_ok=True)
os.makedirs(OUT + "/figs", exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3})

# names of the models in the tables and figures; the order here is also the row order
NAMES = {
    "majority": "Majority class", "stump": "Decision stump", "lr": "LR", "svm": "SVM (RBF)",
    "rf": "RF", "xgb": "XGB", "mlp": "ANN", "mlp_small": "Small ANN",
    "cnn": "1D-CNN", "lstm": "LSTM",
    "qsvm_angle": "QSVM, angle", "qsvm_amplitude": "QSVM, amplitude", "qsvm_zz": "QSVM, ZZ",
    "qsvm_zz_cz": "QSVM, ZZ-CZ (v1)",
}
MAPS = {"angle": "angle", "amplitude": "amplitude", "zz": "ZZ", "zz_cz": "ZZ-CZ"}
ANS = {"two_local": "two-local (v1)", "two_local_last": "two-local (last)",
       "tree_tensor": "tree tensor"}
for m in MAPS:
    for a in ANS:
        NAMES[f"qnn_{m}_{a}"] = f"QNN, {MAPS[m]}, {ANS[a]}"
CLASSICAL = ["majority", "stump", "lr", "svm", "rf", "xgb", "mlp", "mlp_small", "cnn", "lstm"]


def frame(experiment):
    # all the runs of an experiment; if a run was repeated, the last copy counts
    df = pd.DataFrame(common.load_results(experiment))
    if len(df):
        df = df.drop_duplicates("run_id", keep="last")
    return df


def order(models):
    # models in the order of NAMES, unknown ones at the end
    keys = list(NAMES)
    return sorted(models, key=lambda m: keys.index(m) if m in keys else len(keys))


def ci95(x):
    # half-width of the 95 % t interval of the mean, for the error bars
    x = np.asarray(x, dtype=float)
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def fmt(x, digits=3):
    # "mean +- s.d." over seeds, for LaTeX; the value itself if there is only one, and "--" if none
    x = np.asarray(x, dtype=float)
    if len(x) == 0 or np.all(np.isnan(x)):
        return "--"
    return (f"{np.nanmean(x):.{digits}f} $\\pm$ {np.nanstd(x, ddof=1):.{digits}f}" if len(x) > 1
            else f"{x[0]:.{digits}f}")


def write(name, text):
    with open(f"{OUT}/tables/{name}.tex", "w") as f:
        f.write(text)


def table(df, rows, cols, value, col_label, caption_cols):
    # one row per model and one column per value of col_label (e.g. n or d), with a rule
    # between classical models, surrogates, QSVMs and QNNs
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\hline",
             "Model & " + " & ".join(caption_cols) + " \\\\", "\\hline"]
    prev_kind = None
    for m in rows:
        kind = "c" if m in CLASSICAL else ("k" if m.startswith("qsvm") else "q")
        if prev_kind and kind != prev_kind:
            lines.append("\\hline")
        prev_kind = kind
        cells = [fmt(df[(df.model == m) & (df[col_label] == c)][value]) for c in cols]
        lines.append(NAMES.get(m, m) + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


report = []

# ---- data: flows per class and capture -----------------------------------------
# raw and unique counts come from 00_extract.py; "used" is what the parquet files keep
rows = []
for day in [common.TRAIN_DAY, common.TEST_DAY]:
    counts = (pd.read_csv(f"{common.DATA_PATH}/counts_{day}.csv")
              .groupby("label")[["raw", "unique"]].sum())
    kept = common.load_day(day).label.value_counts()
    for label in ["BENIGN", "Syn", "UDP", "LDAP", "MSSQL", "NetBIOS", "UDPLag"]:
        rows.append((day, label, int(counts.loc[label, "raw"]), int(counts.loc[label, "unique"]),
                     int(kept.get(label, 0))))
data = pd.DataFrame(rows, columns=["day", "label", "raw", "unique", "kept"])
lines = ["\\begin{tabular}{lrrrrrr}", "\\hline",
         " & \\multicolumn{3}{c}{Training day (\\texttt{01-12})}"
         " & \\multicolumn{3}{c}{Testing day (\\texttt{03-11})} \\\\",
         "Class & Flows & Unique & Used & Flows & Unique & Used \\\\", "\\hline"]
for label in data.label.unique():
    cells = []
    for day in [common.TRAIN_DAY, common.TEST_DAY]:
        r = data[(data.day == day) & (data.label == label)].iloc[0]
        # UDP-Lag is not used in any scenario, so it has no "used" count
        cells += [f"{r['raw']:,}", f"{r['unique']:,}", f"{r['kept']:,}" if label != "UDPLag" else "--"]
    name = {"BENIGN": "Benign", "Syn": "SYN", "UDPLag": "UDP-Lag"}.get(label, label)
    lines.append(name + " & " + " & ".join(c.replace(",", "\\,") for c in cells) + " \\\\")
lines += ["\\hline", "\\end{tabular}"]
write("data_counts", "\n".join(lines) + "\n")
report.append(data.to_string())

# ---- main experiment: scenario A, 8 components ------------------------------
main = frame("main")
if len(main):
    a = main[(main.scenario == "syn") & (main.pca == "8")]
    sizes = sorted(a.n.unique())
    models = order(a.model.unique())
    write("main_f1", table(a, models, sizes, "f1_macro", "n", [f"$n={s}$" for s in sizes]))
    write("main_mcc", table(a, models, sizes, "mcc", "n", [f"$n={s}$" for s in sizes]))

    # detail at n = 8000
    d = a[a.n == 8000]
    cols = [("f1_macro", "F1$_{\\mathrm{macro}}$"), ("mcc", "MCC"), ("roc_auc", "AUC"),
            ("detection_rate", "DR"), ("false_alarm_rate", "FAR"), ("f1_weighted", "F1$_{\\mathrm{w}}$")]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\hline",
             "Model & " + " & ".join(c[1] for c in cols) + " \\\\", "\\hline"]
    for m in order(d.model.unique()):
        dm = d[d.model == m]
        lines.append(NAMES.get(m, m) + " & " + " & ".join(fmt(dm[c[0]]) for c in cols) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    write("main_detail_8000", "\n".join(lines) + "\n")

    # learning curves: mean over seeds with 95 % intervals, for a selection of models
    # (all of them would not fit in one legend)
    show = [m for m in ["stump", "lr", "svm", "xgb", "mlp", "mlp_small",
                        "qsvm_angle", "qsvm_zz", "qsvm_amplitude", "qsvm_zz_cz",
                        "qnn_angle_tree_tensor", "qnn_zz_tree_tensor", "qnn_angle_two_local",
                        "qnn_amplitude_two_local"] if m in models]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, metric, label in zip(axes, ["f1_macro", "mcc"], ["F1$_{\\mathrm{macro}}$", "MCC"]):
        for m in show:
            g = a[a.model == m].groupby("n")[metric]
            # solid: classical, dashed: QSVM, dotted: QNN
            style = "-o" if m in CLASSICAL else ("--s" if m.startswith("qsvm") else ":^")
            ax.errorbar(g.mean().index, g.mean(), yerr=g.apply(ci95), fmt=style, ms=3, lw=1, capsize=2,
                        label=NAMES[m])
        ax.set_xscale("log")
        ax.set_xlabel("training flows $n$")
        ax.set_ylabel(label)
    axes[1].legend(fontsize=6, loc="lower right", ncol=1)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figs/learning_curves.pdf")
    plt.close(fig)

    # Statistical tests per training size, on the macro F1 of the 10 seeds (paired by seed):
    # Friedman over all the models, then the best classical model (without the two reference
    # rules) against each quantum model with Wilcoxon, and Holm's correction.
    for n in sizes:
        an = a[a.n == n]
        piv = an.pivot_table(index="seed", columns="model", values="f1_macro").dropna(axis=1)
        if piv.shape[1] > 2 and piv.shape[0] > 2:
            chi2, p = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
            report.append(f"n={n}: Friedman over {piv.shape[1]} models, chi2={chi2:.1f}, p={p:.2e}")
        classical = [c for c in piv.columns if c in CLASSICAL and c not in ("majority", "stump")]
        if not classical:
            continue
        best = piv[classical].mean().idxmax()
        quantum = [c for c in piv.columns if c not in CLASSICAL]
        pvals = []
        for q in quantum:
            diff = piv[best] - piv[q]
            # Wilcoxon fails when all the differences are zero
            p = stats.wilcoxon(piv[best], piv[q]).pvalue if np.any(diff != 0) else 1.0
            pvals.append((q, diff.mean(), p))
        pvals.sort(key=lambda t: t[2])
        k = len(pvals)
        for i, (q, dm, p) in enumerate(pvals):
            # Holm: i-th smallest p times (k - i), made monotone with a running maximum
            p_holm = min(1.0, max(p * (k - j) for j, (_, _, p) in enumerate(pvals[:i + 1])))
            report.append(f"n={n}: best classical {best} vs {q}: mean diff F1m={dm:+.4f}, "
                          f"Wilcoxon p={p:.3g}, Holm p={p_holm:.3g}")

    # McNemar on seed 0, best classical vs best quantum at each size
    # (exact binomial test on the flows where only one of the two models is right)
    for n in sizes:
        an = a[(a.n == n) & (a.seed == 0)]
        if not len(an):
            continue
        cl = an[an.model.isin([c for c in CLASSICAL if c not in ("majority", "stump")])]
        qu = an[~an.model.isin(CLASSICAL)]
        if not len(cl) or not len(qu):
            continue
        bc, bq = cl.loc[cl.f1_macro.idxmax()], qu.loc[qu.f1_macro.idxmax()]
        pc = np.load(f"{common.RESULTS_PATH}/main/pred/{bc.run_id}.npz")["y_pred"]
        pq = np.load(f"{common.RESULTS_PATH}/main/pred/{bq.run_id}.npz")["y_pred"]
        _, y = common.test_set("syn")
        b = int(np.sum((pc == y) & (pq != y)))   # only the classical model is right
        c = int(np.sum((pc != y) & (pq == y)))   # only the quantum model is right
        p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        report.append(f"n={n} seed 0: McNemar {bc.model} vs {bq.model}: b={b} c={c} p={p:.3g}")

    # two-way ANOVA on the QNNs (feature map x variational form). Descriptive only: eta2 is the
    # share of the total sum of squares of the macro F1 that goes to each term.
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    for n in sizes:
        q = a[(a.n == n) & a.model.str.startswith("qnn_")].copy()
        if q.model.nunique() < 4:
            continue
        q["fm"] = q.model.str.extract(r"qnn_(angle|amplitude|zz_cz|zz)_")[0]
        q["ans"] = q.model.str.extract(r"_(two_local_last|two_local|tree_tensor)$")[0]
        fit = smf.ols("f1_macro ~ C(fm) * C(ans)", data=q).fit()
        tab = sm.stats.anova_lm(fit, typ=2)
        tab["eta2"] = tab["sum_sq"] / tab["sum_sq"].sum()
        report.append(f"n={n}: two-way ANOVA on QNN F1m\n{tab.round(4).to_string()}")

    # computation time at n = 8000 (medians over seeds); for the QSVMs, training includes the
    # kernels and the CV over bandwidths
    d = a[a.n == 8000].copy()
    if len(d):
        d["train_s"] = d.fit_s + d.get("kernel_s", 0).fillna(0) if "kernel_s" in d else d.fit_s
        lines = ["\\begin{tabular}{lcc}", "\\hline",
                 "Model & Training (s) & Prediction (s) \\\\", "\\hline"]
        for m in order(d.model.unique()):
            dm = d[d.model == m]
            lines.append(f"{NAMES.get(m, m)} & {dm.train_s.median():.1f} & "
                         f"{dm.predict_s.median():.2f} \\\\")
        lines += ["\\hline", "\\end{tabular}"]
        write("times_8000", "\n".join(lines) + "\n")

    # kernel concentration (off-diagonal mean and variance) and the bandwidths chosen by CV
    k = (a[a.model.str.startswith("qsvm") & a.kernel_offdiag_mean.notna()]
         if "kernel_offdiag_mean" in a else [])
    if len(k):
        report.append("kernel off-diagonal mean/var by model and n:\n" +
                      k.groupby(["model", "n"])[["kernel_offdiag_mean", "kernel_offdiag_var"]]
                      .mean().to_string())
        report.append("chosen bandwidths:\n" + k.assign(bw=k.params.apply(lambda p: p["bandwidth"]))
                      .groupby(["model", "n"]).bw.value_counts().to_string())

# ---- PCA ablation -------------------------------------------------------------
# the ablation has d = 4, 16, 32 and 79 (no PCA); the d = 8 column comes from the main experiment
pca = frame("pca")
if len(main) and len(pca):
    p = pd.concat([pca, main[(main.scenario == "syn") & (main.pca == "8")
                             & main.n.isin(pca.n.unique())]])
    p["d"] = p.pca.replace({"none": "79"}).astype(int)
    for n in sorted(pca.n.unique()):
        # only the models of the ablation at this size (the main experiment adds their d = 8 column)
        pn = p[(p.n == n) & p.model.isin(pca[pca.n == n].model.unique())]
        dims = sorted(pn.d.unique())
        write(f"pca_f1_{n}", table(pn, order(pn.model.unique()), dims, "f1_macro", "d",
                                   [("no PCA" if x == 79 else f"$d={x}$") for x in dims]))

        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        for m in order(pn.model.unique()):
            if m in ("majority",):
                continue
            g = pn[pn.model == m].groupby("d").f1_macro
            if g.ngroups < 2:
                continue   # a model with a single d is a point, not a curve
            style = "-o" if m in CLASSICAL else ("--s" if m.startswith("qsvm") else ":^")
            ax.errorbar(g.mean().index, g.mean(), yerr=g.apply(ci95), fmt=style, ms=3, lw=1, capsize=2,
                        label=NAMES[m])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("PCA components $d$ (79: no PCA)")
        ax.set_ylabel("F1$_{\\mathrm{macro}}$")
        ax.legend(fontsize=5, ncol=2)
        fig.tight_layout()
        fig.savefig(f"{OUT}/figs/pca_{n}.pdf")
        plt.close(fig)

# ---- other scenarios ----------------------------------------------------------
# B (ddos) and C (multi), n = 8000, with d = 8 and d = 16
sc = frame("scenarios")
if len(sc):
    for scen in sc.scenario.unique():
        s = sc[sc.scenario == scen]
        cols = sorted(s.pca.unique(), key=int)
        write(f"scenario_{scen}_f1", table(s, order(s.model.unique()), cols, "f1_macro", "pca",
                                           [f"$d={c}$" for c in cols]))
        write(f"scenario_{scen}_mcc", table(s, order(s.model.unique()), cols, "mcc", "pca",
                                            [f"$d={c}$" for c in cols]))

    # multi-class: recall of each class, averaged over seeds
    m = sc[sc.scenario == "multi"]
    if len(m):
        rec = m.groupby("model").recall_per_class.apply(
            lambda r: np.mean(np.stack(r.to_numpy()), axis=0))
        report.append("multi-class recall per class (" + ", ".join(common.CLASSES) + "):\n" +
                      "\n".join(f"{k}: {np.round(v, 3).tolist()}" for k, v in rec.items()))

# ---- noise -----------------------------------------------------------------------
# shot noise: macro F1 without noise (main experiment, same n) and with S shots
shots = frame("noise_shots")
if len(shots):
    exact = main[(main.scenario == "syn") & (main.pca == "8")]
    rows = []
    for m in order(shots.model.unique()):
        n = shots[shots.model == m].n.iloc[0]
        r = [NAMES.get(m, m), fmt(exact[(exact.model == m) & (exact.n == n)].f1_macro)]
        r += [fmt(shots[(shots.model == m) & (shots.shots == s)].f1_macro)
              for s in sorted(shots.shots.unique())]
        rows.append(" & ".join(r) + " \\\\")
    head = "Model & exact & " + " & ".join(f"$S={s}$" for s in sorted(shots.shots.unique())) + " \\\\"
    write("noise_shots", "\n".join(["\\begin{tabular}{l" + "c" * (1 + shots.shots.nunique()) + "}",
                                    "\\hline", head, "\\hline"]
                                   + rows + ["\\hline", "\\end{tabular}"]) + "\n")

# device noise (FakeFez): one row per model and simulation (noiseless or noisy)
dev = frame("noise_device")
if len(dev):
    lines = ["\\begin{tabular}{lcccc}", "\\hline",
             "Model & Simulation & F1$_{\\mathrm{macro}}$ & MCC & Bal. acc. \\\\", "\\hline"]
    for m in order(dev.model.unique()):
        for noise in ["exact", "device"]:
            r = dev[(dev.model == m) & (dev.noise == noise)]
            if len(r):
                r = r.iloc[0]
                lines.append(f"{NAMES.get(m, m)} & {'noiseless' if noise == 'exact' else 'FakeFez'} & "
                             f"{r.f1_macro:.3f} & {r.mcc:.3f} & {r.balanced_accuracy:.3f} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    write("noise_device", "\n".join(lines) + "\n")
    path = f"{common.RESULTS_PATH}/noise_device/transpiled_FakeFez.json"
    if os.path.exists(path):
        report.append("transpiled circuits (FakeFez): " + open(path).read())

# ---- IBM hardware -------------------------------------------------------------
# results of 40_hardware.py collect; rows: noiseless and ibm_fez for each QNN and kernel
hw_path = f"{common.RESULTS_PATH}/hardware/hardware_ibm_fez.json"
if os.path.exists(hw_path):
    hw = pd.DataFrame(json.load(open(hw_path)))
    tr = json.load(open(f"{common.RESULTS_PATH}/hardware/transpiled_ibm_fez.json"))
    lines = ["\\begin{tabular}{lccccc}", "\\hline",
             "Model & 2-qubit gates & Execution & Bal. acc. & MCC & AUC \\\\", "\\hline"]
    for m in hw.model.unique():
        # gate counts are stored by circuit name: qnn_... or kernel_<feature map>
        key = m if m.startswith("qnn") else "kernel_" + m.split("_", 1)[1]
        for src in ["exact", "hardware"]:
            r = hw[(hw.model == m) & (hw.source == src)].iloc[0]
            gates = tr[key]["two_qubit"] if src == "hardware" else ""
            where = "noiseless" if src == "exact" else "ibm\\_fez"
            lines.append(f"{NAMES.get(m, m)} & {gates} & {where} & "
                         f"{r.balanced_accuracy:.3f} & {r.mcc:.3f} & {r.roc_auc:.3f} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    write("hardware", "\n".join(lines) + "\n")
    # the measured kernels against the exact ones, for the report
    inp = np.load(f"{common.RESULTS_PATH}/hardware/hw_inputs.npz")
    for fm in ["angle", "zz"]:
        k = np.load(f"{common.RESULTS_PATH}/hardware/kernels_ibm_fez_{fm}.npz")
        ex = inp[f"kexact_test_{fm}"]
        report.append(f"hardware kernel {fm}: exact mean {ex.mean():.4f} sd {ex.std():.4f}; ibm_fez mean "
                      f"{k['k_test'].mean():.4f} sd {k['k_test'].std():.4f}; correlation "
                      f"{np.corrcoef(ex.ravel(), k['k_test'].ravel())[0, 1]:.3f}")

# ---- QPU time and cost estimates ------------------------------------------------
# seconds per shot measured on ibm_fez (347 s of QPU time for 1,261,200 shots); 96 USD per minute
SECONDS_PER_SHOT, USD_PER_SECOND, SHOTS = 347 / 1261200, 96 / 60, 1000
if len(main):
    a = main[(main.scenario == "syn") & (main.pca == "8")]
    # predicting one flow with a QSVM needs one kernel entry per support vector
    sv = a[(a.model == "qsvm_zz") & (a.n == 8000)].n_support.median() if "n_support" in a else np.nan
    rows = []
    for n in [800, 8000]:
        rows.append((f"QSVM, training kernel ($n={n}$)", n * (n - 1) // 2))
    rows.append(("QSVM, prediction of one flow", int(sv) if not np.isnan(sv) else 0))
    for n in [800, 8000]:
        # parameter-shift: 1 + 2 x 16 circuits per flow and step, 80 % of n for training, 50 epochs
        rows.append((f"QNN, training ($n={n}$, 50 epochs)", int(0.8 * n) * 33 * 50))
    rows.append(("QNN, prediction of one flow", 1))

    # circuits x 1000 shots x seconds per shot; long times in hours or days
    lines = ["\\begin{tabular}{lrrr}", "\\hline",
             "Task & Circuits & QPU time & Cost (USD) \\\\", "\\hline"]
    for label, circ in rows:
        sec = circ * SHOTS * SECONDS_PER_SHOT
        t = (f"{sec:.2f} s" if sec < 60
             else f"{sec / 3600:.1f} h" if sec < 2 * 86400
             else f"{sec / 86400:.0f} days")
        circ_s = f"{circ:,}".replace(",", "\\,")
        cost = sec * USD_PER_SECOND
        usd = f"{cost:.2f}" if cost < 100 else f"{cost:,.0f}".replace(",", "\\,")
        lines.append(f"{label} & {circ_s} & {t} & {usd} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    write("qpu_cost", "\n".join(lines) + "\n")
    report.append(f"median support vectors QSVM-ZZ n=8000: {sv}")

with open(f"{OUT}/report.txt", "w") as f:
    f.write("\n\n".join(report) + "\n")
print("\n\n".join(report))
