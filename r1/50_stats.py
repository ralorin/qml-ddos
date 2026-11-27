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
    "svm_angle_gauss": "SVM, surrogate of angle kernel",
    "svm_zz_gauss": "SVM, surrogate of ZZ kernel",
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
# classical SVMs with the Gaussian surrogates of the angle and ZZ kernels. They were added
# after the main comparison, so they are compared only with their own QSVM and are left out
# of the other tests.
SURROGATES = {"svm_angle_gauss": "qsvm_angle", "svm_zz_gauss": "qsvm_zz"}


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
    return (f"{np.nanmean(x):.{digits}f}\\,$\\pm$\\,{np.nanstd(x, ddof=1):.{digits}f}" if len(x) > 1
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
        kind = ("c" if m in CLASSICAL else "s" if m in SURROGATES
                else "k" if m.startswith("qsvm") else "q")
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
        piv = piv.drop(columns=[m for m in SURROGATES if m in piv])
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
            p_holm = min(1.0, max(pp * (k - j) for j, (_, _, pp) in enumerate(pvals[:i + 1])))
            report.append(f"n={n}: best classical {best} vs {q}: mean diff F1m={dm:+.4f}, "
                          f"Wilcoxon p={p:.3g}, Holm p={p_holm:.3g}")

    # McNemar on seed 0, best classical vs best quantum at each size
    # (exact binomial test on the flows where only one of the two models is right)
    for n in sizes:
        an = a[(a.n == n) & (a.seed == 0)]
        if not len(an):
            continue
        cl = an[an.model.isin([c for c in CLASSICAL if c not in ("majority", "stump")])]
        qu = an[~an.model.isin(CLASSICAL) & ~an.model.isin(list(SURROGATES))]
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

    # each QSVM against its classical surrogate: paired Wilcoxon over seeds and agreement
    # of the predictions on the test flows
    for n in sizes:
        for sur, qsvm in SURROGATES.items():
            pair = a[(a.n == n) & a.model.isin([sur, qsvm])].pivot_table(index="seed", columns="model",
                                                                          values="f1_macro").dropna()
            if pair.shape[1] < 2:
                continue
            diff = pair[qsvm] - pair[sur]
            p = stats.wilcoxon(pair[qsvm], pair[sur]).pvalue if np.any(diff != 0) else 1.0
            agree = []
            for seed in pair.index:
                ids = [a[(a.n == n) & (a.model == m) & (a.seed == seed)].run_id.iloc[0]
                       for m in (qsvm, sur)]
                preds = [np.load(f"{common.RESULTS_PATH}/main/pred/{i}.npz")["y_pred"] for i in ids]
                agree.append(np.mean(preds[0] == preds[1]))
            report.append(f"n={n}: {qsvm} {pair[qsvm].mean():.4f} vs {sur} {pair[sur].mean():.4f}: "
                          f"mean diff {diff.mean():+.4f}, Wilcoxon p={p:.3g}; same prediction on "
                          f"{100 * np.mean(agree):.2f} % of the test flows "
                          f"(min over seeds {100 * np.min(agree):.2f} %)")

    # angle QNNs: <Z_r> = cos(x_r) B (check 8 in 01_checks.py) and x_r = c pi z_r, so p = 1/2
    # on the plane z_r = 1/(2c) whatever the parameters. Below, the agreement of each trained
    # model with a threshold on that plane alone, on the common test set; which side is
    # predicted as attack depends on the parameters, hence the max.
    x_test_syn, _ = common.test_set("syn")
    agree = {}
    for n in sizes:
        for seed in sorted(a.seed.unique()):
            runs_ns = a[(a.n == n) & (a.seed == seed)
                        & a.model.isin(["qnn_angle_two_local", "qnn_angle_tree_tensor",
                                        "qnn_angle_two_local_last"])]
            if not len(runs_ns):
                continue
            # same preprocessing as in the run, to get the scaled test features z
            x_tr, _ = common.train_set(n, "syn", int(seed))
            _, xs_test, _, _ = common.preprocess(x_tr, x_test_syn, 8)
            for _, run in runs_ns.iterrows():
                r = 7 if run.model.endswith("last") else 0   # readout qubit
                rule = xs_test[:, r] >= 1 / (2 * run.params["bandwidth"])
                pred = np.load(f"{common.RESULTS_PATH}/main/pred/{run.run_id}.npz")["y_pred"].astype(bool)
                agree.setdefault(run.model, []).append(max(np.mean(pred == rule), np.mean(pred != rule)))
    for m, v in agree.items():
        report.append(f"{m}: predictions equal to a threshold at z_r = 1/(2c) on "
                      f"{100 * np.mean(v):.2f} % of the test flows "
                      f"on average (min {100 * np.min(v):.2f} %, {len(v)} runs)")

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
    # training and test kernels and the CV over bandwidths, and prediction only the SVM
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
        # QSVMs against the best classical model (without the reference rules), paired over seeds
        for d_ in cols:
            sd_ = s[s.pca == d_]
            piv = sd_.pivot_table(index="seed", columns="model", values="f1_macro").dropna(axis=1)
            classical = [c for c in piv.columns if c in CLASSICAL and c not in ("majority", "stump")]
            best = piv[classical].mean().idxmax()
            pvals = []
            for q in [c for c in piv.columns if c.startswith("qsvm")]:
                diff = piv[best] - piv[q]
                pvals.append((q, diff.mean(),
                              stats.wilcoxon(piv[best], piv[q]).pvalue if np.any(diff != 0) else 1.0))
            pvals.sort(key=lambda t: t[2])
            for i, (q, dm, p) in enumerate(pvals):
                # Holm, as in the main experiment
                p_holm = min(1.0, max(pp * (len(pvals) - j)
                                      for j, (_, _, pp) in enumerate(pvals[:i + 1])))
                report.append(f"scenario {scen}, d={d_}: best classical {best} vs {q}: "
                              f"mean diff F1m={dm:+.4f}, Wilcoxon p={p:.3g}, Holm p={p_holm:.3g}")

    # multi-class: recall of each class, averaged over seeds and over d = 8 and 16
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

# device noise (FakeFez): one row per model, bandwidth and simulation (noiseless or noisy).
# For the kernels, the spread (s.d.) of the test kernel and its correlation with the exact one.
dev = frame("noise_device")
if len(dev):
    if "bandwidth" not in dev:
        dev["bandwidth"] = np.nan
    lines = ["\\begin{tabular}{lccccccc}", "\\hline",
             "Model & $c$ & Simulation & s.d. & Corr. & "
             "F1$_{\\mathrm{macro}}$ & MCC & Bal. acc. \\\\", "\\hline"]
    for m in order(dev.model.unique()):
        dm = dev[dev.model == m]
        cv_c = None
        if m.startswith("qsvm"):
            # the first run used the bandwidth chosen by CV (seed 0, n = 8000) and did not store
            # it; the runs with fixed bandwidths did
            cv_c = main[(main.scenario == "syn") & (main.pca == "8") & (main.model == m)
                        & (main.n == 8000) & (main.seed == 0)].params.iloc[0]["bandwidth"]
            dm = dm.assign(bandwidth=dm.bandwidth.fillna(cv_c))
        for c in sorted(dm.bandwidth.unique()) if cv_c is not None else [None]:
            dc = dm if c is None else dm[dm.bandwidth == c]
            # kernels saved by 30_noise.py, named after its tags (e.g. kernels_angle_c1.npz)
            k = None
            if c is not None:
                tag = m[5:] if c == cv_c else f"{m[5:]}_c{c:g}"
                kpath = f"{common.RESULTS_PATH}/noise_device/kernels_{tag}.npz"
                k = np.load(kpath) if os.path.exists(kpath) else None
            for noise in ["exact", "device"]:
                r = dc[dc.noise == noise]
                if not len(r):
                    continue
                r = r.iloc[0]
                sd, corr = "", ""
                if k is not None:
                    kt = k["exact_test"] if noise == "exact" else k["device_test"]
                    sd = f"{kt.std():.3f}"
                    if noise == "device":
                        corr = f"{np.corrcoef(k['exact_test'].ravel(), kt.ravel())[0, 1]:.2f}"
                c_txt = f"{c:g}" if (c is not None and noise == "exact") else ""
                lines.append(f"{NAMES.get(m, m)} & {c_txt} & "
                             f"{'noiseless' if noise == 'exact' else 'FakeFez'} & "
                             f"{sd} & {corr} & {r.f1_macro:.3f} & {r.mcc:.3f} & "
                             f"{r.balanced_accuracy:.3f} \\\\")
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
    inp = np.load(f"{common.RESULTS_PATH}/hardware/hw_inputs.npz")
    lines = ["\\begin{tabular}{lcccccc}", "\\hline",
             "Model & 2-qubit gates & Execution & Corr. & Bal. acc. & MCC & AUC \\\\", "\\hline"]
    qnns = [m for m in hw.model.unique() if m.startswith("qnn")]
    qsvms = sorted(m for m in hw.model.unique() if m.startswith("qsvm"))
    for m in qnns + qsvms:
        if m.startswith("qsvm"):
            # correlation between the measured and the exact entries of the test kernel
            name = m[5:]
            k = np.load(f"{common.RESULTS_PATH}/hardware/kernels_ibm_fez_{name}.npz")["k_test"]
            ex = inp[f"kexact_test_{name}"]
            corr = np.corrcoef(ex.ravel(), k.ravel())[0, 1]
            label = f"QSVM, {MAPS[name.split('_')[0]]}, $c={float(inp[f'bandwidth_{name}']):g}$"
            report.append(f"hardware kernel {name}: exact mean {ex.mean():.4f} sd {ex.std():.4f}; "
                          f"ibm_fez mean {k.mean():.4f} sd {k.std():.4f}; correlation {corr:.3f}")
            key = "kernel_" + name
        else:
            # correlation between the measured and the exact output probabilities
            bits = np.load(f"{common.RESULTS_PATH}/hardware/bits_ibm_fez_{m}.npy")
            p_hw = (bits[..., 0] & 1).mean(axis=-1)
            corr = np.corrcoef(inp["exact_" + m[4:]], p_hw)[0, 1]
            label, key = NAMES.get(m, m), m
        for src in ["exact", "hardware"]:
            r = hw[(hw.model == m) & (hw.source == src)].iloc[0]
            gates = tr[key]["two_qubit"] if src == "hardware" else ""
            where = "noiseless" if src == "exact" else "ibm\\_fez"
            c_txt = f"{corr:.2f}" if src == "hardware" else ""
            lines.append(f"{label} & {gates} & {where} & {c_txt} & "
                         f"{r.balanced_accuracy:.3f} & {r.mcc:.3f} & {r.roc_auc:.3f} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    write("hardware", "\n".join(lines) + "\n")

# ---- QPU time and cost estimates ------------------------------------------------
# seconds per shot measured on ibm_fez (490 s of QPU time for the 1,772,400 shots of all our
# runs, as reported by IBM Quantum; the logs print 0 for job.usage()) and a price of 96 USD
# per minute
SECONDS_PER_SHOT, USD_PER_SECOND, SHOTS = 490 / 1772400, 96 / 60, 1000
if len(main):
    a = main[(main.scenario == "syn") & (main.pca == "8")]
    # predicting one flow with a QSVM needs one kernel entry per support vector
    sv = a[(a.model == "qsvm_zz") & (a.n == 8000)].n_support.median() if "n_support" in a else np.nan
    rows = []
    for n in [800, 8000]:
        rows.append((f"QSVM, training kernel ($n={n}$)", n * (n - 1) // 2))
    rows.append(("QSVM, prediction of one flow", int(sv) if not np.isnan(sv) else 0))
    for n in [800, 8000]:
        # parameter-shift: 1 + 2 x 16 circuits per training flow and epoch, 80 % of n for
        # training, 50 epochs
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
