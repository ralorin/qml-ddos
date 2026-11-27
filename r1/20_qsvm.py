# QSVM with fidelity kernels. The kernel matrix is computed from the simulated statevectors
# (equivalent to the compute-uncompute circuit without shot noise). Kernel bandwidth (scale of
# the rotation angles) and C are chosen by 5-fold CV on the training sample. For angle
# embedding with more than 16 features the closed-form expression of the kernel is used
# (exactly the same function).
# With --maps angle_gauss,zz_gauss the same grid trains classical SVMs with the Gaussian
# surrogates of the angle and ZZ kernels (circuits.kernel_closed_form), saved as
# svm_angle_gauss and svm_zz_gauss.
#
# e.g.  python 20_qsvm.py --sizes 800 --maps angle,zz --jobs 16

import argparse

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

import common
import circuits

# same options as 10_classical.py (but --sizes stops at 8000), with --maps instead of --models
parser = argparse.ArgumentParser()
parser.add_argument("--experiment", default="main")
parser.add_argument("--scenario", default="syn")
parser.add_argument("--sizes", default="80,800,8000")
parser.add_argument("--pca", default="8")
parser.add_argument("--seeds", default="0-9")
parser.add_argument("--maps", default="angle,amplitude,zz,zz_cz")
parser.add_argument("--jobs", type=int, default=8)
args = parser.parse_args()

sizes = [int(s) for s in args.sizes.split(",")]
a, b = args.seeds.split("-")
seeds = range(int(a), int(b) + 1)
pca = None if args.pca == "none" else int(args.pca)

SURROGATES = ["angle_gauss", "zz_gauss"]

x_test_raw, y_test = common.test_set(args.scenario)
done = common.done_runs(args.experiment)


def kernels(fm, in_tr, in_test, n_q):
    # training kernel (n x n) and test kernel (n_test x n), as SVC(kernel="precomputed") wants them
    if fm in SURROGATES or (fm == "angle" and n_q > 16):
        return (circuits.kernel_closed_form(fm, in_tr, in_tr),
                circuits.kernel_closed_form(fm, in_test, in_tr))
    s_tr = circuits.states(fm, in_tr, n_q)
    s_test = circuits.states(fm, in_test, n_q)
    return circuits.kernel_from_states(s_tr, s_tr), circuits.kernel_from_states(s_test, s_tr)


for n in sizes:
    for seed in seeds:
        x_tr_raw, y_tr = common.train_set(n, args.scenario, seed)
        xs_tr, xs_test, p_tr, p_test = common.preprocess(x_tr_raw, x_test_raw, pca)
        d = xs_tr.shape[1]

        for fm in args.maps.split(","):
            model_name = ("svm_" if fm in SURROGATES else "qsvm_") + fm
            config = {"scenario": args.scenario, "model": model_name, "n": n, "pca": args.pca,
                      "seed": seed}
            run_id = "_".join(str(config[k]) for k in sorted(config))
            if run_id in done:
                continue
            n_q = circuits.n_qubits(fm, d)
            if fm in ("zz", "zz_cz") and n_q > 16:
                continue   # statevectors above 16 qubits are too large for these samples

            # The inputs are scaled to [0, c pi]. Each bandwidth c gives a different kernel, and C
            # is tuned by CV for each one; the pair with the best CV score is kept. Amplitude
            # embedding normalises its input, so c plays no role there.
            bandwidths = [1.0] if fm == "amplitude" else [0.05, 0.1, 0.25, 0.5, 1.0]
            cv = StratifiedKFold(5, shuffle=True, random_state=seed)

            best = None   # (CV score, c, C, k_tr, k_test, seconds to compute k_tr and k_test)
            with common.Timer() as t_kernel:
                for c in bandwidths:
                    if fm == "amplitude":
                        in_tr, in_test = p_tr, p_test
                    else:
                        in_tr, in_test = c * np.pi * xs_tr, c * np.pi * xs_test
                    with common.Timer() as t_k:
                        k_tr, k_test = kernels(fm, in_tr, in_test, n_q)
                    search = GridSearchCV(SVC(kernel="precomputed"), {"C": [0.1, 1, 10, 100]},
                                          cv=cv, scoring="f1_macro", n_jobs=args.jobs)
                    search.fit(k_tr, y_tr)
                    if best is None or search.best_score_ > best[0]:
                        best = (search.best_score_, c, search.best_params_["C"], k_tr, k_test,
                                t_k.seconds)

            # final model on the whole training sample, with the chosen c and C
            _, c, C, k_tr, k_test, kernel_one_s = best
            with common.Timer() as t_fit:
                model = SVC(kernel="precomputed", C=C).fit(k_tr, y_tr)
            with common.Timer() as t_pred:
                y_pred = model.predict(k_test)
                scores = model.decision_function(k_test)

            # kernel_s is the time of the whole search (kernels and CV for every c); kernel_one_s,
            # the time to compute the two kernels for the chosen c. The mean and variance of the
            # off-diagonal entries show how concentrated the training kernel is.
            off = k_tr[~np.eye(len(k_tr), dtype=bool)]
            result = common.metrics(y_test, y_pred, scores, args.scenario)
            result.update({"params": {"bandwidth": c, "C": C}, "qubits": n_q, "d": d,
                           "kernel_s": t_kernel.seconds, "kernel_one_s": kernel_one_s,
                           "fit_s": t_fit.seconds, "predict_s": t_pred.seconds,
                           "kernel_offdiag_mean": float(off.mean()),
                           "kernel_offdiag_var": float(off.var()),
                           "n_support": int(model.n_support_.sum())})
            common.save_result(args.experiment, config, result, scores, y_pred)
            print(run_id, round(result["f1_macro"], 4), round(result["mcc"], 4), flush=True)
