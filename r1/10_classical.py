# Classical baselines. Hyperparameters are chosen with 5-fold stratified CV on the
# training sample only (sklearn models). The torch models use early stopping on 20 % of it,
# and the same split picks the learning rate.
# The test set is the fixed one from the testing day.
#
# e.g.  python 10_classical.py --sizes 800 --seeds 0-9 --models lr,svm --jobs 16

import argparse

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import common
import nets

parser = argparse.ArgumentParser()
parser.add_argument("--experiment", default="main")         # results go to results/<experiment>
parser.add_argument("--scenario", default="syn")            # syn, ddos or multi
parser.add_argument("--sizes", default="80,800,8000,80000")  # training flows
parser.add_argument("--pca", default="8")                   # PCA components, or "none"
parser.add_argument("--seeds", default="0-9")               # first-last, both included
parser.add_argument("--models", default="majority,stump,lr,svm,rf,xgb,mlp,mlp_small,cnn,lstm")
parser.add_argument("--jobs", type=int, default=8)          # cores for the grid search
args = parser.parse_args()

sizes = [int(s) for s in args.sizes.split(",")]
a, b = args.seeds.split("-")
seeds = range(int(a), int(b) + 1)
pca = None if args.pca == "none" else int(args.pca)
n_classes = len(common.CLASSES) if args.scenario == "multi" else 2

# sklearn models tuned by grid search (macro F1 in 5-fold CV)
GRIDS = {
    "lr": (LogisticRegression(max_iter=5000), {"C": [0.01, 0.1, 1, 10, 100]}),
    "svm": (SVC(kernel="rbf"), {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.1, 1, 10]}),
    "rf": (RandomForestClassifier(n_estimators=300),
           {"max_depth": [None, 10, 20], "min_samples_leaf": [1, 5]}),
    "xgb": (XGBClassifier(n_estimators=300, tree_method="hist", n_jobs=1),
            {"max_depth": [3, 6], "learning_rate": [0.05, 0.1, 0.3]}),
}
# torch models, built from (input size d, number of outputs k); see nets.py
TORCH_MODELS = {
    "mlp": lambda d, k: nets.MLP(d, k),
    "mlp_small": lambda d, k: nets.MLP(d, k, hidden=(2,)),   # about as many weights as the QNNs
    "cnn": lambda d, k: nets.CNN1D(d, k),
    "lstm": lambda d, k: nets.LSTMNet(d, k),
}

x_test_raw, y_test = common.test_set(args.scenario)
done = common.done_runs(args.experiment)

for n in sizes:
    for seed in seeds:
        # one training sample per (n, seed), shared by all the models below
        x_tr_raw, y_tr = common.train_set(n, args.scenario, seed)
        xs_tr, xs_test, _, _ = common.preprocess(x_tr_raw, x_test_raw, pca)
        d = xs_tr.shape[1]

        for name in args.models.split(","):
            config = {"scenario": args.scenario, "model": name, "n": n, "pca": args.pca,
                      "seed": seed}
            run_id = "_".join(str(config[k]) for k in sorted(config))   # same id as save_result
            if run_id in done:
                continue

            best_params = {}
            with common.Timer() as t_fit:
                if name == "majority":
                    model = DummyClassifier(strategy="most_frequent").fit(xs_tr, y_tr)
                elif name == "stump":
                    model = DecisionTreeClassifier(max_depth=1, random_state=seed).fit(xs_tr, y_tr)
                elif name in GRIDS:
                    estimator, grid = GRIDS[name]
                    if "random_state" in estimator.get_params():
                        estimator.set_params(random_state=seed)
                    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
                    search = GridSearchCV(estimator, grid, cv=cv, scoring="f1_macro",
                                          n_jobs=args.jobs)
                    search.fit(xs_tr, y_tr)
                    model, best_params = search.best_estimator_, search.best_params_
                    best_params["refit_s"] = search.refit_time_
                else:
                    # torch: one output (a logit) for binary problems, one per class otherwise;
                    # the learning rate with the lowest validation loss is kept
                    k = 1 if n_classes == 2 else n_classes
                    best_loss = np.inf
                    for lr in [1e-3, 1e-2]:
                        m, loss, _ = nets.fit(lambda: TORCH_MODELS[name](d, k), xs_tr, y_tr,
                                              n_classes, lr, seed)
                        if loss < best_loss:
                            model, best_loss, best_params = m, loss, {"lr": lr}

            # scores for the AUC: decision values when the model has them, probabilities otherwise
            with common.Timer() as t_pred:
                if name in TORCH_MODELS:
                    y_pred, scores = nets.predict(model, xs_test, n_classes)
                else:
                    y_pred = model.predict(xs_test)
                    if hasattr(model, "decision_function"):
                        scores = model.decision_function(xs_test)
                    else:
                        proba = model.predict_proba(xs_test)
                        scores = proba[:, 1] if n_classes == 2 else proba
                    if n_classes == 2 and np.ndim(scores) > 1:
                        scores = scores[:, -1]

            result = common.metrics(y_test, y_pred, scores, args.scenario)
            result.update({"params": best_params, "fit_s": t_fit.seconds,
                           "predict_s": t_pred.seconds, "d": d})
            common.save_result(args.experiment, config, result, scores, y_pred)
            print(run_id, round(result["f1_macro"], 4), round(result["mcc"], 4), flush=True)
