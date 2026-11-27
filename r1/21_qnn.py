# QNNs: feature map + variational form, trained with Adam and early stopping
# (20 % of the training sample). Simulated with default.qubit and backpropagation
# (lightning.qubit and adjoint differentiation from 12 qubits), which give the same
# gradients as parameter-shift without shot noise.
#
# e.g.  python 21_qnn.py --sizes 8000 --maps angle --seeds 0-4
#       python 21_qnn.py --sizes 80,800,8000 --maps zz_cz   (ZZ map of the first version)

import argparse

import numpy as np

import common
import circuits
import nets

# the first five options as in 10_classical.py, then the feature maps, variational forms
# and learning rates
parser = argparse.ArgumentParser()
parser.add_argument("--experiment", default="main")
parser.add_argument("--scenario", default="syn")
parser.add_argument("--sizes", default="80,800,8000,80000")
parser.add_argument("--pca", default="8")
parser.add_argument("--seeds", default="0-9")
parser.add_argument("--maps", default="angle,amplitude,zz")
parser.add_argument("--ansatze", default="two_local,two_local_last,tree_tensor")
parser.add_argument("--lrs", default="0.01,0.1")
args = parser.parse_args()

sizes = [int(s) for s in args.sizes.split(",")]
a, b = args.seeds.split("-")
seeds = range(int(a), int(b) + 1)
pca = None if args.pca == "none" else int(args.pca)
n_classes = len(common.CLASSES) if args.scenario == "multi" else 2

x_test_raw, y_test = common.test_set(args.scenario)
done = common.done_runs(args.experiment)

for n in sizes:
    for seed in seeds:
        x_tr_raw, y_tr = common.train_set(n, args.scenario, seed)
        xs_tr, xs_test, p_tr, p_test = common.preprocess(x_tr_raw, x_test_raw, pca)
        d = xs_tr.shape[1]

        for fm in args.maps.split(","):
            for ansatz in args.ansatze.split(","):
                config = {"scenario": args.scenario, "model": f"qnn_{fm}_{ansatz}", "n": n,
                          "pca": args.pca, "seed": seed}
                run_id = "_".join(str(config[k]) for k in sorted(config))
                if run_id in done:
                    continue
                n_q = circuits.n_qubits(fm, d, ansatz)
                if ansatz == "tree_tensor" and n_q & (n_q - 1):
                    continue   # not a power of two
                if n_q > 16:
                    continue   # training above 16 qubits (PCA 32 or none) is out of reach here
                circuit = circuits.qnn(fm, ansatz, n_q, n_classes)
                n_theta = circuits.n_params(ansatz, n_q)
                # scale c of the rotation angles, as for the QSVMs but with its own grid; it is
                # chosen together with the learning rate (amplitude embedding normalises its
                # input, so the scale does not matter there)
                bandwidths = [1.0] if fm == "amplitude" else [0.5, 1.0, 1.5]

                # every (c, learning rate) pair is trained from the same initial parameters
                # (they depend only on the seed); the lowest validation loss wins
                best = None   # (model, validation loss, lr, epochs run, c)
                with common.Timer() as t_fit:
                    for c in bandwidths:
                        in_tr = p_tr if fm == "amplitude" else c * np.pi * xs_tr
                        for lr in [float(v) for v in args.lrs.split(",")]:
                            model, loss, history = nets.fit(
                                lambda: nets.QNN(circuit, n_theta, n_classes, seed), in_tr, y_tr,
                                n_classes, lr, seed, is_prob=True, max_epochs=100, patience=10)
                            if best is None or loss < best[1]:
                                best = (model, loss, lr, len(history), c)
                model, _, lr, epochs, c = best
                in_test = p_test if fm == "amplitude" else c * np.pi * xs_test

                with common.Timer() as t_pred:
                    y_pred, scores = nets.predict(model, in_test, n_classes, is_prob=True)

                # theta (the trained parameters) is stored too: 30_noise.py and 40_hardware.py
                # run the same models with shot noise, the noise model and on ibm_fez
                result = common.metrics(y_test, y_pred, scores, args.scenario)
                result.update({"params": {"lr": lr, "epochs": epochs, "bandwidth": c},
                               "qubits": n_q, "d": d, "n_theta": n_theta,
                               "fit_s": t_fit.seconds, "predict_s": t_pred.seconds,
                               "theta": model.theta.detach().numpy().tolist()})
                common.save_result(args.experiment, config, result, scores, y_pred)
                print(run_id, round(result["f1_macro"], 4), round(result["mcc"], 4), flush=True)
