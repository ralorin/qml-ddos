# Effect of noise on the quantum models (syn scenario, 8 PCA components).
#  shots:  finite number of measurements, no device noise. QSVM: kernel entries are
#          estimated as Binomial(S, k)/S and the SVM is retrained on the noisy kernel.
#          QNN: the trained circuit is evaluated with S shots.
#  device: Qiskit Aer with the noise model of an IBM Heron device (FakeFez by default),
#          after transpiling the circuits to its native gates and connectivity.
#          --bandwidths cv uses the bandwidth chosen by CV in the main experiment; fixed values
#          (e.g. --bandwidths 0.25,1 --no_qnn) evaluate the kernels on the same flows with
#          other bandwidths.
#
# Both parts read the results of the main experiment (bandwidths and trained QNN parameters),
# so they can only run after 20_qsvm.py and 21_qnn.py.

import argparse
import json

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

import common
import circuits
import qcircuits

parser = argparse.ArgumentParser()
parser.add_argument("--part", choices=["shots", "device"], default="shots")
parser.add_argument("--n", type=int, default=800)             # training size (shots part)
parser.add_argument("--seeds", default="0-9")                 # the device part only uses the first
parser.add_argument("--backend", default="FakeFez")           # fake backend from qiskit_ibm_runtime
parser.add_argument("--n_kernel", type=int, default=300)      # train and test size, device-noise QSVM
parser.add_argument("--n_qnn_test", type=int, default=2000)   # test flows, device-noise QNNs
parser.add_argument("--maps", default="angle,zz")             # kernels of the device part
parser.add_argument("--bandwidths", default="cv")             # "cv" or a list such as 0.25,1
parser.add_argument("--no_qnn", action="store_true")          # device part: kernels only
parser.add_argument("--jobs", type=int, default=16)
args = parser.parse_args()

a, b = args.seeds.split("-")
seeds = range(int(a), int(b) + 1)
SHOTS = [128, 1024, 8192]
experiment = "noise_" + args.part

x_test_raw, y_test = common.test_set("syn")

MAIN = common.load_results("main")


def main_run(model, n, seed):
    # the run of the main experiment (syn, d = 8) for this model, size and seed
    for r in MAIN:
        if (r["scenario"] == "syn" and r["model"] == model and r["n"] == n and r["pca"] == "8"
                and r["seed"] == seed):
            return r
    raise KeyError((model, n, seed))


def fit_svc(k_tr, y_tr, seed):
    # same C grid and CV as in 20_qsvm.py; the bandwidth is already fixed here
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    search = GridSearchCV(SVC(kernel="precomputed"), {"C": [0.1, 1, 10, 100]}, cv=cv,
                          scoring="f1_macro", n_jobs=args.jobs).fit(k_tr, y_tr)
    return search.best_estimator_


def noisy_train_kernel(k, shots, rng):
    # each pair is one circuit; the diagonal is also estimated (its exact value is 1).
    # Only the upper triangle is sampled and then mirrored, so the kernel stays symmetric.
    est = rng.binomial(shots, np.clip(np.triu(k), 0, 1)) / shots
    return np.triu(est) + np.triu(est, 1).T


def stratified_subset(y, size, rng):
    # size flows with the usual 10 % benign / 90 % attack split
    idx = []
    for label in [0, 1]:
        pool = np.flatnonzero(y == label)
        k = round(size * (common.BENIGN_FRACTION if label == 0 else 1 - common.BENIGN_FRACTION))
        idx.append(rng.choice(pool, k, replace=False))
    return np.sort(np.concatenate(idx))


if args.part == "shots":
    import torch
    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        x_tr_raw, y_tr = common.train_set(args.n, "syn", seed)
        xs_tr, xs_test, p_tr, p_test = common.preprocess(x_tr_raw, x_test_raw, 8)

        # QSVMs: exact kernels with the bandwidth of the main run, then S-shot estimates of
        # every entry (training and test), and a new SVM trained on the noisy kernel
        for fm in ["angle", "zz"]:
            c = main_run("qsvm_" + fm, args.n, seed)["params"]["bandwidth"]
            s_tr = circuits.states(fm, c * np.pi * xs_tr, 8)
            s_test = circuits.states(fm, c * np.pi * xs_test, 8)
            k_tr, k_test = (circuits.kernel_from_states(s_tr, s_tr),
                            circuits.kernel_from_states(s_test, s_tr))
            for shots in SHOTS:
                kn_tr = noisy_train_kernel(k_tr, shots, rng)
                kn_test = rng.binomial(shots, np.clip(k_test, 0, 1)) / shots
                model = fit_svc(kn_tr, y_tr, seed)
                y_pred = model.predict(kn_test)
                result = common.metrics(y_test, y_pred, model.decision_function(kn_test), "syn")
                config = {"model": "qsvm_" + fm, "n": args.n, "seed": seed, "shots": shots}
                common.save_result(experiment, config, result)
                print(config, round(result["f1_macro"], 4), flush=True)

        # QNNs: the trained models of the main run, no retraining. The exact P(1) of each test
        # flow is replaced by the fraction of ones in S shots, and the threshold stays at 1/2.
        for fm in ["angle", "zz", "amplitude"]:
            for ansatz in ["two_local", "two_local_last", "tree_tensor"]:
                model_name = f"qnn_{fm}_{ansatz}"
                try:
                    run = main_run(model_name, args.n, seed)
                except KeyError:
                    continue
                inputs = (p_test if fm == "amplitude"
                          else run["params"]["bandwidth"] * np.pi * xs_test)
                circuit = circuits.qnn(fm, ansatz, run["qubits"])
                with torch.no_grad():
                    p = circuit(torch.tensor(inputs), torch.tensor(run["theta"]))[..., 1].numpy()
                for shots in SHOTS:
                    p_hat = rng.binomial(shots, np.clip(p, 0, 1)) / shots
                    result = common.metrics(y_test, (p_hat >= 0.5).astype(int), p_hat, "syn")
                    config = {"model": model_name, "n": args.n, "seed": seed, "shots": shots}
                    common.save_result(experiment, config, result)
                    print(config, round(result["f1_macro"], 4), flush=True)

else:
    from qiskit import transpile
    from qiskit_aer.noise import NoiseModel
    from qiskit_aer.primitives import SamplerV2
    import qiskit_ibm_runtime.fake_provider as fake_provider

    # density-matrix simulation with the noise model of the device (gate errors, readout
    # errors, relaxation); the simulator seed is fixed so that the shots can be reproduced
    backend = getattr(fake_provider, args.backend)()
    noise = NoiseModel.from_backend(backend)
    sampler = SamplerV2(options={
        "backend_options": {"noise_model": noise, "method": "density_matrix",
                            "max_parallel_threads": args.jobs},
        "run_options": {"seed_simulator": 7}})
    shots = 1024

    def measured_bits(template, values):
        # packed bits, shape (parameter sets, shots, bytes)
        # (5000 parameter sets per call, to keep the memory of the sampler bounded)
        out = []
        for i in range(0, len(values), 5000):
            data = sampler.run([(template, values[i:i + 5000])], shots=shots).result()[0].data
            bits = getattr(data, template.cregs[0].name)
            out.append(bits.array.reshape(-1, shots, bits.array.shape[-1]))
        return np.concatenate(out)

    def zero_probability(template, values):
        # all qubits measured in |0>: estimate of the kernel entry
        return (measured_bits(template, values).sum(axis=2) == 0).mean(axis=1)

    def one_probability(template, values):
        # the QNN register has a single bit: one byte per shot, and the readout is its lowest bit
        return (measured_bits(template, values)[:, :, 0] & 1).mean(axis=1)

    seed = seeds[0]
    rng = np.random.default_rng(2000 + seed)
    x_tr_raw, y_tr = common.train_set(8000, "syn", seed)
    xs_tr, xs_test, _, _ = common.preprocess(x_tr_raw, x_test_raw, 8)
    info = {}   # depth and gate counts of the transpiled circuits

    # QSVM: small kernel, same subset sizes for the exact and the noisy version
    i_tr = stratified_subset(y_tr, args.n_kernel, rng)
    i_te = stratified_subset(y_test, args.n_kernel, rng)
    # the QNN test flows are drawn here as well, so that they do not change
    i_q = stratified_subset(y_test, args.n_qnn_test, rng)
    kernel_runs = [(fm, bw) for fm in args.maps.split(",") for bw in args.bandwidths.split(",")]
    for fm, bw in kernel_runs:
        c = main_run("qsvm_" + fm, 8000, seed)["params"]["bandwidth"] if bw == "cv" else float(bw)
        tag = fm if bw == "cv" else f"{fm}_c{bw}"
        x1, x2 = c * np.pi * xs_tr[i_tr], c * np.pi * xs_test[i_te]

        # a single transpiled circuit serves every kernel entry; only the parameter values change
        qc, pa, pb = qcircuits.kernel_circuit(fm, 8)
        t = transpile(qc, backend, optimization_level=3, seed_transpiler=0)
        ops = t.count_ops()
        info["kernel_" + tag] = {
            "depth": t.depth(),
            "two_qubit": int(sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx"))),
            "ops": {k: int(v) for k, v in ops.items()}}
        order = [p.name for p in t.parameters]

        def values(u, v):
            # rows of u go to the parameters a[i], rows of v to b[i], in the order of t.parameters
            named = {**{f"a[{i}]": u[:, i] for i in range(8)},
                     **{f"b[{i}]": v[:, i] for i in range(8)}}
            return np.stack([named[nm] for nm in order], axis=1)

        # training kernel: upper triangle with the diagonal (each entry measured once), then
        # mirrored; test kernel: every (test, training) pair
        iu, ju = np.triu_indices(len(x1))
        k_tr = np.zeros((len(x1), len(x1)))
        k_tr[iu, ju] = zero_probability(t, values(x1[iu], x1[ju]))
        k_tr = k_tr + np.triu(k_tr, 1).T
        ii, jj = np.meshgrid(np.arange(len(x2)), np.arange(len(x1)), indexing="ij")
        k_test = zero_probability(t, values(x2[ii.ravel()], x1[jj.ravel()])).reshape(len(x2), len(x1))

        # the same SVM procedure on the exact kernels of the same flows, for comparison
        s1, s2 = circuits.states(fm, x1, 8), circuits.states(fm, x2, 8)
        exact_tr, exact_test = (circuits.kernel_from_states(s1, s1),
                                circuits.kernel_from_states(s2, s1))
        for label, (ktr, kte) in {"exact": (exact_tr, exact_test), "device": (k_tr, k_test)}.items():
            model = fit_svc(ktr, y_tr[i_tr], seed)
            y_pred = model.predict(kte)
            result = common.metrics(y_test[i_te], y_pred, model.decision_function(kte), "syn")
            off = ktr[~np.eye(len(ktr), dtype=bool)]
            result.update({"kernel_offdiag_mean": float(off.mean()),
                           "kernel_offdiag_var": float(off.var()),
                           "kernel_mae_vs_exact": float(np.mean(np.abs(ktr - exact_tr)))})
            config = {"model": "qsvm_" + fm, "noise": label, "backend": args.backend,
                      "n": args.n_kernel, "seed": seed}
            if bw != "cv":
                config["bandwidth"] = c
            common.save_result(experiment, config, result)
            print(config, round(result["f1_macro"], 4), result["kernel_mae_vs_exact"], flush=True)
        # both kernels are saved; 50_stats.py takes the spread and the correlation from them
        np.savez_compressed(f"{common.RESULTS_PATH}/{experiment}/kernels_{tag}.npz",
                            device_tr=k_tr, exact_tr=exact_tr,
                            device_test=k_test, exact_test=exact_test,
                            y_tr=y_tr[i_tr], y_test=y_test[i_te])

    # QNN: models trained without noise (n = 8000), evaluated on a test subset
    import torch
    for fm in [] if args.no_qnn else ["angle", "zz"]:
        for ansatz in ["two_local", "two_local_last", "tree_tensor"]:
            run = main_run(f"qnn_{fm}_{ansatz}", 8000, seed)
            theta = np.array(run["theta"])
            qc, xp = qcircuits.qnn_circuit(fm, ansatz, 8, theta)
            t = transpile(qc, backend, optimization_level=3, seed_transpiler=0)
            ops = t.count_ops()
            info[f"qnn_{fm}_{ansatz}"] = {"depth": t.depth(), "two_qubit": int(sum(
                v for k, v in ops.items() if k in ("cz", "ecr", "cx")))}

            # P(1) of the readout with the noise model, and without noise on the same flows;
            # the inputs go in the order of the parameters of the transpiled circuit (x[i] -> column i)
            order = [p.name for p in t.parameters]
            xin = run["params"]["bandwidth"] * np.pi * xs_test[i_q]
            vals = np.stack([xin[:, int(nm[2:-1])] for nm in order], axis=1)
            p_dev = one_probability(t, vals)
            with torch.no_grad():
                p_exact = circuits.qnn(fm, ansatz, 8)(torch.tensor(xin),
                                                      torch.tensor(theta))[..., 1].numpy()
            for label, p in {"exact": p_exact, "device": p_dev}.items():
                result = common.metrics(y_test[i_q], (p >= 0.5).astype(int), p, "syn")
                result["mean_abs_dp"] = float(np.mean(np.abs(p - p_exact)))
                config = {"model": f"qnn_{fm}_{ansatz}", "noise": label, "backend": args.backend,
                          "n": len(i_q), "seed": seed}
                common.save_result(experiment, config, result)
                print(config, round(result["f1_macro"], 4), flush=True)

    # keep what earlier runs wrote in this file
    path = f"{common.RESULTS_PATH}/{experiment}/transpiled_{args.backend}.json"
    try:
        with open(path) as f:
            info = {**json.load(f), **info}
    except FileNotFoundError:
        pass
    with open(path, "w") as f:
        json.dump(info, f, indent=1)
