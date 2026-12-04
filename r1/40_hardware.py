# Small validation on IBM hardware (Open plan, 10 min of QPU per 28 days).
#   prepare (cluster): inputs of the circuits, trained parameters and exact values -> hw_inputs.npz
#   run (local machine with the IBM account): transpile, submit in batch mode, save the bits
#   collect:        metrics from the hardware bits, compared with the exact values
#
# QNN: models trained without noise (syn, n = 8000, 8 PCA components, seed 0), evaluated on
#      250 test flows (125 attack, 125 benign) with 1000 shots.
# QSVM: 24 training and 24 test flows (12 + 12); the 276 training pairs i < j and the 576
#       (test, training) pairs, 300 shots each. First session: bandwidth chosen by CV for
#       seed 0 (c = 0.05 for both kernels). Second session, on the same flows: c = 1, the value
#       chosen most often for the angle kernel with 8000 flows.
#
# The three steps read and write their files in --folder, which is copied between the
# cluster and the local machine.

import argparse
import json
import os

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("step", choices=["prepare", "run", "collect"])
parser.add_argument("--backend", default="ibm_fez")
parser.add_argument("--folder", default="hardware")
parser.add_argument("--dry", action="store_true", help="transpile and estimate time, do not submit")
parser.add_argument("--only", default=None, help="names of the circuits to submit, e.g. kernel_angle_c1")
args = parser.parse_args()

QNN_MODELS = [("angle", "tree_tensor"), ("zz", "tree_tensor"), ("angle", "two_local_last")]
# name: (feature map, bandwidth); None is the bandwidth chosen by CV
KERNELS = {"angle": ("angle", None), "zz": ("zz", None),
           "angle_c1": ("angle", 1.0), "zz_c1": ("zz", 1.0)}
QNN_SHOTS, KERNEL_SHOTS = 1000, 300
os.makedirs(args.folder, exist_ok=True)

if args.step == "prepare":
    # runs where the results of the main experiment are (the cluster); needs torch and PennyLane
    import torch
    import common
    import circuits

    seed = 0
    rng = np.random.default_rng(42)
    x_test_raw, y_test = common.test_set("syn")
    x_tr_raw, y_tr = common.train_set(8000, "syn", seed)
    xs_tr, xs_test, _, _ = common.preprocess(x_tr_raw, x_test_raw, 8)

    def balanced(y, k):
        # indices of k flows of each class, sorted
        return np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), k, replace=False)
                                       for c in [0, 1]]))

    # the runs of the main experiment for this seed and n = 8000, by model name
    runs = {r["model"]: r for r in common.load_results("main")
            if r["scenario"] == "syn" and r["n"] == 8000 and r["pca"] == "8" and r["seed"] == seed}

    # QNNs: scaled inputs, trained parameters and the exact P(1) of each test flow
    out = {}
    i_q = balanced(y_test, 125)
    out["qnn_y"] = y_test[i_q]
    for fm, ansatz in QNN_MODELS:
        run = runs[f"qnn_{fm}_{ansatz}"]
        theta = np.array(run["theta"])
        x = run["params"]["bandwidth"] * np.pi * xs_test[i_q]
        out[f"theta_{fm}_{ansatz}"], out[f"qnn_x_{fm}_{ansatz}"] = theta, x
        with torch.no_grad():
            p = circuits.qnn(fm, ansatz, 8)(torch.tensor(x), torch.tensor(theta))[..., 1].numpy()
        out[f"exact_{fm}_{ansatz}"] = p

    # kernels: the same 12 + 12 training and test flows for every bandwidth
    i_tr, i_te = balanced(y_tr, 12), balanced(y_test, 12)
    out["kernel_y_tr"], out["kernel_y_test"] = y_tr[i_tr], y_test[i_te]
    for name, (fm, c) in KERNELS.items():
        if c is None:
            c = runs["qsvm_" + fm]["params"]["bandwidth"]
        x1, x2 = c * np.pi * xs_tr[i_tr], c * np.pi * xs_test[i_te]
        out[f"bandwidth_{name}"] = c
        out[f"kx_tr_{name}"], out[f"kx_test_{name}"] = x1, x2
        s1, s2 = circuits.states(fm, x1, 8), circuits.states(fm, x2, 8)
        out[f"kexact_tr_{name}"] = circuits.kernel_from_states(s1, s1)
        out[f"kexact_test_{name}"] = circuits.kernel_from_states(s2, s1)

    # the circuits already run on hardware must keep exactly the same inputs
    old_path = f"{args.folder}/hw_inputs.npz"
    if os.path.exists(old_path):
        old = np.load(old_path)
        for key in old.files:
            if not np.allclose(old[key], out[key]):
                raise SystemExit(f"{key} differs from the inputs used before")
        print("same inputs as before for", len(old.files), "arrays")
    np.savez(f"{args.folder}/hw_inputs.npz", **out)
    print("saved", f"{args.folder}/hw_inputs.npz")

elif args.step == "run":
    # only needs qiskit and qiskit_ibm_runtime. The IBM token is the one saved in the local
    # Qiskit account (QiskitRuntimeService.save_account); it is never written in this repository.
    from qiskit import transpile
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Batch
    import qcircuits

    data = dict(np.load(f"{args.folder}/hw_inputs.npz"))
    service = QiskitRuntimeService()
    backend = service.backend(args.backend)
    pubs, names, info = [], [], {}   # one pub (circuit, parameter values, shots) per QNN or kernel

    for fm, ansatz in QNN_MODELS:
        qc, _ = qcircuits.qnn_circuit(fm, ansatz, 8, data[f"theta_{fm}_{ansatz}"])
        t = transpile(qc, backend, optimization_level=3, seed_transpiler=0)
        x = data[f"qnn_x_{fm}_{ansatz}"]
        vals = qcircuits.values_for(t, {f"x[{i}]": x[:, i] for i in range(8)})
        pubs.append((t, vals, QNN_SHOTS))
        names.append(f"qnn_{fm}_{ansatz}")
        info[names[-1]] = {"depth": t.depth(), "two_qubit": qcircuits.two_qubit_count(t),
                           "layout": t.layout.final_index_layout() if t.layout else None}

    for name, (fm, _) in KERNELS.items():
        qc, _, _ = qcircuits.kernel_circuit(fm, 8)
        t = transpile(qc, backend, optimization_level=3, seed_transpiler=0)
        x1, x2 = data[f"kx_tr_{name}"], data[f"kx_test_{name}"]
        # training pairs i < j (the diagonal is 1 and is not measured), then every
        # (test, training) pair; collect rebuilds the two matrices in the same order
        iu, ju = np.triu_indices(len(x1), k=1)
        ii, jj = np.meshgrid(np.arange(len(x2)), np.arange(len(x1)), indexing="ij")
        u = np.concatenate([x1[iu], x2[ii.ravel()]])
        v = np.concatenate([x1[ju], x1[jj.ravel()]])
        named = {**{f"a[{i}]": u[:, i] for i in range(8)},
                 **{f"b[{i}]": v[:, i] for i in range(8)}}
        pubs.append((t, qcircuits.values_for(t, named), KERNEL_SHOTS))
        names.append("kernel_" + name)
        info[names[-1]] = {"depth": t.depth(), "two_qubit": qcircuits.two_qubit_count(t),
                           "circuits": len(u)}

    if args.only:
        keep = [i for i, name in enumerate(names) if name in args.only.split(",")]
        pubs, names = [pubs[i] for i in keep], [names[i] for i in keep]
        info = {name: info[name] for name in names}

    # check the QPU time before spending it (--dry stops here)
    total_shots = sum(len(p[1]) * p[2] for p in pubs)
    info["total_shots"] = int(total_shots)
    info["estimated_seconds"] = 2 * len(pubs) + 0.00035 * total_shots   # IBM's rule of thumb
    print(json.dumps(info, indent=1))
    if args.dry:
        raise SystemExit

    def update_json(path, new):
        # several submissions: keep what earlier ones wrote
        old = json.load(open(path)) if os.path.exists(path) else {}
        with open(path, "w") as f:
            json.dump({**old, **new}, f, indent=1)

    info.pop("total_shots")
    info.pop("estimated_seconds")
    update_json(f"{args.folder}/transpiled_{args.backend}.json", info)

    # one job per pub inside a batch; the job ids are saved before waiting for the results
    with Batch(backend=backend) as batch:
        sampler = SamplerV2(mode=batch)
        jobs = [sampler.run([pub]) for pub in pubs]
        ids = {name: job.job_id() for name, job in zip(names, jobs)}
        update_json(f"{args.folder}/jobs_{args.backend}.json", ids)
        print(ids)
        for name, job in zip(names, jobs):
            res = job.result()[0].data
            # QNN circuits write to the "out" register, the kernels to "meas" (measure_all)
            arr = getattr(res, "out" if name.startswith("qnn") else "meas").array
            np.save(f"{args.folder}/bits_{args.backend}_{name}.npy", arr)
            print(name, arr.shape, "usage", job.usage(), flush=True)

else:
    import common
    data = dict(np.load(f"{args.folder}/hw_inputs.npz"))
    rows = []

    # QNNs: P(1) from the hardware bits against the exact values computed in prepare
    for fm, ansatz in QNN_MODELS:
        name = f"qnn_{fm}_{ansatz}"
        arr = np.load(f"{args.folder}/bits_{args.backend}_{name}.npy")
        # one byte per shot, and the readout is its lowest bit (as in 30_noise.py)
        p_hw = (arr[..., 0] & 1).mean(axis=-1)
        y = data["qnn_y"]
        for label, p in {"exact": data[f"exact_{fm}_{ansatz}"], "hardware": p_hw}.items():
            m = common.metrics(y, (p >= 0.5).astype(int), p, "syn")
            m["mean_abs_dp"] = float(np.mean(np.abs(p - data[f"exact_{fm}_{ansatz}"])))
            rows.append({"model": name, "source": label, **m})

    # QSVMs: the measured kernels against the exact ones. C is fixed at 1 (no CV with
    # 24 training flows), and the same SVM is fitted on both.
    from sklearn.svm import SVC
    for name in KERNELS:
        path = f"{args.folder}/bits_{args.backend}_kernel_{name}.npy"
        if not os.path.exists(path):
            continue   # this kernel has not been run yet

        # p0: fraction of shots with all 8 bits at 0, one value per circuit, in the order used by run
        arr = np.load(path)
        p0 = (arr.reshape(arr.shape[0], arr.shape[1], -1).sum(axis=2) == 0).mean(axis=1)
        x1, x2 = data[f"kx_tr_{name}"], data[f"kx_test_{name}"]
        n1, n2 = len(x1), len(x2)
        iu, ju = np.triu_indices(n1, k=1)
        k_tr = np.eye(n1)
        k_tr[iu, ju] = p0[:len(iu)]
        k_tr[ju, iu] = p0[:len(iu)]
        k_test = p0[len(iu):].reshape(n2, n1)

        y_tr, y_te = data["kernel_y_tr"], data["kernel_y_test"]
        for label, (ktr, kte) in {"exact": (data[f"kexact_tr_{name}"], data[f"kexact_test_{name}"]),
                                  "hardware": (k_tr, k_test)}.items():
            model = SVC(kernel="precomputed", C=1).fit(ktr, y_tr)
            m = common.metrics(y_te, model.predict(kte), model.decision_function(kte), "syn")
            # error of the test kernel here (30_noise.py uses the training kernel)
            m["kernel_mae_vs_exact"] = float(np.mean(np.abs(kte - data[f"kexact_test_{name}"])))
            rows.append({"model": "qsvm_" + name, "source": label,
                         "bandwidth": float(data[f"bandwidth_{name}"]), **m})
        np.savez(f"{args.folder}/kernels_{args.backend}_{name}.npz", k_tr=k_tr, k_test=k_test)

    with open(f"{args.folder}/hardware_{args.backend}.json", "w") as f:
        json.dump(rows, f, indent=1)
    for r in rows:
        print(r["model"], r["source"], round(r["balanced_accuracy"], 3), round(r["mcc"], 3),
              round(r.get("roc_auc", np.nan), 3))
