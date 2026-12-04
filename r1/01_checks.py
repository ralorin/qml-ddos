# Checks reported in the revision:
#  1. the kernels of the first version have closed classical expressions
#  2. the ZZ feature map with CZ (first version) produces product states
#  3. light cone: with readout on qubit 0 and angle embedding (or ZZ-CZ), the two-local QNN
#     only depends on x0 and x1
#  4. PennyLane and Qiskit versions of the circuits give the same numbers
#  5. the ZZ kernel with one repetition can be estimated classically by sampling bit strings
#  6. how close the classical surrogates (angle_gauss, zz_gauss) are to the exact kernels
#  7. PennyLane and Qiskit for the two-local QNN of the first version, which 30_noise.py
#     also runs with the noise model
#  8. angle embedding: <Z_r> is cos(x_r) times a function of the other inputs
#     (r = readout qubit)
#
# Everything is printed and also written to results/checks.txt, where the numbers quoted in
# the article come from. Random inputs use a fixed seed, so the file is the same on every run.

import itertools
import os

import numpy as np
import torch

import common
import circuits
import qcircuits

rng = np.random.default_rng(0)
lines = []


def report(*args):
    line = " ".join(str(a) for a in args)
    print(line, flush=True)
    lines.append(line)


# 1. closed forms
#    random angles in [0, pi] for angle and ZZ-CZ; amplitude embedding gets random Gaussian
#    vectors of 2^(n/2) entries, i.e. n/2 qubits
for n in [4, 8, 16]:
    xa = np.pi * rng.random((40, n))
    xb = np.pi * rng.random((30, n))
    for fm in ["angle", "zz_cz"]:
        k_circ = circuits.kernel_from_states(circuits.states(fm, xa, n), circuits.states(fm, xb, n))
        k_closed = circuits.kernel_closed_form(fm, xa, xb)
        report(f"closed form {fm} n={n}: max |diff| = {np.max(np.abs(k_circ - k_closed)):.2e}")

    pa, pb = rng.normal(size=(40, 2 ** (n // 2))), rng.normal(size=(30, 2 ** (n // 2)))
    nq = n // 2
    k_circ = circuits.kernel_from_states(circuits.states("amplitude", pa, nq),
                                         circuits.states("amplitude", pb, nq))
    k_closed = circuits.kernel_closed_form("amplitude", pa, pb)
    report(f"closed form amplitude {nq} qubits: "
           f"max |diff| = {np.max(np.abs(k_circ - k_closed)):.2e}")


# 2. entanglement of the two versions of the ZZ feature map, with angles in [0, pi] (c = 1)
#    and in [0, 0.05 pi]: entropy of each qubit in bits, 0 for a qubit that is not entangled
#    with the rest and 1 for a maximally entangled one
def single_qubit_entropies(state, n):
    out = []
    psi = state.reshape([2] * n)
    for w in range(n):
        # reduced density matrix of qubit w, and its von Neumann entropy
        m = np.moveaxis(psi, w, 0).reshape(2, -1)
        ev = np.clip(np.linalg.eigvalsh(m @ m.conj().T).real, 1e-15, 1)
        out.append(float(-(ev * np.log2(ev)).sum()))
    return out


u = rng.random((20, 8))
for c in [1.0, 0.05]:
    for fm in ["zz_cz", "zz"]:
        s = circuits.states(fm, c * np.pi * u, 8)
        ent = np.array([single_qubit_entropies(v, 8) for v in s])
        report(f"{fm} c={c}: single-qubit entanglement entropy, mean {ent.mean():.4f}, "
               f"min {ent.min():.4f}, max {ent.max():.4f}")


# 3. light cone: derivative of the QNN output with respect to each input feature.
#    circuit(...)[1] is P(1) of the readout; inputs outside its light cone get a derivative
#    of zero (1e-17 to 1e-16, rounding).
for fm in ["angle", "zz_cz", "zz"]:
    for ansatz in ["two_local", "two_local_last", "tree_tensor"]:
        circuit = circuits.qnn(fm, ansatz, 8)
        theta = torch.tensor(2 * np.pi * rng.random(circuits.n_params(ansatz, 8)))
        grads = []
        for _ in range(20):
            xin = torch.tensor(np.pi * rng.random(8), requires_grad=True)
            circuit(xin, theta)[1].backward()
            grads.append(np.abs(xin.grad.numpy()))
        g = np.mean(grads, axis=0)
        report(f"light cone {fm:6s} {ansatz:15s} mean |d p / d x_i| =",
               np.array2string(g, precision=4))


# 4. PennyLane vs Qiskit (exact statevectors). The models are trained with PennyLane, and the
#    noise model and ibm_fez run the Qiskit circuits, so both must give the same numbers.
from qiskit.quantum_info import Statevector

for fm in ["angle", "zz"]:
    xa, xb = np.pi * rng.random(8), np.pi * rng.random(8)

    # kernel: probability of |0...0> in the compute-uncompute circuit
    qc, a, b = qcircuits.kernel_circuit(fm, 8)
    qc = qc.remove_final_measurements(inplace=False)
    p0 = Statevector(qc.assign_parameters({a: xa, b: xb})).probabilities()[0]
    k = circuits.kernel_from_states(circuits.states(fm, xa[None], 8),
                                    circuits.states(fm, xb[None], 8))[0, 0]
    report(f"qiskit vs pennylane kernel {fm}: {p0:.8f} {k:.8f}")

    # QNN: P(1) of the readout qubit, with random parameters
    for ansatz in ["two_local_last", "tree_tensor"]:
        theta = 2 * np.pi * rng.random(circuits.n_params(ansatz, 8))
        qc, xp = qcircuits.qnn_circuit(fm, ansatz, 8, theta)
        qc = qc.remove_final_measurements(inplace=False)
        r = qcircuits.readout_wires(ansatz, 8)[0]
        p1_q = Statevector(qc.assign_parameters({xp: xa})).probabilities([r])[1]
        p1_p = circuits.qnn(fm, ansatz, 8)(torch.tensor(xa), torch.tensor(theta))[1].item()
        report(f"qiskit vs pennylane qnn {fm} {ansatz}: {p1_q:.8f} {p1_p:.8f}")


# 5. ZZ map with one repetition: the state is exp(-i sum_k F_k(x) P_k)|+...+>, with
#    F = circuits.zz_angles and P_k = Z_i or Z_i Z_j, so <phi(a)|phi(b)> is the mean over the
#    2^n bit strings z of exp(i w(z).(F(a) - F(b))), where w(z) = (z_i, z_i z_j) with z_i = +-1.
#    Averaging over all 2^n strings gives the exact kernel; averaging over M random strings
#    gives a classical estimate, compared here with M shots of the circuit.
def zz_overlap(a, b, z):
    i, j = np.triu_indices(len(a), 1)
    w = np.hstack([z, z[:, i] * z[:, j]])
    f = circuits.zz_angles(np.stack([a, b]))
    return np.exp(1j * w @ (f[0] - f[1])).mean()


all_z = 1.0 - 2 * np.array(list(itertools.product([0, 1], repeat=8)))   # the 256 strings, as +-1
M = 1024   # random bit strings for the classical estimate, and shots for the circuit
for c in [0.05, 1.0]:
    xa, xb = c * np.pi * rng.random((200, 8)), c * np.pi * rng.random((200, 8))
    sa, sb = circuits.states("zz", xa, 8), circuits.states("zz", xb, 8)
    exact = np.abs(np.sum(sa.conj() * sb, axis=1)) ** 2
    k_all = np.array([abs(zz_overlap(a, b, all_z)) ** 2 for a, b in zip(xa, xb)])
    k_mc = np.array([abs(zz_overlap(a, b, rng.choice([-1.0, 1.0], size=(M, 8)))) ** 2
                     for a, b in zip(xa, xb)])
    k_shots = rng.binomial(M, np.clip(exact, 0, 1)) / M
    report(f"zz kernel c={c}: all bit strings, max |diff| = {np.max(np.abs(k_all - exact)):.2e}; "
           f"mean |error| with {M} random bit strings = {np.mean(np.abs(k_mc - exact)):.4f}, "
           f"with {M} shots = {np.mean(np.abs(k_shots - exact)):.4f}")


# 6. classical surrogates against the exact kernels, on the first 300 flows (80 benign,
#    220 SYN) of the training sample with n = 800 and seed 0 (scenario A, d = 8). Only
#    off-diagonal entries are compared: the diagonal is 1 in both.
x_raw, _ = common.train_set(800, "syn", 0)
z, _, _, _ = common.preprocess(x_raw, x_raw[:10], 8)   # only the training part is needed
z = z[:300]
off = ~np.eye(len(z), dtype=bool)
for c in [0.05, 0.1, 0.25, 0.5, 1.0]:
    for fm in ["angle", "zz"]:
        s = circuits.states(fm, c * np.pi * z, 8)
        k = circuits.kernel_from_states(s, s)[off]
        g = circuits.kernel_closed_form(fm + "_gauss", c * np.pi * z, c * np.pi * z)[off]
        report(f"surrogate {fm:5s} c={c}: mean kernel {k.mean():.3f}, "
               f"mean |diff| {np.mean(np.abs(k - g)):.4f}, "
               f"correlation {np.corrcoef(k, g)[0, 1]:.4f}")


# 7. PennyLane vs Qiskit, two-local read on the first qubit
for fm in ["angle", "zz"]:
    xa = np.pi * rng.random(8)
    theta = 2 * np.pi * rng.random(circuits.n_params("two_local", 8))
    qc, xp = qcircuits.qnn_circuit(fm, "two_local", 8, theta)
    qc = qc.remove_final_measurements(inplace=False)
    p1_q = Statevector(qc.assign_parameters({xp: xa})).probabilities([0])[1]
    p1_p = circuits.qnn(fm, "two_local", 8)(torch.tensor(xa), torch.tensor(theta))[1].item()
    report(f"qiskit vs pennylane qnn {fm} two_local: {p1_q:.8f} {p1_p:.8f}")


# 8. With angle embedding, the gates after the embedding are R_Y and CNOT and the readout qubit
#    is always the control (two_local) or always the target (two_local_last, tree_tensor) of its
#    CNOTs, so in the Heisenberg picture its Pauli factor stays in {X, Z}. Since <X> = 0 after
#    R_X(x)|0>, <Z_r> = cos(x_r) B(other inputs, theta): the output is exactly 1/2 at
#    x_r = pi/2, and <Z_r> / cos(x_r) does not depend on x_r.
#    Below, x_r is set to pi/2, 0.3 and 2.1 on the same 50 random inputs.
for ansatz in ["two_local", "two_local_last", "tree_tensor"]:
    circuit = circuits.qnn("angle", ansatz, 8)
    r = qcircuits.readout_wires(ansatz, 8)[0]
    theta = torch.tensor(2 * np.pi * rng.random(circuits.n_params(ansatz, 8)))
    x = np.pi * rng.random((50, 8))
    z = {}   # x_r -> <Z_r> = 1 - 2 P(1)
    for xr in [np.pi / 2, 0.3, 2.1]:
        x[:, r] = xr
        with torch.no_grad():
            z[xr] = (1 - 2 * circuit(torch.tensor(x), theta)[..., 1]).numpy()
    ratio_diff = np.max(np.abs(z[0.3] / np.cos(0.3) - z[2.1] / np.cos(2.1)))
    report(f"angle {ansatz:15s} readout {r}: "
           f"max |<Z_r>| at x_r = pi/2 = {np.max(np.abs(z[np.pi / 2])):.1e}; "
           f"max change of <Z_r>/cos(x_r) between x_r = 0.3 and 2.1 = {ratio_diff:.1e}")

os.makedirs(common.RESULTS_PATH, exist_ok=True)   # this job can run before any other
with open(common.RESULTS_PATH + "/checks.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
