# Checks reported in the revision:
#  1. the kernels of the first version have closed classical expressions
#  2. the ZZ feature map with CZ (first version) produces product states
#  3. light cone: with readout on qubit 0, the two-local QNN only depends on x0 and x1
#  4. PennyLane and Qiskit versions of the circuits give the same numbers
#
# Everything is printed and also written to results/checks.txt, where the numbers quoted in
# the article come from. Random inputs use a fixed seed, so the file is the same on every run.

import numpy as np
import pennylane as qml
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


# 2. entanglement of the two versions of the ZZ feature map: largest entropy of a single
#    qubit, in bits (0 if no qubit is entangled with the rest, 1 for a maximally entangled one)
def max_single_qubit_entropy(state, n):
    out = 0.0
    psi = state.reshape([2] * n)
    for w in range(n):
        # reduced density matrix of qubit w, and its von Neumann entropy
        m = np.moveaxis(psi, w, 0).reshape(2, -1)
        ev = np.clip(np.linalg.eigvalsh(m @ m.conj().T).real, 1e-15, 1)
        out = max(out, float(-(ev * np.log2(ev)).sum()))
    return out


x = np.pi * rng.random((20, 8))   # 20 random inputs, angles in [0, pi]
for fm in ["zz_cz", "zz"]:
    s = circuits.states(fm, x, 8)
    ent = [max_single_qubit_entropy(v, 8) for v in s]
    report(f"{fm}: mean max single-qubit entanglement entropy = {np.mean(ent):.4f} "
           f"(max {np.max(ent):.4f})")


# 3. light cone: derivative of the QNN output with respect to each input feature.
#    circuit(...)[1] is P(1) of the readout; inputs outside its light cone get a derivative
#    of zero (around 1e-17, rounding).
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

with open(common.RESULTS_PATH + "/checks.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
