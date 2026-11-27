# PennyLane circuits: feature maps, the two variational forms of the first version, the QNN
# as a function that torch can differentiate, and the fidelity kernels, either from simulated
# statevectors or from their classical expressions. qcircuits.py has the Qiskit versions.

import numpy as np
import pennylane as qml
import torch

from qcircuits import readout_wires, n_params

# Feature maps -------------------------------------------------------------
# Inputs are rotation angles (batched over the first axis), except for amplitude
# embedding, which takes the centred PCA vector as in the first version.

def angle_embedding(x, wires):
    # R_X(x_i) on qubit i
    qml.AngleEmbedding(x, wires=wires, rotation="X")


def zz_feature_map(x, wires, gate=qml.CNOT):
    # Havlicek et al. (2019), one repetition, all pairs: H and R_Z(2 x_i) on every qubit, then
    # for each pair i < j a phase 2 (pi - x_i)(pi - x_j) on Z_i Z_j, written as CNOT, R_Z, CNOT.
    # x[..., i] so that the same code works for one input or a batch.
    n = len(wires)
    for i in range(n):
        qml.Hadamard(wires[i])
        qml.RZ(2.0 * x[..., i], wires=wires[i])
    for i in range(n):
        for j in range(i + 1, n):
            gate(wires=[wires[i], wires[j]])
            qml.RZ(2.0 * (np.pi - x[..., i]) * (np.pi - x[..., j]), wires=wires[j])
            gate(wires=[wires[i], wires[j]])


def zz_feature_map_cz(x, wires):
    # version used in the first submission: with CZ the three gates are diagonal,
    # CZ-RZ-CZ = RZ and the state is a product state (no entanglement)
    zz_feature_map(x, wires, gate=qml.CZ)


def amplitude_embedding(x, wires):
    # the state is x / |x|, padded with zeros up to 2^n amplitudes
    qml.AmplitudeEmbedding(x, wires=wires, pad_with=0.0, normalize=True)


FEATURE_MAPS = {"angle": angle_embedding, "zz": zz_feature_map,
                "zz_cz": zz_feature_map_cz, "amplitude": amplitude_embedding}


def n_qubits(feature_map, n_features, ansatz=None):
    # one qubit per feature, except amplitude embedding, which needs ceil(log2 d)
    if feature_map == "amplitude":
        n = int(np.ceil(np.log2(n_features)))
        if ansatz == "tree_tensor":
            n = 2 ** int(np.ceil(np.log2(n)))   # tree tensor needs 2^k qubits
        return n
    return n_features


# Variational forms (same as the first version) ---------------------------
# theta holds n_params(ansatz, n) angles: 2n for two-local, 2n - 1 for the tree tensor.

def two_local(theta, wires):
    # R_Y on every qubit, a chain of CNOTs (0-1, 1-2, ...), and R_Y again (one repetition)
    n = len(wires)
    for i in range(n):
        qml.RY(theta[i], wires=wires[i])
    for i in range(n - 1):
        qml.CNOT(wires=[wires[i], wires[i + 1]])
    for i in range(n):
        qml.RY(theta[n + i], wires=wires[i])


def tree_tensor(theta, wires):
    # R_Y on every qubit, then log2(n) levels; at level r, qubit s 2^r + 2^(r-1) is joined to
    # qubit s 2^r with a CNOT and an R_Y, so the last level ends on qubit 0
    n = len(wires)
    k = int(np.log2(n))
    t = 0
    for i in range(n):
        qml.RY(theta[t], wires=wires[i])
        t += 1
    for r in range(1, k + 1):
        for s in range(2 ** (k - r)):
            qml.CNOT(wires=[wires[s * 2 ** r + 2 ** (r - 1)], wires[s * 2 ** r]])
            qml.RY(theta[t], wires=wires[s * 2 ** r])
            t += 1


# two_local reads qubit 0, as in the first version; in the variational form its light cone
# only contains qubits 0 and 1. two_local_last reads the last qubit, whose light cone is the
# whole register.
ANSATZE = {"two_local": two_local, "two_local_last": two_local, "tree_tensor": tree_tensor}


def qnn(feature_map, ansatz, n, n_classes=2):
    """Returns f(inputs, theta) -> probabilities of the readout. Binary: [P(0), P(1)] of the
    readout qubit, from <Z>. Up to 11 qubits default.qubit with backpropagation; from 12
    lightning.qubit with adjoint differentiation (same exact gradients, much faster there)."""
    readout = readout_wires(ansatz, n, n_classes)
    big = n >= 12
    dev = qml.device("lightning.qubit" if big else "default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="adjoint" if big else "backprop")
    def circuit(inputs, theta):
        FEATURE_MAPS[feature_map](inputs, list(range(n)))
        ANSATZE[ansatz](theta, list(range(n)))
        if n_classes == 2:
            return qml.expval(qml.PauliZ(readout[0]))
        # multi-class: probabilities of the last ceil(log2 K) qubits
        # (nets.QNN keeps the first K and renormalises them)
        return qml.probs(wires=readout)

    if n_classes > 2:
        return circuit

    def probs(inputs, theta):
        # <Z> = P(0) - P(1)
        p1 = (1 - circuit(inputs, theta)) / 2
        return torch.stack([1 - p1, p1], dim=-1)

    return probs


# Kernels -------------------------------------------------------------------

def states(feature_map, x, n):
    # statevectors of the feature map for every row of x, shape (len(x), 2^n), complex64.
    # Small circuits go through default.qubit in batches; from 12 qubits lightning.qubit,
    # one sample at a time, is much faster (same states)
    dev = qml.device("default.qubit" if n < 12 else "lightning.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(inputs):
        FEATURE_MAPS[feature_map](inputs, list(range(n)))
        return qml.state()

    if n >= 12:
        return np.array([circuit(v) for v in x]).astype(np.complex64)
    # batches of at most 2^22 amplitudes, to keep memory in check
    chunk = max(1, 2 ** 22 // 2 ** n)
    out = [np.asarray(circuit(x[i:i + chunk])).reshape(-1, 2 ** n)
           for i in range(0, len(x), chunk)]
    return np.concatenate(out).astype(np.complex64)


def kernel_from_states(sa, sb):
    # k(a, b) = |<phi(a)|phi(b)>|^2, i.e. the probability of |0...0> in the
    # compute-uncompute circuit of the first version, without shot noise
    return np.abs(sa.conj() @ sb.T) ** 2


def kernel_closed_form(feature_map, a, b, chunk=256):
    """Classical expressions of the angle, amplitude and ZZ-CZ kernels; they give the same
    numbers as the circuits (the ZZ map with CNOT has none). angle_gauss and zz_gauss are
    not exact: they are the classical surrogates of the angle and ZZ kernels."""
    if feature_map in ("angle_gauss", "zz_gauss"):
        # angle: prod cos^2(d_i / 2) ~ exp(-|d|^2 / 4).
        # ZZ, one repetition: <phi(a)|phi(b)> is the mean over random bit strings of
        # exp(i * phase difference), and if that phase is close to Gaussian,
        # |mean|^2 ~ exp(-variance), where the variance is the squared distance between the
        # circuit angles of a and b (see zz_angles)
        if feature_map == "angle_gauss":
            fa, fb, s = a, b, 0.25
        else:
            fa, fb, s = zz_angles(a), zz_angles(b), 1.0
        # squared distances |fa - fb|^2 for every pair, without building the differences
        d2 = (fa ** 2).sum(axis=1)[:, None] + (fb ** 2).sum(axis=1)[None, :] - 2 * fa @ fb.T
        return np.exp(-s * np.clip(d2, 0, None))
    if feature_map == "amplitude":
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
        return (a @ b.T) ** 2

    # angle and ZZ-CZ give product states, so the kernel is the product over qubits of
    # cos^2(difference of angles / 2); ZZ-CZ needs the phase of each qubit first
    if feature_map == "zz_cz":
        a, b = zz_cz_phases(a), zz_cz_phases(b)
    elif feature_map != "angle":
        raise ValueError(feature_map)
    k = np.empty((len(a), len(b)))
    for i in range(0, len(a), chunk):
        # chunk rows of a at a time: d has shape (chunk, len(b), number of qubits)
        d = a[i:i + chunk, None, :] - b[None, :, :]
        # product over qubits as exp(sum of logs); 1e-300 avoids log(0) when two angles
        # differ by exactly pi
        k[i:i + chunk] = np.exp(np.sum(np.log(np.cos(d / 2) ** 2 + 1e-300), axis=2))
    return k


def zz_angles(x):
    # angles of the ZZ map: x_i on each qubit and (pi - x_i)(pi - x_j) on each pair i < j.
    # The state is exp(-i sum_k angle_k P_k)|+...+>, with P_k = Z_i or Z_i Z_j
    i, j = np.triu_indices(x.shape[1], 1)
    return np.hstack([x, (np.pi - x[:, i]) * (np.pi - x[:, j])])


def zz_cz_phases(x):
    # phase that qubit j accumulates in the CZ version of the ZZ feature map:
    # 2 x_j from its own R_Z plus 2 (pi - x_i)(pi - x_j) for every i < j
    n = x.shape[1]
    phi = 2 * x.copy()
    for j in range(n):
        for i in range(j):
            phi[:, j] += 2 * (np.pi - x[:, i]) * (np.pi - x[:, j])
    return phi
