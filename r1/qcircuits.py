# Qiskit versions of the circuits in circuits.py, used for the noisy simulations
# and for the runs on IBM hardware. Only depends on qiskit and numpy, so that the
# IBM runs can be launched from a machine without PennyLane or torch.
# Checks 4 and 7 in 01_checks.py compare them with the PennyLane ones.

import numpy as np
from qiskit import QuantumCircuit, ClassicalRegister
from qiskit.circuit import ParameterVector


def readout_wires(ansatz, n, n_classes=2):
    # qubits measured at the end: qubit 0 (two_local, tree_tensor) or the last one
    # (two_local_last); with K > 2 classes, the last ceil(log2 K) qubits
    if n_classes > 2:
        k = int(np.ceil(np.log2(n_classes)))
        return list(range(n - k, n))
    return [n - 1] if ansatz == "two_local_last" else [0]


def n_params(ansatz, n):
    return 2 * n if ansatz.startswith("two_local") else 2 * n - 1


def feature_map(name, x):
    # name is "angle", "zz" or "zz_cz" (any other name gets the CZ version; there is no
    # amplitude embedding here)
    n = len(x)
    qc = QuantumCircuit(n)
    if name == "angle":
        for i in range(n):
            qc.rx(x[i], i)
        return qc

    for i in range(n):
        qc.h(i)
        qc.rz(2.0 * x[i], i)
    for i in range(n):
        for j in range(i + 1, n):
            if name == "zz":
                qc.cx(i, j)
                qc.rz(2.0 * (np.pi - x[i]) * (np.pi - x[j]), j)
                qc.cx(i, j)
            else:
                qc.cz(i, j)
                qc.rz(2.0 * (np.pi - x[i]) * (np.pi - x[j]), j)
                qc.cz(i, j)
    return qc


def ansatz_circuit(name, theta, n):
    # two_local and two_local_last are the same circuit; only the measured qubit changes
    qc = QuantumCircuit(n)
    if name.startswith("two_local"):
        for i in range(n):
            qc.ry(theta[i], i)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        for i in range(n):
            qc.ry(theta[n + i], i)
    else:
        # tree tensor, same gate order as circuits.tree_tensor
        k = int(np.log2(n))
        t = 0
        for i in range(n):
            qc.ry(theta[t], i)
            t += 1
        for r in range(1, k + 1):
            for s in range(2 ** (k - r)):
                qc.cx(s * 2 ** r + 2 ** (r - 1), s * 2 ** r)
                qc.ry(theta[t], s * 2 ** r)
                t += 1
    return qc


def kernel_circuit(name, n):
    """Compute-uncompute circuit with two parameter vectors, measured on all qubits.
    The probability of reading all zeros is the kernel entry |<phi(b)|phi(a)>|^2."""
    a = ParameterVector("a", n)
    b = ParameterVector("b", n)
    qc = feature_map(name, a)
    qc.compose(feature_map(name, b).inverse(), inplace=True)
    qc.measure_all()
    return qc, a, b


def qnn_circuit(fm, ansatz, n, theta):
    # theta are the trained values (plain numbers); only the inputs x stay as parameters.
    # The readout goes to its own one-bit register, "out", easy to find in the results.
    x = ParameterVector("x", n)
    qc = feature_map(fm, x)
    qc.compose(ansatz_circuit(ansatz, theta, n), inplace=True)
    qc.add_register(ClassicalRegister(1, "out"))
    qc.measure(readout_wires(ansatz, n)[0], 0)
    return qc, x


def two_qubit_count(qc):
    # cz is the native two-qubit gate of the Heron devices (ibm_fez); ecr and cx for others
    return int(sum(v for k, v in qc.count_ops().items() if k in ("cz", "ecr", "cx")))


def values_for(qc, named):
    """Parameter values in the order expected by the (transpiled) circuit.
    named maps parameter names, e.g. 'a[3]', to 1-d arrays."""
    return np.stack([named[p.name] for p in qc.parameters], axis=1)
