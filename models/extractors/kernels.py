import math
from dataclasses import dataclass, field

import numpy as np
import pennylane as qml
from sklearn.metrics.pairwise import rbf_kernel


def repeated_amplitude_encoding(n_reapeats: int):
    def circuit(x, wires):
        for i in range(n_reapeats):
            qml.AmplitudeEmbedding(x, wires, pad_with=True, normalize=True)

    return circuit


@dataclass
class KernelFactory:
    data_dim: int
    dev_angle: qml.device = field(init=False)  # pyright: ignore[reportGeneralTypeIssues]
    dev_amp: qml.device = field(init=False)  # pyright: ignore[reportGeneralTypeIssues]

    def __post_init__(self):
        self.dev_angle = qml.device("lightning.qubit", wires=self.data_dim)
        n_wires_amp_emb = math.ceil(math.log(self.data_dim, 2))
        self.dev_amp = qml.device("lightning.qubit", wires=n_wires_amp_emb)

    @property
    def raw_circuits(self):
        return {
            "x_angle": (
                self.dev_angle,
                qml.templates.AngleEmbedding,
                {"rotation": "X"},
            ),
            "y_angle": (
                self.dev_angle,
                qml.templates.AngleEmbedding,
                {"rotation": "Y"},
            ),
            "amplitude": (
                self.dev_amp,
                repeated_amplitude_encoding(n_reapeats=1),
                {},
            ),
            "r2_amplitude": (
                self.dev_amp,
                repeated_amplitude_encoding(n_reapeats=2),
                {},
            ),
            "r3_amplitude": (
                self.dev_amp,
                repeated_amplitude_encoding(n_reapeats=3),
                {},
            ),
            "iqp": (self.dev_angle, qml.IQPEmbedding, {}),
            "r2_iqp": (self.dev_angle, qml.IQPEmbedding, {"n_repeats": 2}),
            "r3_iqp": (self.dev_angle, qml.IQPEmbedding, {"n_repeats": 3}),
            "r4_iqp": (self.dev_angle, qml.IQPEmbedding, {"n_repeats": 4}),
        }

    def _circuit_to_kernel(self, dev, circuit, circuit_params):
        """
        Takes quantum device and circuit as arguments and returns kernel function.
        Source: https://pennylane.ai/demos/tutorial_kernels_module
        """

        @qml.qnode(dev)
        def kernel(x1, x2):
            circuit(x1, wires=dev.wires, **circuit_params)
            qml.adjoint(circuit)(x2, wires=dev.wires, **circuit_params)
            return qml.probs(wires=dev.wires)

        return lambda x1, x2: kernel(x1, x2)[0]

    def _get_pauli_vectors_func(self, dev, circuit, circuit_params):
        """
        Return function that returns Pauli expectation vectors for each input using the given embedding.
        Source: https://pennylane.ai/demos/tutorial_huang_geometric_kernel_difference
        """
        observables = []
        for i in dev.wires:
            observables.extend([qml.PauliX(i), qml.PauliY(i), qml.PauliZ(i)])

        @qml.qnode(dev)
        def pauli_qnode(x):
            circuit(x, wires=dev.wires, **circuit_params)
            return [qml.expval(obs) for obs in observables]

        return lambda X: np.array([pauli_qnode(x) for x in X])

    @property
    def kernels(self):
        """Builds the dictionary with the kernels from all the circuits included in this class."""
        return {
            name: self._circuit_to_kernel(dev, circ, params)
            for name, (dev, circ, params) in self.raw_circuits.items()
        }

    @property
    def pauli_vectors(self):
        """Builds the dictionary with the functions returning Pauli observables (X, Y and Z axis for each local qubit) from all the circuits included in this class."""
        return {
            name: self._get_pauli_vectors_func(dev, circ, params)
            for name, (dev, circ, params) in self.raw_circuits.items()
        }


def classical_rbf_kernel(X, gamma=1.0):
    return rbf_kernel(X, gamma=gamma)


def calculate_gamma(vectors):
    """Use heuristic gamma = 1 / (d * var) for RBF kernel on Pauli space."""
    d = vectors.shape[1]
    var = np.var(vectors)
    return 1.0 / (d * var) if var > 1e-8 else 1.0
