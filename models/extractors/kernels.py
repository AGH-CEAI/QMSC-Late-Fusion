import math
from dataclasses import dataclass, field
from functools import partial

import pennylane as qml
import pennylane.numpy as np
from sklearn.metrics.pairwise import rbf_kernel

# pyright: reportAttributeAccessIssue=false


def repeated_amplitude_encoding(x, wires, n_repeats=1):
    for _ in range(n_repeats):
        qml.AmplitudeEmbedding(x, wires=wires, pad_with=True, normalize=True)


@dataclass
class KernelFactory:
    data_dim: int
    dev_angle: qml.device = field(init=False)  # pyright: ignore[reportGeneralTypeIssues]
    dev_amp: qml.device = field(init=False)  # pyright: ignore[reportGeneralTypeIssues]

    def __post_init__(self):
        self.dev_angle = qml.device("lightning.qubit", wires=self.data_dim)
        n_wires_amp = math.ceil(math.log(self.data_dim, 2))
        self.dev_amp = qml.device("lightning.qubit", wires=n_wires_amp)

    @property
    def embeddings(self):
        """Słownik samych funkcji kodujących (czysto, bez zbędnych krotek ze słownikami)."""
        return {
            "x_angle": (
                self.dev_angle,
                partial(qml.AngleEmbedding, rotation="X"),
            ),
            "y_angle": (
                self.dev_angle,
                partial(qml.AngleEmbedding, rotation="Y"),
            ),
            "amplitude": (
                self.dev_amp,
                partial(repeated_amplitude_encoding, n_repeats=1),
            ),
            "r2_amplitude": (
                self.dev_amp,
                partial(repeated_amplitude_encoding, n_repeats=2),
            ),
            "iqp": (self.dev_angle, qml.IQPEmbedding),
            "r2_iqp": (self.dev_angle, partial(qml.IQPEmbedding, n_repeats=2)),
            "r3_iqp": (self.dev_angle, partial(qml.IQPEmbedding, n_repeats=3)),
        }

    def get_pauli_extractor(self, emb_name: str, ansatz_fn=None):
        """
        Zwraca funkcję wyciągającą cechy (Pauli X, Y, Z) dla podanego embeddingu
        oraz opcjonalnej warstwy parametrycznej (ansatz_fn).
        """
        dev, embedding = self.embeddings[emb_name]

        observables = [
            obs(i)
            for i in dev.wires
            for obs in (qml.PauliX, qml.PauliY, qml.PauliZ)
        ]

        @qml.qnode(dev)
        def pauli_qnode(x, params=None):
            # 1. Warstwa kodowania danych
            embedding(x, wires=dev.wires)

            # 2. Opcjonalna warstwa trenowalna (np. BasicEntanglerLayers)
            if ansatz_fn is not None and params is not None:
                ansatz_fn(params, wires=dev.wires)

            return [qml.expval(obs) for obs in observables]

        return lambda X, params=None: np.stack(
            [pauli_qnode(x, params) for x in X]
        )

    def get_fidelity_kernel(self, emb_name: str, ansatz_fn=None):
        """Zwraca klasyczny kernel kwantowy (oparty na wierności stanów)."""
        dev, embedding = self.embeddings[emb_name]

        @qml.qnode(dev)
        def kernel_qnode(x1, x2, params=None):
            embedding(x1, wires=dev.wires)
            if ansatz_fn is not None and params is not None:
                ansatz_fn(params, wires=dev.wires)
                qml.adjoint(ansatz_fn)(params, wires=dev.wires)
            qml.adjoint(embedding)(x2, wires=dev.wires)
            return qml.probs(wires=dev.wires)

        return lambda x1, x2, params=None: kernel_qnode(x1, x2, params)[0]

    @property
    def kernels(self, ansatz_fn=None):
        return {
            name: self.get_fidelity_kernel(name, ansatz_fn)
            for name in self.embeddings
        }

    @property
    def pauli_vectors(self, ansatz_fn=None):
        return {
            name: self.get_pauli_extractor(name, ansatz_fn)
            for name in self.embeddings
        }


def classical_rbf_kernel(X, gamma=1.0):
    return rbf_kernel(X, gamma=gamma)


def rbf_gram_matrix(features, gamma):
    return np.array(
        [
            [np.exp(-gamma * np.sum((f1 - f2) ** 2)) for f2 in features]
            for f1 in features
        ]
    )


def calculate_gamma(vectors):
    """Use heuristic gamma = 1 / (d * var) for RBF kernel on Pauli space."""
    d = vectors.shape[1]
    var = np.var(vectors)
    return 1.0 / (d * var) if var > 1e-8 else 1.0
