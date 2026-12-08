import importlib
import math
import re
from functools import partial
from typing import Callable

import pennylane as qml
import pennylane.numpy as np
from sklearn.metrics.pairwise import rbf_kernel

# pyright: reportAttributeAccessIssue=false


def repeated_amplitude_encoding(x, wires, n_repeats=1):
    for _ in range(n_repeats):
        qml.AmplitudeEmbedding(x, wires=wires, pad_with=True, normalize=True)


EMBEDDINGS_ANGLE = {
    "x_angle": partial(qml.AngleEmbedding, rotation="X"),
    "y_angle": partial(qml.AngleEmbedding, rotation="Y"),
    "iqp": partial(qml.IQPEmbedding, n_repeats=1),
    "r2_iqp": partial(qml.IQPEmbedding, n_repeats=2),
    "r3_iqp": partial(qml.IQPEmbedding, n_repeats=3),
}
EMBEDDINGS_AMPLITUDE = {
    "amplitude": partial(repeated_amplitude_encoding, n_repeats=1),
    "r2_amplitude": partial(repeated_amplitude_encoding, n_repeats=2),
}

EMBEDDINGS = EMBEDDINGS_ANGLE | EMBEDDINGS_AMPLITUDE


def how_many_wires(embedding_name: str, n_features: int):
    if embedding_name in EMBEDDINGS_ANGLE:
        n_wires = n_features
    elif embedding_name in EMBEDDINGS_AMPLITUDE:
        n_wires = math.ceil(math.log(n_features, 2))
    else:
        raise ValueError(f"Embedding {embedding_name} is not supported.")
    return n_wires


def get_pauli_extractor(
    embedding_name: str,
    device_name: str,
    ansatz_fn: Callable | None,
    n_features: int,
):
    """Returns the function that transforms the input set of features into Pauli strings with quantum circuit"""
    embedding = EMBEDDINGS[embedding_name]
    dev = qml.device(
        name=device_name,
        wires=how_many_wires(
            embedding_name=embedding_name, n_features=n_features
        ),
    )

    observables = [
        obs(i)
        for i in dev.wires
        for obs in (qml.PauliX, qml.PauliY, qml.PauliZ)
    ]

    @qml.qnode(dev)
    def pauli_qnode(x, params=None):
        embedding(x, wires=dev.wires)

        if ansatz_fn is not None and params is not None:
            ansatz_fn(params, wires=dev.wires)

        return [qml.expval(obs) for obs in observables]

    return lambda X, params=None: np.stack([pauli_qnode(x, params) for x in X])


def get_fidelity_kernel(
    embedding_name: str, device_name: str, n_features: int
):
    embedding = EMBEDDINGS[embedding_name]
    dev = qml.device(
        name=device_name,
        wires=how_many_wires(
            embedding_name=embedding_name, n_features=n_features
        ),
    )

    @qml.qnode(dev)
    def kernel_qnode(x1, x2, params=None):
        embedding(x1, wires=dev.wires)
        qml.adjoint(embedding)(x2, wires=dev.wires)
        return qml.probs(wires=dev.wires)

    return lambda x1, x2, params=None: kernel_qnode(x1, x2, params)[0]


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


def load_class_from_str(class_str: str):
    """Transforms string '<class 'pkg.mod.Class'>' to class object."""
    full_path = re.search(r"'(.+?)'", class_str).group(1)  # pyright: ignore[reportOptionalMemberAccess]
    module_name, class_name = full_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


# def load_pqk_from_mlflow(run_id: str):
