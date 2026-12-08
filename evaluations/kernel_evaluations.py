import math

import numpy as np
import pennylane as qml
from scipy.linalg import sqrtm
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

import models.extractors.kernels as kernel_functions
from data.hidden_manifold import HiddenManifold


#
def svm_precomputed_kernel_accuracy(data, kernel, random_state):
    x_train, y_train = data.get_train()
    x_test, y_test = data.get_test()

    svm = SVC(kernel="precomputed", random_state=random_state)

    kernel_matrix_train = qml.kernels.square_kernel_matrix(x_train, kernel)
    kernel_matrix_test = qml.kernels.kernel_matrix(x_test, x_train, kernel)

    svm.fit(kernel_matrix_train, y_train)
    preds = svm.predict(kernel_matrix_test)

    return accuracy_score(y_true=y_test, y_pred=preds)


def svm_pqk_rbf_accuracy(data, pqk_func, random_state):
    x_train, y_train = data.get_train()
    x_test, y_test = data.get_test()

    pqk_x_train = pqk_func(x_train)
    pqk_x_test = pqk_func(x_test)

    svm = SVC(kernel="rbf", random_state=random_state)
    svm.fit(pqk_x_train, y_train)
    preds = svm.predict(pqk_x_test)

    return accuracy_score(y_true=y_test, y_pred=preds)


def svm_compare_preds_quantum_and_classic(data, pqk_func, random_state):
    x_train, y_train = data.get_train()
    x_test, y_test = data.get_test()

    pqk_x_train = pqk_func(x_train)
    pqk_x_test = pqk_func(x_test)

    # PQK
    svm = SVC(kernel="rbf", random_state=random_state)
    svm.fit(pqk_x_train, y_train)
    preds = svm.predict(pqk_x_test)
    # Classical
    svmc = SVC(kernel="rbf", random_state=random_state)
    svmc.fit(x_train, y_train)
    predsc = svmc.predict(x_test)

    corected = (predsc != y_test) & (preds == y_test)
    return corected.sum()


def compute_g(K_base, K_competitor, eps=1e-7):
    """
    Compute geometric difference g between classical and quantum kernels.
    Higher result means K_competitor have chance to learn better than K_base,
    when result ~1 means K_base can learn as good or better than K_competitor.
    Formula: g = sqrt( || sqrt(K_quantum) @ inv(K_classical) @ sqrt(K_quantum) || )

    Source: https://pennylane.ai/demos/tutorial_huang_geometric_kernel_difference
    """
    N = K_base.shape[0]

    if np.trace(K_base) != N or np.trace(K_competitor) != N:
        raise ValueError(
            "Trace of kernels must equal to N to compute g difference."
        )

    # Regularize and invert K_classical
    Kc_reg = K_base + eps * np.eye(N)
    Kc_inv = np.linalg.inv(Kc_reg)

    # Compute the square root of the quantum kernel
    sqrt_Kq = sqrtm(K_competitor)
    # Construct M = sqrt(Kq) @ Kc⁻¹ @ sqrt(Kq)
    M = sqrt_Kq @ Kc_inv @ sqrt_Kq

    # g = sqrt(max eigenvalue of M)
    max_eigval = np.max(np.linalg.eigvalsh(M))
    return np.sqrt(np.maximum(max_eigval, 0.0))


#############################################


def svm_accuracy_check():
    data_dim = 6
    random_state = 42
    data = HiddenManifold(dim=data_dim)

    embeddings = (
        kernel_functions.EMBEDDINGS_AMPLITUDE
        | kernel_functions.EMBEDDINGS_ANGLE
    )

    print("\nQ Kernels:\n")
    for embedding in embeddings:
        extractor = kernel_functions.get_fidelity_kernel(
            embedding_name=embedding,
            device_name="lighting.qubit",
            n_features=data_dim,
        )
        print(
            embedding,
            svm_precomputed_kernel_accuracy(
                data=data, kernel=extractor, random_state=random_state
            ),
        )

    print("\n\nPQK:\n")
    for embedding in embeddings:
        extractor = kernel_functions.get_pauli_extractor(
            embedding_name=embedding,
            ansatz=None,
            device_name="lighting.qubit",
            n_features=data_dim,
        )
        acc = svm_pqk_rbf_accuracy(
            data=data, pqk_func=extractor, random_state=random_state
        )
        print(f"{embedding} : {acc}")


def svm_quantum_improvement():
    """Count how many predictions are guessed by PQK, that classical RBF guessed wrong"""
    data_dim = 6
    random_state = 42
    data = HiddenManifold(dim=data_dim)

    embeddings = (
        kernel_functions.EMBEDDINGS_AMPLITUDE
        | kernel_functions.EMBEDDINGS_ANGLE
    )
    print("\n\nPQK:\n")
    for embedding in embeddings:
        extractor = kernel_functions.get_pauli_extractor(
            embedding_name=embedding,
            ansatz=None,
            device_name="lighting.qubit",
            n_features=data_dim,
        )
        imp_count = svm_compare_preds_quantum_and_classic(
            data=data, pqk_func=extractor, random_state=random_state
        )
        print(f"{embedding} : {imp_count}")


def svm_g_difference_check():
    data_dim = 6
    random_state = 42
    data = HiddenManifold(dim=data_dim)
    x_train, y_train = data.get_train()

    embeddings = (
        kernel_functions.EMBEDDINGS_AMPLITUDE
        | kernel_functions.EMBEDDINGS_ANGLE
    )
    rbf = kernel_functions.classical_rbf_kernel(
        x_train, gamma=kernel_functions.calculate_gamma(x_train)
    )

    print("\nQ Kernels:\n")
    for embedding in embeddings:
        extractor = kernel_functions.get_fidelity_kernel(
            embedding_name=embedding,
            device_name="lighting.qubit",
            n_features=data_dim,
        )
        q_kernel = qml.kernels.square_kernel_matrix(x_train, extractor)
        print(f"{embedding} : {compute_g(rbf, q_kernel)}")

    print("\n\nPQK:\n")
    for embedding in embeddings:
        extractor = kernel_functions.get_pauli_extractor(
            embedding_name=embedding,
            ansatz=None,
            device_name="lighting.qubit",
            n_features=data_dim,
        )
        new_input = extractor(x_train)
        q_kernel = kernel_functions.classical_rbf_kernel(
            new_input, gamma=kernel_functions.calculate_gamma(new_input)
        )
        print(f"{embedding} : {compute_g(rbf, q_kernel)}")
