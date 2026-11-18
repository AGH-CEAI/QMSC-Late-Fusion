import pennylane as qml
from pennylane import numpy as np

from models.extractors.kernels import rbf_gram_matrix

# pyright: reportAttributeAccessIssue=false


def target_alignment(K, Y):
    """Kernel-target alignment between kernel and labels."""

    T = np.outer(Y, Y)
    inner_product = np.sum(K * T)
    norm_T_sq = float(np.sum(T * T))
    norm = np.sqrt(np.sum(K * K) * norm_T_sq)
    inner_product = inner_product / norm

    return inner_product


def pqk_kta_cost(params, gamma, X, Y, extractor_fn):
    features = extractor_fn(X, params=params)
    K = rbf_gram_matrix(features, gamma)
    return -target_alignment(K, Y)


def optimize_pqk_kta(X, Y, extractor, init_params, init_gamma, steps, lr):
    X_np = np.array(X, requires_grad=False)
    Y_np = np.array(Y, requires_grad=False)

    params = np.array(init_params, requires_grad=True)
    gamma = np.array(init_gamma, requires_grad=True)

    opt = qml.AdamOptimizer(stepsize=lr)
    history = []

    for step in range(steps):
        (params, gamma), cost = opt.step_and_cost(
            lambda p, g: pqk_kta_cost(
                params=p, gamma=g, X=X_np, Y=Y_np, extractor_fn=extractor
            ),
            params,
            gamma,
        )

        current_kta = -float(cost)
        history.append(current_kta)

        if (step + 1) % 10 == 0 or step == 0:
            print(
                f"Step {step + 1} | KTA: {current_kta:.4f} | Gamma: {float(gamma):.4f}"
            )

    return params, float(gamma), history
