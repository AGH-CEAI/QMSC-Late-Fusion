from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any, Callable, List

import mlflow
import mlflow.artifacts
import numpy
from numpy._typing._array_like import NDArray
from pennylane import numpy as np
from sklearn.model_selection import train_test_split

import utils.mlflow as mf
from data.base import BaseDataLoader
from evaluations.kernel_evaluations import compute_g
from models.extractors.kernels import (
    calculate_gamma,
    get_pauli_extractor,
    load_class_from_str,
    rbf_gram_matrix,
)

# pyright: reportAttributeAccessIssue=false


@dataclass
class ProjQuantKernel:
    embedding: str = ""
    ansatz: Callable | None = None
    params: numpy.ndarray | None = None
    classical_kernel: str = "rbf"
    gamma: float = 1.0
    kta_run_id: str = ""
    kernel: numpy.ndarray | None = None


@dataclass
class PqkGCompareConfig:
    experiment_name: str = "PQK Hidden Manifold G Difference"
    run_name: str = "G-difference"
    seed: int = 42
    n_folds: int = 5
    n_features: int = 6
    val_size: float | int = 0.2

    # Kernel base
    kernel_1: ProjQuantKernel | None = None

    # Kernel competitor
    kernel_2: ProjQuantKernel | None = None


def run_g_comparison(config: PqkGCompareConfig):
    np.random.seed(config.seed)

    score = {}
    if config.kernel_1 and config.kernel_2:
        kernel_1 = config.kernel_1.kernel
        kernel_2 = config.kernel_2.kernel
    else:
        raise ValueError(
            "Config needs both kernel_1 and kernel_2 to run run_g_comparison"
        )

    mf.setup_mlflow(config.experiment_name)
    with mlflow.start_run(run_name=config.run_name) as run:
        score["G_Diff_1_2"] = compute_g(K_base=kernel_1, K_competitor=kernel_2)
        score["G_Diff_2_1"] = compute_g(K_base=kernel_2, K_competitor=kernel_1)

        mlflow.log_metrics(metrics=score)
        mf.log_params(config=asdict(config))
        mf.log_numpy_artifact(filename="Kernel_1", kernel=kernel_1)
        mf.log_numpy_artifact(filename="Kernel_2", kernel=kernel_2)


def run_g_comparison_all_to_all(
    data_loader: BaseDataLoader, config: PqkGCompareConfig, run_ids: List[str]
):
    # Load and split dataset
    X, y = data_loader.get_train()

    _, X_val, _, _ = train_test_split(
        X,
        y,
        test_size=config.val_size,
        shuffle=True,
        random_state=config.seed,
    )

    # Add classical rbf kernel
    gamma = calculate_gamma(X_val)
    all_pqks: List[ProjQuantKernel] = [
        ProjQuantKernel(
            embedding="",
            ansatz=None,
            params=None,
            classical_kernel="rbf",
            gamma=gamma,
            kta_run_id="",
            kernel=rbf_gram_matrix(features=X_val, gamma=gamma),
        )
    ]
    # Load configs from run ids
    for run_id in run_ids:
        pqk = get_ProjQuantKernel_from_run_id(run_id)
        pqk.kernel = compute_kernel_matrix(pqk=pqk, x=X_val)  # pyright: ignore[reportArgumentType]
        all_pqks.append(pqk)

    # all combinations checked
    for pqks_compete in combinations(all_pqks, 2):
        config.kernel_1 = pqks_compete[0]
        config.kernel_2 = pqks_compete[1]
        run_g_comparison(config)

    # Repeat for different dataset


def get_ProjQuantKernel_from_run_id(run_id: str) -> ProjQuantKernel:
    run_params: dict[str, Any] = mf.get_run_params(run_id=run_id)
    local_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="trained_params.npz"
    )
    with np.load(local_path) as data:
        weights = data["weights"]
        gamma = data["gamma"].item()

    pqk = ProjQuantKernel(
        embedding=run_params["embedding"],
        ansatz=load_class_from_str(run_params["ansatz"]),
        params=weights,
        gamma=gamma,
        kta_run_id=run_id,
    )
    return pqk


def compute_kernel_matrix(
    pqk: ProjQuantKernel, x: numpy.ndarray
) -> NDArray[Any]:
    extractor = get_pauli_extractor(
        embedding_name=pqk.embedding,
        device_name="lightning.qubit",
        ansatz_fn=pqk.ansatz,
        n_features=x.shape[1],
    )
    new_x_val = extractor(x, pqk.params)

    return rbf_gram_matrix(features=new_x_val, gamma=pqk.gamma)
