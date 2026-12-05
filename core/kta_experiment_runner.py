from dataclasses import asdict, dataclass
from typing import Callable

import mlflow
from pennylane import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

import utils.mlflow as mf
from data.base import BaseDataLoader
from kernel_learning.kta import optimize_pqk_kta, pqk_kta_cost
from models.extractors.kernels import get_pauli_extractor

# pyright: reportAttributeAccessIssue=false


@dataclass
class PqkCvConfig:
    experiment_name: str = "PQK Hidden Manifold KTA"
    run_name: str = "Test Run"
    seed: int = 42
    n_folds: int = 5
    n_features: int = 6
    val_size: float | int = 0.2

    # Training
    steps: int = 100
    lr: float = 0.1

    # Quantum kernel
    embedding: str = "amplitude"
    ansatz: Callable | None = None
    params_shape: tuple = (0, 0)
    device: str = "lighting.qubit"

    # Classical Kernel
    classical_kernel: str = "rbf"
    init_gamma: None | str | float = 1.0


def run_pqk_kta(data_loader: BaseDataLoader, config: PqkCvConfig):
    # Load data
    X, y = data_loader.get_train()

    # Build cross-validator
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.val_size,
        shuffle=True,
        random_state=config.seed,
    )

    np.random.seed(config.seed)

    extractor = get_pauli_extractor(
        embedding_name=config.embedding,
        ansatz=config.ansatz,
        device_name=config.device,
        n_features=config.n_features,
    )

    score = {}

    mf.setup_mlflow(config.experiment_name)
    with mlflow.start_run(run_name=config.run_name) as run:
        params, gamma, history = optimize_pqk_kta(
            X=X_train,
            Y=y_train,
            extractor=extractor,
            init_params=np.random.uniform(
                0,
                2 * np.pi,
                size=config.params_shape,
                requires_grad=True,
            ),
            init_gamma=config.init_gamma,
            steps=config.steps,
            lr=config.lr,
        )
        score["train_kta"] = history[-1]

        score["test_kta"] = -pqk_kta_cost(
            params=params,
            gamma=gamma,
            X=X_test,
            Y=y_test,
            extractor_fn=extractor,
        )

        mlflow.log_metrics(metrics=score)
        mlflow.log_params(asdict(config))
        mf.log_numpy_artifact(
            filename="trained_params", weights=params, gamma=gamma
        )


def run_pqk_kta_cv(data_loader: BaseDataLoader, config: PqkCvConfig):
    # Load data
    X, y = data_loader.get_train()

    # Build cross-validator
    cv = StratifiedKFold(
        n_splits=config.n_folds,
        shuffle=True,
        random_state=config.seed,
    )

    np.random.seed(config.seed)
    extractor = get_pauli_extractor(
        embedding_name=config.embedding,
        ansatz=config.ansatz,
        device_name=config.device,
        n_features=config.n_features,
    )
    score = {}

    # Cross-validation
    mf.setup_mlflow(config.experiment_name)
    with mlflow.start_run(run_name=config.run_name) as run:
        train_kta_sum = test_kta_sum = 0
        for i, (train_index, test_index) in enumerate(cv.split(X, y)):
            params, gamma, history = optimize_pqk_kta(
                X=X[train_index],
                Y=y[train_index],
                extractor=extractor,
                init_params=np.random.uniform(
                    0,
                    2 * np.pi,
                    size=config.params_shape,
                    requires_grad=True,
                ),
                init_gamma=config.init_gamma,
                steps=config.steps,
                lr=config.lr,
            )
            score[f"train_kta_{i + 1}"] = history[-1]
            train_kta_sum += score[f"train_kta_{i + 1}"]

            score[f"test_kta_{i + 1}"] = -pqk_kta_cost(
                params=params,
                gamma=gamma,
                X=X[test_index],
                Y=y[test_index],
                extractor_fn=extractor,
            )
            test_kta_sum += score[f"test_kta_{i + 1}"]

        score["train_kta_mean"] = train_kta_sum / config.n_folds
        score["test_kta_mean"] = test_kta_sum / config.n_folds
        mf.log_cross_val_metrics(score=score)
        mlflow.log_params(asdict(config))
