from dataclasses import asdict, dataclass
from typing import Any

import mlflow
import numpy as np
from pennylane import QNode
from sklearn import StratifiedKFold, cross_validate
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

import utils.mlflow as mf
from data.base import BaseDataLoader


@dataclass
class PqkCvConfig:
    experiment_name: str = "PQK Hidden Manifold AQML"
    run_name: str = "Test Run"
    seed: int = 42
    n_folds: int = 5

    # Classical Kernel
    classical_kernel: str = "rbf"
    gamma: None | str | float = None


def run_pqk_cv(
    data_loader: BaseDataLoader,
    q_circuit: QNode,
    config: PqkCvConfig,
    h_params,
) -> float:
    # Load data
    X, y = data_loader.get_train()

    # Build model
    svm = SVC(kernel=config.classical_kernel, gamma=config.gamma)  # pyright: ignore[reportArgumentType]

    # Build cross-validator
    cv = StratifiedKFold(
        n_splits=config.n_folds,
        shuffle=True,
        random_state=config.seed,
    )

    # Transform input with pqk
    X_transformed = q_circuit(X)

    # Cross-validation
    mf.setup_mlflow(config.experiment_name)
    with mlflow.start_run(run_name=config.run_name) as run:
        score = cross_validate(
            estimator=svm,
            X=X_transformed,
            y=y,
            scoring="accuracy",
            cv=cv,
        )
        mf.log_cross_val_metrics(score=score)
        mlflow.log_params(asdict(config))
        mf.log_params(config=h_params)

    return np.mean(score["test_score"])
