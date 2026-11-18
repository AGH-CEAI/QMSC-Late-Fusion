from dataclasses import asdict, dataclass
from typing import Callable

import mlflow
from pennylane import numpy as np
from sklearn.model_selection import StratifiedKFold

import utils.mlflow as mf
from data.base import BaseDataLoader
from kernel_learning.kta import optimize_pqk_kta, pqk_kta_cost

# pyright: reportAttributeAccessIssue=false


@dataclass
class PqkCvConfig:
    experiment_name: str = "PQK Hidden Manifold KTA"
    run_name: str = "Test Run"
    seed: int = 42
    n_folds: int = 5
    steps: int = 100
    lr: float = 0.01
    params_shape: tuple = (0, 0)

    # Classical Kernel
    classical_kernel: str = "rbf"
    gamma: None | str | float = 1.0


def run_pqk_kta_cv(
    data_loader: BaseDataLoader,
    q_circuit: Callable,
    config: PqkCvConfig,
) -> float:
    # Load data
    X, y = data_loader.get_train()

    # Build cross-validator
    cv = StratifiedKFold(
        n_splits=config.n_folds,
        shuffle=True,
        random_state=config.seed,
    )

    score = {}

    # Cross-validation
    mf.setup_mlflow(config.experiment_name)
    with mlflow.start_run(run_name=config.run_name) as run:
        for i, (train_index, test_index) in enumerate(cv.split(X, y)):
            params, gamma, history = optimize_pqk_kta(
                X=X[train_index],
                Y=y[train_index],
                extractor=q_circuit,
                init_params=np.random.uniform(
                    0,
                    2 * np.pi,
                    size=config.params_shape,
                    requires_grad=True,
                    seed=config.seed,
                ),
                init_gamma=config.gamma,
                steps=config.steps,
                lr=config.lr,
            )
            score[f"test_kta_{i + 1}"] = -pqk_kta_cost(
                params=params,
                gamma=gamma,
                X=X[test_index],
                Y=y[test_index],
                extractor_fn=q_circuit,
            )
            score[f"train_kta_{i + 1}"] = history[-1]

        mf.log_cross_val_metrics(score=score)
        mlflow.log_params(asdict(config))

    return np.mean(score["test_score"])
