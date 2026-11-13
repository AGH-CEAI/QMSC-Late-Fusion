import mlflow
import numpy as np
from pennylane import QNode
from sklearn import StratifiedKFold, cross_validate
from sklearn.svm import SVC

import core.pipeline_factories as pipe
import utils.mlflow as mf
from data.base import BaseDataLoader
from models.extractors.reservoir import BaseEstimator


def run_pqk_cv(data_loader: BaseDataLoader, pqk_dict, config, h_params):
    # Load data
    X, y = data_loader.get_train()

    # Build model
    svm = SVC(kernel=config["class_kernel"], gamma=config["gamma"])

    # Build cross-validator
    cv = StratifiedKFold(
        n_splits=config["n_folds"],
        shuffle=True,
        random_state=config["seed"],
    )

    # Transform input with pqk
    X_transformed = pqk_dict[h_params["pqk"]](X)

    # Cross-validation
    mf.setup_mlflow(config["experiment_name"])
    with mlflow.start_run(run_name=config["run_name"]) as run:
        score = cross_validate(
            estimator=svm,
            X=X_transformed,
            y=y,
            scoring="accuracy",
            cv=cv,
        )
        mf.log_cross_val_metrics(score=score)
        mf.log_params(config=config)
        mf.log_params(config=h_params)

    return np.mean(score["test_score"])
