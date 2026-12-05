import pennylane as qml

from core.kta_experiment_runner import PqkCvConfig, run_pqk_kta, run_pqk_kta_cv
from data.hidden_manifold import HiddenManifold
from models.extractors.kernels import (
    EMBEDDINGS_AMPLITUDE,
    EMBEDDINGS_ANGLE,
    how_many_wires,
)


def run_single_kta_exp():
    dataset = HiddenManifold()
    ansatz = qml.StronglyEntanglingLayers

    config = PqkCvConfig(
        params_shape=ansatz.shape(
            n_layers=1,
            n_wires=how_many_wires(
                embedding_name="r2_amplitude", n_features=6
            ),
        ),
        lr=0.1,
        ansatz=ansatz,
        embedding="r2_amplitude",
    )

    run_pqk_kta_cv(data_loader=dataset, config=config)


def run_multiple_kta_exp():
    dataset = HiddenManifold()
    embeddings = EMBEDDINGS_AMPLITUDE | EMBEDDINGS_ANGLE
    ansatzes = [
        qml.StronglyEntanglingLayers,
        qml.BasicEntanglerLayers,
        # qml.SimplifiedTwoDesign,
    ]

    # Loop over all embedding-ansatz combinations
    for ansatz in ansatzes:
        for emb in embeddings:
            config = PqkCvConfig(
                run_name=f"KTA {emb}–{ansatz.__name__}",
                embedding=emb,
                ansatz=ansatz,
                params_shape=ansatz.shape(
                    n_layers=1,
                    n_wires=how_many_wires(embedding_name=emb, n_features=6),
                ),
                n_folds=0,
                steps=200,
            )

            run_pqk_kta(data_loader=dataset, config=config)
