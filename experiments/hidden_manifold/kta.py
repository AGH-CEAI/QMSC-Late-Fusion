import pennylane as qml

from core.kta_experiment_runner import PqkCvConfig, run_pqk_kta, run_pqk_kta_cv
from data.hidden_manifold import HiddenManifold
from models.extractors.kernels import KernelFactory


def run_single_kta_exp():
    dataset = HiddenManifold()
    kernel_factory = KernelFactory(6)
    ansatz = qml.StronglyEntanglingLayers

    config = PqkCvConfig(
        params_shape=ansatz.shape(
            n_layers=1, n_wires=len(kernel_factory.dev_amp.wires)
        ),
        lr=0.1,
        ansatz=ansatz,
        embedding="r2_amplitude",
    )

    run_pqk_kta_cv(data_loader=dataset, config=config)


def run_multiple_kta_exp():
    dataset = HiddenManifold()
    kernel_factory = KernelFactory(6)
    ansatzes = [
        qml.StronglyEntanglingLayers,
        qml.BasicEntanglerLayers,
        # qml.SimplifiedTwoDesign,
    ]

    # Loop over all embedding-ansatz combinations
    for ansatz in ansatzes:
        for emb in kernel_factory.embeddings:
            config = PqkCvConfig(
                run_name=f"KTA {emb}–{ansatz.__name__}",
                embedding=emb,
                ansatz=ansatz,
                params_shape=ansatz.shape(
                    n_layers=1,
                    n_wires=len(kernel_factory.embeddings[emb][0].wires),
                ),
                n_folds=0,
                steps=200,
            )

            run_pqk_kta(data_loader=dataset, config=config)
