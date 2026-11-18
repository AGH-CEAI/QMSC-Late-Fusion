import pennylane as qml

from core.kta_experiment_runner import PqkCvConfig, run_pqk_kta_cv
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
    )

    q_circuit = kernel_factory.get_pauli_extractor(
        emb_name="r2_amplitude", ansatz_fn=ansatz
    )

    run_pqk_kta_cv(data_loader=dataset, q_circuit=q_circuit, config=config)
