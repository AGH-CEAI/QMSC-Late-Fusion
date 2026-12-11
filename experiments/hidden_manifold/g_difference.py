from core.g_comparison_runner import (
    PqkGCompareConfig,
    compute_kernel_matrix,
    get_ProjQuantKernel_from_run_id,
    run_g_comparison_all_to_all,
)
from data.hidden_manifold import HiddenManifold


def test_exp():
    data = HiddenManifold()
    x, y = data.get_train()
    pqk = get_ProjQuantKernel_from_run_id(
        run_id="53e9e10c47864e7894e18dddcefc2090"
    )
    print(pqk)
    print(compute_kernel_matrix(pqk, x))

    run_g_comparison_all_to_all(
        data_loader=data,
        config=PqkGCompareConfig(),
        run_ids=["53e9e10c47864e7894e18dddcefc2090"],
    )
