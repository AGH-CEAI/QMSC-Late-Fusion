from core.g_comparison_runner import get_ProjQuantKernel_from_run_id
from data.hidden_manifold import HiddenManifold


def test_exp():
    data = HiddenManifold()
    x, y = data.get_train()
    pqk = get_ProjQuantKernel_from_run_id(
        run_id="53e9e10c47864e7894e18dddcefc2090", x=x
    )
