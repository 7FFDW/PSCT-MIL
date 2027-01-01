"""End-to-end synthetic smoke test for PSCT-MIL (CPU or GPU, runs in ~2 seconds)."""
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from psct_mil import PSCTMILSurvival, psct_mil_loss


def test_psct_mil_forward_backward_and_intervention():
    torch.manual_seed(42)
    num_pathways, num_genes, input_dim = 186, 512, 1536
    rng = np.random.default_rng(42)
    mask = np.zeros((num_pathways, num_genes), dtype=np.float32)
    for p in range(num_pathways):
        cols = rng.choice(num_genes, size=12, replace=False)
        mask[p, cols] = 1.0

    model = PSCTMILSurvival(
        input_dim=input_dim,
        pathway_dim=num_pathways,
        pathway_mask=mask,
        hidden_dim=128,
        pathway_hidden_dim=128,
        num_prototypes=16,
        transport_iters=6,
    )

    # 1. Batched training forward + multi-loss backward
    batch_size, n_patches = 8, 64
    x_b = torch.randn(batch_size, n_patches, input_dim)
    g_b = torch.randn(batch_size, num_genes)
    t_b = torch.linspace(100.0, 2000.0, batch_size)
    e_b = torch.tensor([1, 0, 1, 1, 0, 1, 0, 1], dtype=torch.float32)

    risk_b, aux_b = model.forward_batched(x_b, g_b, return_aux=True)
    loss, terms = psct_mil_loss(risk_b, t_b, e_b, aux_b)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    # 2. Single-slide inference + prototype deletion effects (Eq. 21)
    model.eval()
    with torch.no_grad():
        x_s = torch.randn(120, input_dim)
        g_s = torch.randn(num_genes)
        risk_s, aux_s = model(x_s, g_s, return_aux=True, compute_intervention=True)
        assert torch.isfinite(risk_s), "Non-finite risk score"
        prior = aux_s["pathway_prior"]
        mass = aux_s["prototype_mass"]
        plan = aux_s["transport_plan"]
        ceff = aux_s["causal_effect"]
        assert abs(float(prior.sum().item()) - 1.0) < 1e-4
        assert abs(float(mass.sum().item()) - 1.0) < 1e-4
        assert (prior == 0).any() or (plan == 0).any(), "Expected exact zeros from sparsemax"
        assert ceff.shape == (16,) and torch.isfinite(ceff).all()

    print(
        f"SMOKE TEST PASSED | loss={float(loss.detach()):.4f} | "
        f"active_prior={(prior > 0).sum().item()}/16 | "
        f"active_mass={(mass > 0).sum().item()}/16 | "
        f"max_|delta_r|={float(ceff.abs().max()):.4f}"
    )


if __name__ == "__main__":
    test_psct_mil_forward_backward_and_intervention()
