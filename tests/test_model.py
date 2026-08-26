"""End-to-end shape, gradient and ablation-path checks."""
import torch
import pytest
from hyperreason import HyperReason, HyperReasonConfig, LossConfig, total_loss

B, V, K = 12, 3, 4
DIMS = [16, 20, 24]


def make(**kw):
    cfg = HyperReasonConfig(view_dims=DIMS, n_clusters=K, latent_dim=32,
                            recurrent_dim=16, hidden_dim=32, steps=2, **kw)
    return HyperReason(cfg)


def batch():
    return [torch.randn(B, d) for d in DIMS]


def test_forward_shapes():
    m = make()
    out = m(batch())
    assert out["q"].shape == (B, K)
    assert out["q_views"].shape == (B, V, K)
    assert out["w"].shape == (B, V)
    assert torch.allclose(out["q"].sum(-1), torch.ones(B), atol=1e-5)
    assert torch.allclose(out["w"].sum(-1), torch.ones(B), atol=1e-5)


def test_missing_views_get_zero_weight():
    m = make()
    mask = torch.ones(B, V)
    mask[:, 2] = 0
    out = m(batch(), mask)
    assert float(out["w"][:, 2].abs().max()) < 1e-6


def test_backward_runs():
    m = make()
    out = m(batch())
    loss, parts = total_loss(out, m, LossConfig())
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("kw", [
    {"weighting": "uniform"}, {"weighting": "global"}, {"weighting": "attention"},
    {"weighting": "closed_form"}, {"use_probe": False}, {"use_gates": False},
    {"use_coherence": False}, {"use_recurrence": False}, {"learn_radius": False},
    {"learn_curvature": False}, {"inner_steps": 3},
])
def test_ablation_paths(kw):
    m = make(**kw)
    out = m(batch())
    loss, _ = total_loss(out, m, LossConfig())
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("teacher", ["weighted", "unweighted", "loo"])
def test_teacher_variants(teacher):
    m = make()
    out = m(batch())
    loss, _ = total_loss(out, m, LossConfig(teacher=teacher))
    assert torch.isfinite(loss)
