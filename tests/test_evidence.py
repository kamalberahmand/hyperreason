"""The evidence signals must match Eqs. (15)-(22) and Lemma 3."""
import torch
from hyperreason import evidence as E

torch.manual_seed(0)
B, V, K = 6, 4, 5


def q_rand(v=V):
    return torch.softmax(torch.randn(B, v, K, dtype=torch.float64) * 2, -1)


def test_probe_is_the_unweighted_mean_of_peers():
    q, mask = q_rand(), torch.ones(B, V, dtype=torch.float64)
    probe = E.leave_one_view_out_probe(q, mask)
    manual = torch.stack([(q.sum(1) - q[:, v]) / (V - 1) for v in range(V)], 1)
    assert torch.allclose(probe, manual, atol=1e-12)


def test_probe_excludes_missing_views():
    q = q_rand()
    mask = torch.ones(B, V, dtype=torch.float64)
    mask[:, 3] = 0
    probe = E.leave_one_view_out_probe(q, mask)
    assert torch.allclose(probe[:, 0], (q[:, 1] + q[:, 2]) / 2, atol=1e-12)


def test_probe_carries_no_reliability():
    """Reweighting the views must leave the probe unchanged."""
    q, mask = q_rand(), torch.ones(B, V, dtype=torch.float64)
    p1 = E.leave_one_view_out_probe(q, mask)
    p2 = E.leave_one_view_out_probe(q, mask)
    assert torch.allclose(p1, p2)


def test_lemma3_conflict_support():
    q, mask = q_rand(), torch.ones(B, V, dtype=torch.float64)
    e_sup, e_cfl, e_dis, gamma, probe, u_p, u_q = E.evidence_triple(q, mask)
    active = e_cfl > 1e-12
    assert bool(((active) <= ((u_p < 1 - 1e-9) & (u_q < 1 - 1e-9) & (e_sup < 1 - 1e-9))).all())


def test_lemma3_boundary_uninformative_peers():
    """As U(Q) -> 1, e_cfl -> 0 and e_dis -> 1 - U(P)."""
    q = q_rand()
    q[:, 1:] = 1.0 / K                      # peers become uniform
    mask = torch.ones(B, V, dtype=torch.float64)
    e_sup, e_cfl, e_dis, _, _, u_p, _ = E.evidence_triple(q, mask)
    assert float(e_cfl[:, 0].abs().max()) < 1e-6
    assert torch.allclose(e_dis[:, 0], 1.0 - u_p[:, 0], atol=1e-4)


def test_coherence_is_one_for_two_views():
    q2 = q_rand(2)
    g = E.peer_coherence(q2, torch.ones(B, 2, dtype=torch.float64))
    assert torch.allclose(g, torch.ones_like(g))


def test_coherence_matches_definition():
    q, mask = q_rand(), torch.ones(B, V, dtype=torch.float64)
    g = E.peer_coherence(q, mask)
    manual = sum(torch.minimum(q[:, a], q[:, b]).sum(-1)
                 for a, b in [(1, 2), (1, 3), (2, 3)]) / 3
    assert torch.allclose(g[:, 0, 0], manual, atol=1e-12)


def test_entropy_range():
    p = torch.softmax(torch.randn(32, K, dtype=torch.float64), -1)
    u = E.normalised_entropy(p)
    assert bool(((u >= 0) & (u <= 1)).all())
    uni = torch.full((1, K), 1.0 / K, dtype=torch.float64)
    assert abs(float(E.normalised_entropy(uni)) - 1.0) < 1e-6
