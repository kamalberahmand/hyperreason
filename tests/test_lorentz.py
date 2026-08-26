"""The Lorentz operators must satisfy the identities the paper relies on."""
import torch
import pytest
from hyperreason import lorentz as L

torch.manual_seed(0)
D = 8
CS = [0.1, 1.0, 3.5]


def points(c, n=64, scale=0.6):
    return L.expmap0(torch.randn(n, D, dtype=torch.float64) * scale, torch.tensor(c, dtype=torch.float64))


@pytest.mark.parametrize("c", CS)
def test_on_manifold(c):
    x = points(c)
    ct = torch.tensor(c, dtype=torch.float64)
    assert torch.allclose(L.lorentz_inner(x, x).squeeze(), -1 / ct * torch.ones(64, dtype=torch.float64), atol=1e-9)


@pytest.mark.parametrize("c", CS)
def test_radial_identity_eq10(c):
    """d(z, o_c) equals the radius used to build z.  Eq. (10)."""
    ct = torch.tensor(c, dtype=torch.float64)
    u = torch.randn(64, D, dtype=torch.float64) * 0.6
    x = L.expmap0(u, ct)
    o = L.origin(ct, D).expand_as(x)
    assert torch.allclose(L.dist(x, o, ct).squeeze(), u.norm(dim=-1), atol=1e-7)


@pytest.mark.parametrize("c", CS)
def test_exp_log_inverse(c):
    ct = torch.tensor(c, dtype=torch.float64)
    x, y = points(c), points(c)
    assert torch.allclose(L.expmap(x, L.logmap(x, y, ct), ct), y, atol=1e-7)


@pytest.mark.parametrize("c", CS)
def test_log_norm_equals_distance(c):
    """||Log_x(y)||_L == d(x,y): this is what fixes the constant in Eq. (S6)."""
    ct = torch.tensor(c, dtype=torch.float64)
    x, y = points(c), points(c)
    assert torch.allclose(L.lorentz_norm(L.logmap(x, y, ct)).squeeze(),
                          L.dist(x, y, ct).squeeze(), atol=1e-7)


def test_euclidean_limit_proposition_1():
    """d -> ||u-v||_2 at rate O(c).  Proposition 1."""
    u, v = torch.randn(1, D, dtype=torch.float64) * 0.3, torch.randn(1, D, dtype=torch.float64) * 0.3
    target = (u - v).norm().item()
    gaps = []
    for c in [1e-1, 1e-2, 1e-3, 1e-4]:
        ct = torch.tensor(c, dtype=torch.float64)
        gaps.append(abs(L.dist(L.expmap0(u, ct), L.expmap0(v, ct), ct).item() - target))
    # each tenfold reduction in c should cut the gap roughly tenfold
    for a, b in zip(gaps, gaps[1:]):
        assert 5.0 < a / b < 20.0


def test_frechet_energy_non_increasing_proposition_2():
    """The inner loop must not increase the weighted consensus energy."""
    ct = torch.tensor(1.0, dtype=torch.float64)
    z = L.expmap0(torch.randn(16, 5, D, dtype=torch.float64) * 0.5, ct)
    w = torch.softmax(torch.randn(16, 5, dtype=torch.float64), -1)

    def energy(m):
        d = L.dist(m.unsqueeze(1).expand_as(z), z, ct).squeeze(-1)
        return (w * d ** 2).sum(-1).mean().item()

    e = [energy(L.frechet_mean(z, w, ct, inner_steps=k)) for k in (1, 2, 4, 8)]
    assert all(a >= b - 1e-9 for a, b in zip(e, e[1:]))


def test_curvature_transport_preserves_normalised_radius():
    c0, c1 = torch.tensor(1.5, dtype=torch.float64), torch.tensor(0.4, dtype=torch.float64)
    x = points(1.5)
    y = L.transport_between_curvatures(x, c0, c1)
    r0 = L.dist(x, L.origin(c0, D).expand_as(x), c0).squeeze() * c0.sqrt()
    r1 = L.dist(y, L.origin(c1, D).expand_as(y), c1).squeeze() * c1.sqrt()
    assert torch.allclose(r0, r1, atol=1e-6)
