"""Lorentz-model hyperbolic geometry.

Implements the operators of Section S-0 of the paper for the hyperboloid

    H^d_c = { x in R^{d+1} : <x,x>_L = -1/c,  x_0 > 0 },     c > 0,

whose sectional curvature is -c.  Points are stored as (d+1)-vectors whose
first coordinate is the time-like one.

NOTE ON EQ. (S6) OF THE PAPER
-----------------------------
The manuscript writes the logarithmic map as

    Log_x(y) = arcosh(a) / (sqrt(c) sqrt(a^2 - 1)) * ( c y + c^2 <x,y>_L x ),
    a = -c <x,y>_L .

Writing u = y + c <x,y>_L x one has ||u||_L = sqrt(a^2 - 1) / sqrt(c), so the
expression above has Lorentz norm sqrt(c) * d(x,y) rather than d(x,y).  The
identity ||Log_x(y)||_L = d(x,y) fixes the constant, giving

    Log_x(y) = arcosh(a) / sqrt(a^2 - 1) * ( y + c <x,y>_L x ),

which is what this module implements and what makes Exp_x(Log_x(y)) = y hold
numerically (see tests/test_lorentz.py).  The manuscript's constant appears to
be a typographical slip; it does not affect any statement in the paper, since
every result is phrased through d(.,.) rather than through the raw map.
"""

from __future__ import annotations

import torch

# Numerical guards.  EPS keeps arcosh and the division by sqrt(a^2 - 1) away
# from their singularities at a = 1 (i.e. x = y); MAX_NORM bounds the tangent
# norm so that sinh/cosh do not overflow in float32.
EPS = 1e-7
MAX_TANGENT_NORM = 32.0


def lorentz_inner(x: torch.Tensor, y: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    """<x, y>_L = -x_0 y_0 + sum_j x_j y_j.  Eq. (S1)."""
    prod = x * y
    time = prod[..., :1]
    space = prod[..., 1:].sum(dim=-1, keepdim=True)
    out = space - time
    return out if keepdim else out.squeeze(-1)


def lorentz_norm(u: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    """sqrt(<u,u>_L) for space-like u, clamped at 0 from below."""
    return lorentz_inner(u, u, keepdim=keepdim).clamp_min(EPS).sqrt()


def origin(c: torch.Tensor | float, dim: int, *, device=None, dtype=None) -> torch.Tensor:
    """o_c = [1/sqrt(c), 0, ..., 0].  Eq. (S4).  Returns shape (d+1,)."""
    if not torch.is_tensor(c):
        c = torch.tensor(float(c), device=device, dtype=dtype)
    o = torch.zeros(dim + 1, device=c.device, dtype=c.dtype)
    o[0] = c.reciprocal().sqrt()
    return o


def project_to_hyperboloid(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Set the time coordinate so that <x,x>_L = -1/c exactly.

    Used after any operation that could accumulate drift off the manifold.
    """
    space = x[..., 1:]
    time = (1.0 / c + space.pow(2).sum(dim=-1, keepdim=True)).clamp_min(EPS).sqrt()
    return torch.cat([time, space], dim=-1)


def project_to_tangent(x: torch.Tensor, u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Project u onto T_x H^d_c, i.e. enforce <x,u>_L = 0."""
    return u + c * lorentz_inner(x, u) * x


def expmap(x: torch.Tensor, u: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exp^c_x(u).  Eq. (S5).

    x : (..., d+1) points on the manifold
    u : (..., d+1) tangent vectors at x
    """
    u = project_to_tangent(x, u, c)
    sqrt_c = c.sqrt()
    max_norm = MAX_TANGENT_NORM / sqrt_c.clamp_min(EPS)
    norm = lorentz_norm(u).clamp_min(EPS)
    norm = torch.minimum(norm, max_norm.expand_as(norm))
    theta = sqrt_c * norm
    out = torch.cosh(theta) * x + torch.sinh(theta) * u / (sqrt_c * norm)
    return project_to_hyperboloid(out, c)


def logmap(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Log^c_x(y), the inverse of :func:`expmap`.  Corrected form of Eq. (S6)."""
    alpha = (-c * lorentz_inner(x, y)).clamp_min(1.0 + EPS)
    denom = (alpha.pow(2) - 1.0).clamp_min(EPS).sqrt()
    u = y + c * lorentz_inner(x, y) * x
    return torch.acosh(alpha) / denom * u


def dist(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Geodesic distance d^c_H(x, y).  Eq. (S3).  Shape (..., 1)."""
    alpha = (-c * lorentz_inner(x, y)).clamp_min(1.0 + EPS)
    return torch.acosh(alpha) / c.sqrt()


def expmap0(u_space: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exp at the origin from a purely space-like tangent vector.

    u_space : (..., d) -- the vector is lifted to [0, u_space].
    """
    zeros = torch.zeros_like(u_space[..., :1])
    u = torch.cat([zeros, u_space], dim=-1)
    o = origin(c, u_space.shape[-1]).to(u_space.dtype).expand_as(u)
    return expmap(o, u, c)


def logmap0(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Log at the origin, returning the space-like part only.  Shape (..., d)."""
    o = origin(c, x.shape[-1] - 1).to(x.dtype).expand_as(x)
    return logmap(o, x, c)[..., 1:]


def transport_between_curvatures(
    x: torch.Tensor, c_from: torch.Tensor, c_to: torch.Tensor
) -> torch.Tensor:
    """Move a point between curvatures through the origin tangent space.

    Implements Eqs. (31)-(32): the origin-tangent coordinates are rescaled by
    S = sqrt(c_from / c_to), which preserves the normalised radial position.
    """
    v = logmap0(x, c_from)
    v = (c_from / c_to).sqrt() * v
    return expmap0(v, c_to)


def geodesic_step(x: torch.Tensor, y: torch.Tensor, eta: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Move x a fraction eta along the geodesic towards y.  Eq. (30)."""
    return expmap(x, eta * logmap(x, y, c), c)


def frechet_mean(
    z: torch.Tensor,
    w: torch.Tensor,
    c: torch.Tensor,
    *,
    inner_steps: int = 1,
    eta_fm: float = 1.0,
) -> torch.Tensor:
    """Weighted Frechet mean of Eq. (26), computed as in Eqs. (27)-(28).

    z : (B, V, d+1) hyperbolic points
    w : (B, V)      non-negative weights summing to one over V
    inner_steps : M.  The paper trains with M = 1, in which case the result is
        an *approximate* Frechet mean; larger M refines it (Fig. 3b).

    Returns (B, d+1).
    """
    w = w.unsqueeze(-1)                              # (B, V, 1)

    # Eq. (27): initialise in the origin tangent space.
    tangent0 = logmap0(z, c)                         # (B, V, d)
    m = expmap0((w * tangent0).sum(dim=1), c)        # (B, d+1)

    # Eq. (28): intrinsic refinement at fixed curvature.
    for _ in range(inner_steps):
        m_exp = m.unsqueeze(1).expand_as(z)
        xi = (w * logmap(m_exp, z, c)).sum(dim=1)    # (B, d+1)
        m = expmap(m, eta_fm * xi, c)
    return m


def pairwise_dist(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """All pairwise geodesic distances between two sets of points.

    x : (B, d+1), y : (M, d+1)  ->  (B, M)
    """
    inner = -x[:, None, 0] * y[None, :, 0] + (x[:, None, 1:] * y[None, :, 1:]).sum(-1)
    alpha = (-c * inner).clamp_min(1.0 + EPS)
    return torch.acosh(alpha) / c.sqrt()
