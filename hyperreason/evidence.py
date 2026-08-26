"""Hypothesis-conditioned evidence, Eqs. (15)-(22).

Everything here is computed from the per-view soft assignments q^(v,t) only.
No reliability coefficient enters, which is the point of the construction
(Lemma 2): a view's current weight must not shape the reference it is judged
against.

All functions accept an observation mask so that missing views take part in
nothing -- neither the probe, nor peer coherence, nor any normalisation.
"""

from __future__ import annotations

import torch

EPS = 1e-8


def normalised_entropy(p: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """U(p) = -(1/log K) sum_k p_k log(p_k + eps).  Eq. (16).

    p : (..., K) on the simplex.  Returns (..., 1) in [0, 1].
    """
    k = p.shape[-1]
    ent = -(p * torch.log(p + eps)).sum(dim=-1, keepdim=True)
    return (ent / torch.log(torch.tensor(float(k), device=p.device, dtype=p.dtype))).clamp(0.0, 1.0)


def leave_one_view_out_probe(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Unweighted masked leave-one-observed-view-out probe.  Eq. (15).

    q    : (B, V, K) per-view hypotheses
    mask : (B, V)    1 for observed views, 0 for missing

    Returns (B, V, K).  For view v the probe averages the hypotheses of the
    *observed* peers, with denominator |O_i| - 1.  Views with no observed peer
    receive a uniform probe, which makes both conflict and disambiguation
    vanish for them rather than fabricating a reference.

    Cost is O(BVK): the sum S_i is formed once and each probe is a subtraction.
    """
    b, v, k = q.shape
    m = mask.unsqueeze(-1)                                  # (B, V, 1)
    q_masked = q * m
    s = q_masked.sum(dim=1, keepdim=True)                   # (B, 1, K)
    n_obs = mask.sum(dim=1, keepdim=True).unsqueeze(-1)     # (B, 1, 1)

    denom = (n_obs - m).clamp_min(1.0)                      # |O_i| - 1 for observed v
    probe = (s - q_masked) / denom

    # views with no observed peer -> uniform reference
    has_peer = ((n_obs - m) > 0.5).expand_as(probe)
    uniform = torch.full_like(probe, 1.0 / k)
    probe = torch.where(has_peer, probe, uniform)
    return probe / probe.sum(dim=-1, keepdim=True).clamp_min(EPS)


def support(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """e_sup = sum_k min(P_k, Q_k).  Eq. (17).  Returns (..., 1)."""
    return torch.minimum(p, q).sum(dim=-1, keepdim=True)


def conflict(p: torch.Tensor, q: torch.Tensor, e_sup: torch.Tensor,
             u_p: torch.Tensor | None = None, u_q: torch.Tensor | None = None) -> torch.Tensor:
    """e_cfl = [1-U(P)][1-U(Q)][1-e_sup].  Eq. (18).

    u_p / u_q may be supplied when they have already been masked (a missing
    view is assigned U(P) = 1, which makes its conflict vanish identically).
    """
    if u_p is None:
        u_p = normalised_entropy(p)
    if u_q is None:
        u_q = normalised_entropy(q)
    return (1.0 - u_p) * (1.0 - u_q) * (1.0 - e_sup)


def product_hypothesis(p: torch.Tensor, q: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """rho_k proportional to P_k Q_k + eps.  Eq. (19).

    The additive eps keeps rho on the simplex even when P and Q have disjoint
    support, so U(rho) is always the entropy of a genuine distribution.
    """
    num = p * q + eps
    return num / num.sum(dim=-1, keepdim=True)


def disambiguation(p: torch.Tensor, q: torch.Tensor,
                   u_q: torch.Tensor | None = None) -> torch.Tensor:
    """e_dis = U(Q) [1 - U(rho)].  Eq. (20).

    Boundary case (Lemma 3, part 3): as U(Q) -> 1 the product hypothesis tends
    to P, so e_dis -> 1 - U(P) and the signal degenerates to the confidence of
    the view itself.  Against uninformative peers the evidence alone therefore
    cannot separate a confidently correct view from a confidently wrong one.
    """
    if u_q is None:
        u_q = normalised_entropy(q)
    rho = product_hypothesis(p, q)
    return u_q * (1.0 - normalised_entropy(rho))


def peer_coherence(q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """gamma^(v) over observed peers.  Eqs. (21)-(22).

    q    : (B, V, K)
    mask : (B, V)
    Returns (B, V, 1).  Equals 1 when fewer than two observed peers exist,
    matching the V = 2 convention of the paper.

    This is the only component quadratic in V.
    """
    b, v, k = q.shape
    m = mask.unsqueeze(-1)
    qm = q * m

    # a^(u,u') = sum_k min(q^u_k, q^u'_k)  for every ordered pair
    a = torch.minimum(qm.unsqueeze(2), qm.unsqueeze(1)).sum(-1)      # (B, V, V)
    valid = mask.unsqueeze(2) * mask.unsqueeze(1)                     # (B, V, V)
    eye = torch.eye(v, device=q.device, dtype=q.dtype).unsqueeze(0)
    a = a * valid * (1.0 - eye)
    valid = valid * (1.0 - eye)

    total = a.sum(dim=(1, 2), keepdim=False) / 2.0                    # (B,)
    n_pairs = valid.sum(dim=(1, 2)) / 2.0                             # (B,)

    # remove the pairs that involve v itself
    row = (a.sum(dim=2))                                              # (B, V)
    row_pairs = valid.sum(dim=2)                                      # (B, V)

    peer_sum = total.unsqueeze(1) - row                               # (B, V)
    peer_pairs = n_pairs.unsqueeze(1) - row_pairs                     # (B, V)

    gamma = torch.where(peer_pairs > 0.5, peer_sum / peer_pairs.clamp_min(1.0),
                        torch.ones_like(peer_sum))
    return gamma.unsqueeze(-1) * mask.unsqueeze(-1) + (1.0 - mask.unsqueeze(-1))


def evidence_triple(q: torch.Tensor, mask: torch.Tensor):
    """Compute (e_sup, e_cfl, e_dis, gamma, probe, U(P), U(Q)).

    q    : (B, V, K)
    mask : (B, V)

    A missing view is assigned U(P) = 1 explicitly, so its conflict term
    vanishes and the recurrent cell receives a signature of absence rather
    than a misleading vote.
    """
    probe = leave_one_view_out_probe(q, mask)
    m = mask.unsqueeze(-1)

    u_p = normalised_entropy(q)
    u_p = u_p * m + (1.0 - m)          # missing view -> U(P) = 1
    u_q = normalised_entropy(probe)

    e_sup = support(q, probe) * m
    e_cfl = conflict(q, probe, e_sup, u_p=u_p, u_q=u_q)
    e_dis = disambiguation(q, probe, u_q=u_q) * m
    gamma = peer_coherence(q, mask)
    return e_sup, e_cfl, e_dis, gamma, probe, u_p, u_q
