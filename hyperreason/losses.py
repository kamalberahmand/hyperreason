"""Training objectives, Eqs. (33)-(38)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import lorentz as L

EPS = 1e-8


@dataclass
class LossConfig:
    lam: float = 1.0        # lambda, weight on L_rea
    mu: float = 0.5         # mu, weight on L_geo
    beta: float = 0.5       # view-alignment weight in Eq. (35)
    beta_h: float = 1.0     # cluster-balance weight in Eq. (35)
    rho: float = 0.1        # teacher temperature, Eq. (36)
    rho_h: float = 0.05     # reliability-entropy weight, Eq. (37)
    rho_s: float = 0.1      # reliability-smoothness weight, Eq. (37)
    rho_p: float = 0.1      # prototype-margin weight, Eq. (38)
    rho_g: float = 1e-3     # curvature/radius decay, Eq. (38)
    margin: float = 2.0     # m in Eq. (38)
    proto_margin: float = 1.0   # m_p in Eq. (38)
    teacher: str = "weighted"   # weighted | unweighted | loo


def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(p || q), summed over the last axis."""
    return (p * (torch.log(p + EPS) - torch.log(q + EPS))).sum(-1)


def target_distribution(q: torch.Tensor, tau_p: float) -> torch.Tensor:
    """Sharpened, detached target p of Eq. (34)."""
    p = q.detach().clamp_min(EPS).pow(1.0 / tau_p)
    return p / p.sum(-1, keepdim=True)


def clustering_loss(q: torch.Tensor, q_views: torch.Tensor, mask: torch.Tensor,
                    p: torch.Tensor, cfg: LossConfig) -> torch.Tensor:
    """L_clu of Eq. (35)."""
    term_cons = _kl(p, q).mean()

    m = mask
    per_view = _kl(p.unsqueeze(1).expand_as(q_views), q_views) * m
    term_views = per_view.sum() / m.sum().clamp_min(1.0)

    q_bar = q.mean(0)
    entropy = -(q_bar * torch.log(q_bar + EPS)).sum()
    return term_cons + cfg.beta * term_views - cfg.beta_h * entropy


def reliability_teacher(p: torch.Tensor, q_views: torch.Tensor, mask: torch.Tensor,
                        cfg: LossConfig) -> torch.Tensor:
    """w* of Eq. (36), with the two decoupled alternatives of Table S3.

    weighted   : r = -KL(p || q^(v)), p built from the weighted consensus
    unweighted : p replaced by the unweighted mean of the view hypotheses
    loo        : each view scored against a target built without that view
    """
    B, V, K = q_views.shape
    if cfg.teacher == "unweighted":
        denom = mask.sum(1, keepdim=True).clamp_min(1.0)          # (B, 1)
        p_use = ((q_views * mask.unsqueeze(-1)).sum(1) / denom).detach()   # (B, K)
        r = -_kl(p_use.unsqueeze(1).expand_as(q_views), q_views)
    elif cfg.teacher == "loo":
        m = mask.unsqueeze(-1)
        s = (q_views * m).sum(1, keepdim=True)
        n = mask.sum(1, keepdim=True).unsqueeze(-1)
        p_loo = ((s - q_views * m) / (n - m).clamp_min(1.0)).detach()
        r = -_kl(p_loo, q_views)
    else:
        r = -_kl(p.unsqueeze(1).expand_as(q_views), q_views)

    r = r.masked_fill(mask < 0.5, float("-inf"))
    return torch.nan_to_num(torch.softmax(r / cfg.rho, dim=-1), nan=0.0).detach()


def reasoning_loss(w_hist: list[torch.Tensor], w_star: torch.Tensor,
                   mask: torch.Tensor, cfg: LossConfig) -> torch.Tensor:
    """L_rea of Eq. (37), averaged over the reasoning steps."""
    total = q_terms = 0.0
    prev = None
    for w in w_hist:
        kl = _kl(w_star, w).mean()
        ent = -(w * torch.log(w + EPS)).sum(-1).mean()
        smooth = torch.zeros((), device=w.device, dtype=w.dtype)
        if prev is not None:
            smooth = ((w - prev) ** 2).sum(-1).mean()
        total = total + kl - cfg.rho_h * ent + cfg.rho_s * smooth
        prev = w
        q_terms += 1
    return total / max(q_terms, 1)


def geometric_loss(z: torch.Tensor, mask: torch.Tensor, prototypes: torch.Tensor,
                   kappa_T: torch.Tensor, radii: torch.Tensor,
                   knn_idx: torch.Tensor | None, c: torch.Tensor,
                   cfg: LossConfig) -> torch.Tensor:
    """L_geo of Eq. (38).

    z        : (B, V, d+1)
    knn_idx  : (B, V, k) indices into the batch, or None to skip the graph terms
    radii    : (B, V) the s_i^(v,T) actually used
    """
    B, V, _ = z.shape
    loss = torch.zeros((), device=z.device, dtype=z.dtype)

    if knn_idx is not None and knn_idx.numel() > 0:
        attract = repel = torch.zeros((), device=z.device, dtype=z.dtype)
        for v in range(V):
            zv = z[:, v]                                     # (B, d+1)
            d_all = L.pairwise_dist(zv, zv, c)               # (B, B)
            nn_mask = torch.zeros_like(d_all)
            nn_mask.scatter_(1, knn_idx[:, v], 1.0)
            nn_mask.fill_diagonal_(0.0)

            attract = attract + (nn_mask * d_all.pow(2)).sum() / nn_mask.sum().clamp_min(1.0)
            far = (1.0 - nn_mask)
            far = far - torch.eye(B, device=z.device, dtype=z.dtype)
            far = far.clamp_min(0.0)
            hinge = (cfg.margin - d_all).clamp_min(0.0).pow(2)
            repel = repel + (far * hinge).sum() / far.sum().clamp_min(1.0)
        loss = loss + (attract + repel) / V

    # prototype separation
    protos = L.expmap0(prototypes, c)
    dp = L.pairwise_dist(protos, protos, c)
    K = protos.shape[0]
    off = 1.0 - torch.eye(K, device=z.device, dtype=z.dtype)
    loss = loss + cfg.rho_p * ((cfg.proto_margin - dp).clamp_min(0.0).pow(2) * off).sum() / off.sum().clamp_min(1.0)

    # curvature and radial regularisation
    loss = loss + cfg.rho_g * (kappa_T.pow(2) + (radii * mask).pow(2).sum() / mask.sum().clamp_min(1.0))
    return loss


def total_loss(out: dict, model, cfg: LossConfig, knn_idx=None):
    """L = L_clu + lambda L_rea + mu L_geo.  Eq. (33)."""
    q, q_views, mask = out["q"], out["q_views"], out["mask"]
    p = target_distribution(q, model.cfg.tau_p)

    l_clu = clustering_loss(q, q_views, mask, p, cfg)
    w_star = reliability_teacher(p, q_views, mask, cfg)
    l_rea = reasoning_loss(out["trace"]["w"], w_star, mask, cfg)

    radii = torch.stack(
        [L.dist(out["z"][:, v], L.origin(out["c_T"], out["z"].shape[-1] - 1)
                .to(out["z"].dtype).expand_as(out["z"][:, v]), out["c_T"]).squeeze(-1)
         for v in range(out["z"].shape[1])], dim=1)

    l_geo = geometric_loss(out["z"], mask, model.prototypes,
                           model.kappa[model.cfg.steps], radii, knn_idx, out["c_T"], cfg)

    total = l_clu + cfg.lam * l_rea + cfg.mu * l_geo
    return total, {"clu": float(l_clu.detach()), "rea": float(l_rea.detach()),
                   "geo": float(l_geo.detach()), "total": float(total.detach())}
