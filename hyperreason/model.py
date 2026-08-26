"""HyperReason model, Section IV of the paper.

One forward pass unrolls T reasoning steps.  At each step the views form
hypotheses in the current Lorentz geometry (Eq. 13), each is assessed against
the unweighted masked probe (Eq. 15), a recurrent cell turns that evidence into
sample-specific reliability (Eqs. 23-25), and the reliability drives the
weighted Frechet consensus (Eq. 26) and the geodesic refinement (Eqs. 29-32).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import lorentz as L
from .evidence import evidence_triple, normalised_entropy

EPS = 1e-8


@dataclass
class HyperReasonConfig:
    view_dims: list[int]
    n_clusters: int
    latent_dim: int = 256          # d
    recurrent_dim: int = 64        # d_R
    hidden_dim: int = 512          # encoder width
    steps: int = 3                 # T
    inner_steps: int = 1           # M  (paper trains with M = 1)
    tau: float = 0.1               # Eq. (13)
    tau_p: float = 0.5             # Eq. (34), 0 < tau_p < 1
    c_min: float = 0.1
    c_max: float = 5.0
    s_min: float = 0.1             # Eq. (8)
    eta_max: float = 0.5           # Eq. (29)
    eta_fm: float = 1.0            # Eq. (28)
    use_gates: bool = True         # confidence gates in Eqs. (18), (20)
    use_coherence: bool = True     # gamma in Eq. (22)
    use_recurrence: bool = True    # GRU vs memoryless MLP
    use_probe: bool = True         # unweighted probe vs weighted reference
    weighting: str = "learned"     # learned | closed_form | attention | global | uniform
    euclidean: bool = False        # ablation: disable the manifold
    learn_curvature: bool = True   # iteration-dependent c^(t)
    learn_radius: bool = True      # sample- and view-specific s
    closed_form_rho: float = 0.1


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class HyperReason(nn.Module):
    def __init__(self, cfg: HyperReasonConfig):
        super().__init__()
        self.cfg = cfg
        V, d, K = len(cfg.view_dims), cfg.latent_dim, cfg.n_clusters

        # Eq. (5): view-specific encoders.
        self.encoders = nn.ModuleList(
            [_mlp([dv, cfg.hidden_dim, d]) for dv in cfg.view_dims]
        )
        # Eq. (6): learnable transform giving the normalised semantic direction.
        self.direction = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(V)])

        # Eq. (7): one curvature logit per reasoning step (shared across samples).
        self.kappa = nn.Parameter(torch.zeros(cfg.steps + 1))

        # Eq. (8): radial head, fed with h and the previous geometric state.
        self.radius_head = _mlp([d + 1 + V, cfg.hidden_dim // 2, 1])

        # Eq. (12): cluster prototypes as tangent parameters at the origin.
        self.prototypes = nn.Parameter(torch.randn(K, d) * 0.1)

        # Eqs. (23)-(25): recurrent reliability.
        cell_in = 9
        if cfg.use_recurrence:
            self.cell = nn.GRUCell(cell_in, cfg.recurrent_dim)
        else:
            self.cell = _mlp([cell_in, cfg.recurrent_dim, cfg.recurrent_dim])
        self.reliability_head = _mlp([cfg.recurrent_dim, cfg.recurrent_dim // 2, 1])

        # Eq. (29): reliability-dependent refinement strength.
        self.eta_head = _mlp([4, 32, 1])

        # attention ablation
        self.attention = _mlp([d, 128, 1])
        # global-weight ablation
        self.global_logits = nn.Parameter(torch.zeros(V))

    # ------------------------------------------------------------------ geometry
    def curvature(self, t: int) -> torch.Tensor:
        """c^(t) of Eq. (7).  Fixed at c_min when curvature adaptation is off."""
        cfg = self.cfg
        if not cfg.learn_curvature:
            return torch.tensor(cfg.c_min, device=self.kappa.device, dtype=self.kappa.dtype)
        k = self.kappa[t] if cfg.learn_curvature else self.kappa[0]
        return cfg.c_min + (cfg.c_max - cfg.c_min) * torch.sigmoid(k)

    def radius(self, h: torch.Tensor, geom_state: torch.Tensor) -> torch.Tensor:
        """s_i^(v,t) of Eq. (8).  h : (B, d), geom_state : (B, 1 + V)."""
        if not self.cfg.learn_radius:
            return torch.ones(h.shape[0], 1, device=h.device, dtype=h.dtype)
        raw = self.radius_head(torch.cat([h, geom_state], dim=-1))
        return self.cfg.s_min + F.softplus(raw)

    # ------------------------------------------------------------------ hypotheses
    def view_hypotheses(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """q^(v,t) of Eq. (13).  z : (B, V, d+1) -> (B, V, K)."""
        protos = L.expmap0(self.prototypes, c)                   # (K, d+1)
        b, v, _ = z.shape
        dist = L.pairwise_dist(z.reshape(b * v, -1), protos, c)  # (B*V, K)
        logits = -dist.pow(2) / self.cfg.tau
        return torch.softmax(logits, dim=-1).reshape(b, v, -1)

    # ------------------------------------------------------------------ reliability
    def _reliability(self, feats, hidden, mask, prev_w, evid):
        """Eqs. (24)-(25) plus the weighting ablations."""
        cfg = self.cfg
        b, v, _ = feats.shape
        e_sup, e_cfl, e_dis = evid

        if cfg.weighting == "uniform":
            w = mask / mask.sum(1, keepdim=True).clamp_min(1.0)
            return w, hidden
        if cfg.weighting == "global":
            logits = self.global_logits.unsqueeze(0).expand(b, v)
        elif cfg.weighting == "closed_form":
            logits = ((e_sup + e_dis - e_cfl).squeeze(-1)) / cfg.closed_form_rho
        else:
            flat = feats.reshape(b * v, -1)
            if cfg.use_recurrence:
                hidden = self.cell(flat, hidden)
            else:
                hidden = self.cell(flat)
            logits = self.reliability_head(hidden).reshape(b, v)

        logits = logits.masked_fill(mask < 0.5, float("-inf"))
        w = torch.softmax(logits, dim=-1)
        return torch.nan_to_num(w, nan=0.0), hidden

    # ------------------------------------------------------------------ forward
    def forward(self, xs: list[torch.Tensor], mask: torch.Tensor | None = None) -> dict:
        """xs : list of V tensors (B, d_v).  mask : (B, V) with 1 = observed."""
        cfg = self.cfg
        B = xs[0].shape[0]
        V = len(xs)
        dev, dtype = xs[0].device, xs[0].dtype
        if mask is None:
            mask = torch.ones(B, V, device=dev, dtype=dtype)

        # Eqs. (5)-(6): encode and split direction from radial placement.
        h = torch.stack([enc(x) for enc, x in zip(self.encoders, xs)], dim=1)   # (B,V,d)
        dirs = torch.stack(
            [F.normalize(lin(h[:, v]), p=2, dim=-1, eps=0.0) for v, lin in enumerate(self.direction)],
            dim=1,
        )
        dirs = torch.nan_to_num(dirs, nan=0.0)

        c0 = self.curvature(0)
        geom = torch.zeros(B, 1 + V, device=dev, dtype=dtype)                  # G^(-1) = 0
        s0 = torch.stack([self.radius(h[:, v], geom) for v in range(V)], 1)    # (B,V,1)

        # Eq. (9): the only step where the direction sets the ray.
        z = L.expmap0((s0 * dirs).reshape(B * V, -1), c0).reshape(B, V, -1)

        w_prev = mask / mask.sum(1, keepdim=True).clamp_min(1.0)               # w^(-1) = 1/|O|
        hidden = torch.zeros(B * V, cfg.recurrent_dim, device=dev, dtype=dtype)

        trace = {"w": [], "c": [], "energy": [], "q": []}

        for t in range(cfg.steps):
            c = self.curvature(t)
            q_v = self.view_hypotheses(z, c)                                   # (B,V,K)
            q_cons = (w_prev.unsqueeze(-1) * q_v).sum(1)                       # Eq. (14)

            if cfg.use_probe:
                e_sup, e_cfl, e_dis, gamma, probe, u_p, u_q = evidence_triple(q_v, mask)
            else:
                # ablation: reliability-weighted reference of Eq. (S9)
                ref = q_cons.unsqueeze(1).expand_as(q_v)
                from .evidence import support, conflict, disambiguation, peer_coherence
                u_p = normalised_entropy(q_v) * mask.unsqueeze(-1) + (1 - mask.unsqueeze(-1))
                u_q = normalised_entropy(ref)
                e_sup = support(q_v, ref) * mask.unsqueeze(-1)
                e_cfl = conflict(q_v, ref, e_sup, u_p=u_p, u_q=u_q)
                e_dis = disambiguation(q_v, ref, u_q=u_q) * mask.unsqueeze(-1)
                gamma = peer_coherence(q_v, mask)

            if not cfg.use_gates:                       # drop the confidence gates
                e_cfl = (1.0 - e_sup) * mask.unsqueeze(-1)
                e_dis = (1.0 - normalised_entropy(q_v)) * mask.unsqueeze(-1)
            if not cfg.use_coherence:
                gamma = torch.ones_like(gamma)

            s_t = torch.stack([self.radius(h[:, v], geom) for v in range(V)], 1)

            # Eq. (23): the recurrent cell input.
            feats = torch.cat(
                [e_sup, e_cfl, e_dis, gamma, w_prev.unsqueeze(-1),
                 normalised_entropy(q_v), normalised_entropy(q_cons).unsqueeze(1).expand(B, V, 1),
                 s_t, c.expand(B, V, 1)],
                dim=-1,
            )
            if cfg.weighting == "attention":
                logits = self.attention(h).squeeze(-1).masked_fill(mask < 0.5, float("-inf"))
                w = torch.nan_to_num(torch.softmax(logits, -1), nan=0.0)
            else:
                w, hidden = self._reliability(feats, hidden, mask, w_prev, (e_sup, e_cfl, e_dis))

            # Eqs. (26)-(28): reliability-weighted (approximate) Frechet consensus.
            z_bar = L.frechet_mean(z, w, c, inner_steps=cfg.inner_steps, eta_fm=cfg.eta_fm)

            with torch.no_grad():
                d2 = L.dist(z, z_bar.unsqueeze(1).expand_as(z), c).squeeze(-1) ** 2
                trace["energy"].append(float((w * d2).sum(-1).mean()))

            # Eq. (29): refinement strength scales with reliability.
            eta_in = torch.cat([e_sup, e_cfl, e_dis, w.unsqueeze(-1)], dim=-1)
            eta = cfg.eta_max * w.unsqueeze(-1) * torch.sigmoid(self.eta_head(eta_in))

            # Eq. (30): move each view along the geodesic towards the consensus.
            z_hat = L.geodesic_step(z, z_bar.unsqueeze(1).expand_as(z), eta, c)

            # Eqs. (31)-(32): transport to the next curvature, then re-apply the radius.
            c_next = self.curvature(t + 1)
            z_next = L.transport_between_curvatures(
                z_hat.reshape(B * V, -1), c, c_next).reshape(B, V, -1)
            if cfg.learn_radius:
                tan = L.logmap0(z_next.reshape(B * V, -1), c_next).reshape(B, V, -1)
                s_next = torch.stack([self.radius(h[:, v], geom) for v in range(V)], 1)
                tan = F.normalize(tan, p=2, dim=-1, eps=1e-12) * s_next
                z_next = L.expmap0(tan.reshape(B * V, -1), c_next).reshape(B, V, -1)

            geom = torch.cat([c.expand(B, 1), s_t.squeeze(-1)], dim=-1)
            trace["w"].append(w.detach())
            trace["c"].append(float(c.detach()))
            trace["q"].append(q_v.detach())
            z, w_prev = z_next, w

        # read-out pass, Eq. (14) with w^(T-1)
        c_T = self.curvature(cfg.steps)
        q_v_T = self.view_hypotheses(z, c_T)
        q_T = (w_prev.unsqueeze(-1) * q_v_T).sum(1)
        q_T = q_T / q_T.sum(-1, keepdim=True).clamp_min(EPS)

        return {
            "q": q_T, "q_views": q_v_T, "w": w_prev, "z": z,
            "c_T": c_T, "mask": mask, "trace": trace,
            "assign": q_T.argmax(-1),
        }
