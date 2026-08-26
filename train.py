#!/usr/bin/env python3
"""Train HyperReason.

Examples
--------
    # smoke test, no data needed
    python train.py --dataset synthetic --epochs 30

    # a released benchmark
    python train.py --dataset ccv --data-root data --epochs 200 --seed 0

    # ablations from Table IV
    python train.py --dataset ccv --weighting uniform
    python train.py --dataset ccv --no-probe
    python train.py --dataset ccv --euclidean

    # robustness (Table V) and missing views
    python train.py --dataset ccv --corruption outlier --corrupt-ratio 0.4
    python train.py --dataset ccv --missing-rate 0.3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from hyperreason import HyperReason, HyperReasonConfig, LossConfig, total_loss, evaluate
from hyperreason.data import BENCHMARKS, MultiViewDataset, build, collate, synthetic


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="HyperReason training")
    d = p.add_argument_group("data")
    d.add_argument("--dataset", default="synthetic",
                   choices=list(BENCHMARKS) + ["synthetic"])
    d.add_argument("--data-root", default="data")
    d.add_argument("--knn", type=int, default=10, help="k for the graph terms of Eq. (38)")
    d.add_argument("--corruption", default=None,
                   choices=[None, "gaussian", "salt_pepper", "outlier"])
    d.add_argument("--corrupt-ratio", type=float, default=0.0)
    d.add_argument("--missing-rate", type=float, default=0.0)

    m = p.add_argument_group("model")
    m.add_argument("--latent-dim", type=int, default=256)
    m.add_argument("--recurrent-dim", type=int, default=64)
    m.add_argument("--steps", type=int, default=3, help="T")
    m.add_argument("--inner-steps", type=int, default=1, help="M")
    m.add_argument("--tau", type=float, default=0.1)
    m.add_argument("--tau-p", type=float, default=0.5)
    m.add_argument("--c-min", type=float, default=0.1)
    m.add_argument("--c-max", type=float, default=5.0)
    m.add_argument("--eta-max", type=float, default=0.5)
    m.add_argument("--weighting", default="learned",
                   choices=["learned", "closed_form", "attention", "global", "uniform"])
    m.add_argument("--no-probe", action="store_true", help="use the weighted reference")
    m.add_argument("--no-gates", action="store_true")
    m.add_argument("--no-coherence", action="store_true")
    m.add_argument("--no-recurrence", action="store_true")
    m.add_argument("--no-radius", action="store_true")
    m.add_argument("--fixed-curvature", action="store_true")
    m.add_argument("--euclidean", action="store_true")

    o = p.add_argument_group("optimisation")
    o.add_argument("--epochs", type=int, default=200)
    o.add_argument("--batch-size", type=int, default=256)
    o.add_argument("--lr", type=float, default=1e-3)
    o.add_argument("--weight-decay", type=float, default=0.0)
    o.add_argument("--lam", type=float, default=1.0)
    o.add_argument("--mu", type=float, default=0.5)
    o.add_argument("--teacher", default="weighted",
                   choices=["weighted", "unweighted", "loo"])
    o.add_argument("--warmup", type=int, default=20,
                   help="epochs of L_clu only before the reliability target is trusted")

    r = p.add_argument_group("run")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    r.add_argument("--eval-every", type=int, default=10)
    r.add_argument("--out", default="runs")
    r.add_argument("--tag", default="")
    r.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def full_pass(model, data, device, batch_size=512):
    """Assignments over the whole dataset."""
    model.eval()
    loader = DataLoader(MultiViewDataset(data), batch_size=batch_size,
                        shuffle=False, collate_fn=collate)
    preds, ws = [], []
    for views, _, mask, _ in loader:
        views = [v.to(device) for v in views]
        out = model(views, mask.to(device))
        preds.append(out["assign"].cpu())
        ws.append(out["w"].cpu())
    model.train()
    return torch.cat(preds).numpy(), torch.cat(ws).numpy()


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device(args.device)

    if args.dataset == "synthetic":
        data = synthetic(seed=args.seed, k=args.knn)
    else:
        data = build(args.dataset, args.data_root, k=args.knn,
                     corruption=args.corruption, corrupt_ratio=args.corrupt_ratio,
                     missing_rate=args.missing_rate, seed=args.seed)

    cfg = HyperReasonConfig(
        view_dims=data.dims, n_clusters=data.n_clusters,
        latent_dim=args.latent_dim, recurrent_dim=args.recurrent_dim,
        steps=args.steps, inner_steps=args.inner_steps,
        tau=args.tau, tau_p=args.tau_p,
        c_min=1e-4 if args.euclidean else args.c_min,
        c_max=1e-4 if args.euclidean else args.c_max,
        eta_max=args.eta_max, weighting=args.weighting,
        use_probe=not args.no_probe, use_gates=not args.no_gates,
        use_coherence=not args.no_coherence, use_recurrence=not args.no_recurrence,
        learn_radius=not (args.no_radius or args.euclidean),
        learn_curvature=not (args.fixed_curvature or args.euclidean),
        euclidean=args.euclidean,
    )
    loss_cfg = LossConfig(lam=args.lam, mu=args.mu, teacher=args.teacher)

    model = HyperReason(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())

    loader = DataLoader(MultiViewDataset(data), batch_size=args.batch_size,
                        shuffle=True, collate_fn=collate, drop_last=False)
    knn_all = torch.from_numpy(data.knn) if data.knn is not None else None

    tag = args.tag or f"{args.dataset}_seed{args.seed}"
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = {"ACC": -1.0}

    if not args.quiet:
        print(f"{args.dataset}: n={data.n} V={data.n_views} K={data.n_clusters} "
              f"dims={data.dims} | {n_params/1e6:.2f}M params | device={device}")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_loss, n_batches = 0.0, 0
        for views, _, mask, index in loader:
            views = [v.to(device) for v in views]
            mask = mask.to(device)

            out = model(views, mask)

            # restrict the k-NN graph to within-batch neighbours
            knn_batch = None
            if knn_all is not None:
                pos = torch.full((data.n,), -1, dtype=torch.long)
                pos[index] = torch.arange(len(index))
                nb = knn_all[index]                       # (B, V, k) global ids
                nb = pos[nb]                              # -> local ids or -1
                nb = torch.where(nb < 0, torch.zeros_like(nb), nb)
                knn_batch = nb.to(device)

            loss, parts = total_loss(out, model, loss_cfg, knn_idx=knn_batch)
            if epoch <= args.warmup:
                loss = loss - loss_cfg.lam * parts["rea"]     # clustering-first warm-up

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += parts["total"]
            n_batches += 1

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            pred, w = full_pass(model, data, device)
            scores = evaluate(data.labels, pred)
            rec = {"epoch": epoch, "loss": ep_loss / max(n_batches, 1), **scores,
                   "c": [float(model.curvature(t).detach()) for t in range(cfg.steps + 1)],
                   "w_mean": w.mean(0).tolist()}
            history.append(rec)
            if scores["ACC"] > best["ACC"]:
                best = {**scores, "epoch": epoch}
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__},
                           out_dir / "best.pt")
            if not args.quiet:
                print(f"  ep {epoch:4d}  loss {rec['loss']:8.4f}  "
                      f"ACC {scores['ACC']:6.2f}  NMI {scores['NMI']:6.2f}  "
                      f"c={[round(x,2) for x in rec['c']]}")

    elapsed = time.time() - t0
    summary = {"args": vars(args), "best": best, "history": history,
               "params": n_params, "seconds": elapsed,
               "sec_per_epoch": elapsed / max(args.epochs, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if not args.quiet:
        print(f"best: ACC {best['ACC']:.2f}  NMI {best['NMI']:.2f} "
              f"(epoch {best['epoch']})  |  {elapsed:.1f}s "
              f"({elapsed/max(args.epochs,1):.2f}s/epoch)")
    return summary


if __name__ == "__main__":
    main()
