# HyperReason

Reference implementation of **HyperReason: Evidence-Guided Hyperbolic Reasoning for Reliable Multi-View Clustering**.

Multi-view clustering is treated as iterative inference rather than one-shot fusion. At each reasoning step every view forms a clustering hypothesis, is assessed against an *unweighted leave-one-view-out probe* built from its peers, and the resulting support / conflict / disambiguation evidence drives a recurrent estimate of sample-specific reliability. Those weights govern a weighted Fréchet consensus in Lorentzian hyperbolic space whose curvature and radial scale evolve alongside the clustering structure.

---

## Status of this code

Read this before using the numbers.

- The implementation follows the equations of the paper directly; each function names the equation it implements.
- The unit tests verify the properties the paper claims: the radial identity of Eq. (10), `Exp(Log(y)) = y`, the `O(c)` Euclidean limit of Proposition 1, monotone consensus energy under the inner loop of Proposition 2, and the Lemma 3 boundary case where disambiguation degenerates to view confidence.
- **Hyper-parameters other than those listed in the paper are placeholders.** The defaults in `configs/` reproduce the *method*, not the reported numbers. Fill them from your own training configuration before quoting results.
- Datasets are **not** redistributed. See [Data](#data).

If you are reproducing Table II, expect to tune `--lam`, `--mu`, `--tau-p`, `--warmup` and the loss coefficients in `hyperreason/losses.py` per benchmark.

---

## Install

```bash
git clone https://github.com/<user>/hyperreason.git
cd hyperreason
pip install -r requirements.txt
```

Python ≥ 3.10, PyTorch ≥ 2.0. CPU works; a GPU is worthwhile for CIFAR and YouTubeFace.

## Quick check

No data needed — trains on a built-in synthetic benchmark:

```bash
python train.py --dataset synthetic --epochs 40
```

```
synthetic: n=600 V=3 K=4 dims=[30, 40, 50] | 0.77M params | device=cpu
  ep   10  loss  -0.1755  ACC  77.33  NMI  86.87  c=[2.54, 2.54, 2.54, 2.58]
  ep   20  loss  -0.7280  ACC 100.00  NMI 100.00  c=[2.53, 2.53, 2.53, 2.60]
```

Run the tests:

```bash
pytest -q          # 40 tests
```

## Data

The eight benchmarks are those released with GCFAgg (Yan et al., CVPR 2023) and are not included here.

```bash
python scripts/download_data.py --list      # shows what is expected and what is present
```

Place the `.mat` files under `data/`. The loader handles the usual layouts (view cell array under `X`/`data`/`fea`, labels under `Y`/`gt`/`label`, views stored either `(n, d)` or `(d, n)`). Only per-feature standardisation is applied, so features match those used by the quoted baselines.

| key | file | n | V | K |
|---|---|---|---|---|
| `prokaryotic` | `prokaryotic.mat` | 551 | 3 | 4 |
| `synthetic3d` | `Synthetic3d.mat` | 600 | 3 | 3 |
| `mnist_usps` | `MNIST-USPS.mat` | 5,000 | 2 | 10 |
| `ccv` | `CCV.mat` | 6,773 | 3 | 20 |
| `hdigit` | `hdigit.mat` | 10,000 | 2 | 10 |
| `cifar10` | `cifar10.mat` | 50,000 | 3 | 10 |
| `cifar100` | `cifar100.mat` | 50,000 | 3 | 100 |
| `youtubeface` | `YouTubeFace.mat` | 101,499 | 5 | 31 |

## Usage

```bash
# a benchmark
python train.py --dataset ccv --data-root data --epochs 200 --seed 0

# ablations (Table IV)
python train.py --dataset ccv --weighting uniform      # uniform averaging
python train.py --dataset ccv --weighting global       # one weight per view
python train.py --dataset ccv --weighting attention    # attention weighting
python train.py --dataset ccv --no-probe               # reliability-weighted reference
python train.py --dataset ccv --no-gates               # drop the confidence gates
python train.py --dataset ccv --no-coherence           # drop peer coherence
python train.py --dataset ccv --no-recurrence          # memoryless MLP
python train.py --dataset ccv --steps 1                # T = 1
python train.py --dataset ccv --no-radius              # no radial adaptation
python train.py --dataset ccv --fixed-curvature        # no curvature schedule
python train.py --dataset ccv --euclidean              # full Euclidean ablation

# teacher variants (Table S3)
python train.py --dataset ccv --teacher unweighted
python train.py --dataset ccv --teacher loo

# robustness (Table V) and missing views
python train.py --dataset ccv --corruption outlier --corrupt-ratio 0.4
python train.py --dataset ccv --corruption gaussian --corrupt-ratio 0.2
python train.py --dataset ccv --missing-rate 0.3

# inner Frechet steps (Fig. 3b)
python train.py --dataset ccv --inner-steps 6
```

Each run writes `runs/<tag>/summary.json` with per-epoch ACC/NMI/ARI, the learned curvature schedule, mean reliability per view, parameter count and seconds per epoch, plus `best.pt`.

## Layout

```
hyperreason/
  lorentz.py    Lorentz model: inner product, exp/log, distance,
                curvature transport, weighted Frechet mean       Eqs. (S1)-(S7), (26)-(28), (31)-(32)
  evidence.py   masked leave-one-view-out probe, support,
                conflict, disambiguation, peer coherence         Eqs. (15)-(22)
  model.py      encoders, curvature schedule, radial adaptation,
                prototypes, recurrent reliability, refinement    Eqs. (5)-(14), (23)-(25), (29)-(30)
  losses.py     clustering, reliability and geometric objectives Eqs. (33)-(38)
  data.py       loaders, k-NN graphs, corruption, missing masks
  metrics.py    ACC via Hungarian matching, NMI, ARI
train.py        training loop and CLI
tests/          40 tests, including the identities above
```

### Equation index

| paper | code |
|---|---|
| (5)–(6) encoder, normalised direction | `model.HyperReason.forward` |
| (7) curvature schedule `c^(t)` | `model.HyperReason.curvature` |
| (8) radial adaptation `s_i^(v,t)` | `model.HyperReason.radius` |
| (9)–(10) initial placement, radial identity | `lorentz.expmap0`, `tests/test_lorentz.py` |
| (12)–(13) prototypes, view hypotheses | `model.HyperReason.view_hypotheses` |
| (15) unweighted masked probe | `evidence.leave_one_view_out_probe` |
| (16) normalised entropy | `evidence.normalised_entropy` |
| (17)–(20) support, conflict, disambiguation | `evidence.support/conflict/disambiguation` |
| (21)–(22) peer coherence | `evidence.peer_coherence` |
| (23)–(25) recurrent reliability | `model.HyperReason._reliability` |
| (26)–(28) weighted Fréchet consensus | `lorentz.frechet_mean` |
| (29)–(30) refinement strength, geodesic step | `model.HyperReason.forward`, `lorentz.geodesic_step` |
| (31)–(32) curvature transport | `lorentz.transport_between_curvatures` |
| (33)–(38) objectives | `losses.py` |

## A note on Eq. (S6)

The manuscript writes the logarithmic map with a factor `1/sqrt(c)` that makes `‖Log_x(y)‖_L = sqrt(c)·d(x,y)` rather than `d(x,y)`. This code implements the form that satisfies `‖Log_x(y)‖_L = d(x,y)` and `Exp_x(Log_x(y)) = y`, both checked in `tests/test_lorentz.py`. The discrepancy looks like a typographical slip and affects no statement in the paper, since every result is phrased through the distance. See the module docstring in `hyperreason/lorentz.py`.

## Citation

```bibtex
@article{berahmand2026hyperreason,
  title   = {HyperReason: Evidence-Guided Hyperbolic Reasoning for Reliable Multi-View Clustering},
  author  = {Berahmand, Kamal and Forouzandeh, Saman and Tamang, Lakpa and
             Mohammadi, Mehrnoush and Jalili, Mahdi},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). The benchmarks retain the licences of their original releases.
