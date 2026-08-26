"""Datasets, k-NN graphs, corruption and missing-view simulation.

The eight benchmarks are those released with GCFAgg (CVPR 2023).  They are not
redistributed here; ``scripts/download_data.py`` prints where to obtain each
file.  Every benchmark is a MATLAB ``.mat`` archive holding a cell array of
view matrices and a label vector, which :func:`load_multiview_mat` normalises
into a common form.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# name -> (file, n_views, n_clusters).  Shapes follow Table S10 of the paper.
BENCHMARKS = {
    "prokaryotic":  ("prokaryotic.mat",  3, 4),
    "synthetic3d":  ("Synthetic3d.mat",  3, 3),
    "mnist_usps":   ("MNIST-USPS.mat",   2, 10),
    "ccv":          ("CCV.mat",          3, 20),
    "hdigit":       ("hdigit.mat",       2, 10),
    "cifar10":      ("cifar10.mat",      3, 10),
    "cifar100":     ("cifar100.mat",     3, 100),
    "youtubeface":  ("YouTubeFace.mat",  5, 31),
}


def _squeeze_views(raw) -> list[np.ndarray]:
    """Turn the many shapes a .mat cell array can take into a list of (n, d)."""
    views = []
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        items = raw.ravel().tolist()
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        items = [raw]
    for item in items:
        arr = np.asarray(item)
        while arr.dtype == object and arr.size == 1:
            arr = np.asarray(arr.item())
        arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise ValueError(f"expected a 2-D view matrix, got shape {arr.shape}")
        views.append(arr.astype(np.float32))
    return views


def load_multiview_mat(path: str | Path) -> tuple[list[np.ndarray], np.ndarray]:
    """Load a benchmark .mat file into (views, labels).

    Views are returned as (n, d_v) float32; labels as (n,) int64 starting at 0.
    Views stored transposed (d_v, n) are detected by matching against the label
    length and corrected.
    """
    from scipy.io import loadmat

    mat = loadmat(str(path))
    label_key = next((k for k in ("Y", "y", "gt", "label", "labels", "truelabel")
                      if k in mat), None)
    view_key = next((k for k in ("X", "x", "data", "fea", "features")
                     if k in mat), None)
    if label_key is None or view_key is None:
        raise KeyError(f"{path}: could not find view/label keys among {list(mat)}")

    labels = np.asarray(mat[label_key]).squeeze()
    while labels.dtype == object and labels.size == 1:
        labels = np.asarray(labels.item()).squeeze()
    labels = labels.astype(np.int64).ravel()
    n = labels.size

    views = []
    for arr in _squeeze_views(mat[view_key]):
        if arr.shape[0] != n and arr.shape[1] == n:
            arr = arr.T
        if arr.shape[0] != n:
            raise ValueError(f"{path}: view with {arr.shape} does not match {n} labels")
        views.append(np.ascontiguousarray(arr))

    # labels are 1-based in several of the released files
    if labels.min() > 0:
        labels = labels - labels.min()
    return views, labels


def standardise(views: list[np.ndarray]) -> list[np.ndarray]:
    """Zero-mean, unit-variance per feature, as used by the released baselines."""
    out = []
    for v in views:
        mu = v.mean(0, keepdims=True)
        sd = v.std(0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        out.append(((v - mu) / sd).astype(np.float32))
    return out


def knn_graph(views: list[np.ndarray], k: int = 10) -> np.ndarray:
    """Input-space k-NN indices per view, computed once before training.

    Returns (n, V, k) int64.  Used by the graph terms of Eq. (38).
    """
    from sklearn.neighbors import NearestNeighbors

    idx = []
    for v in views:
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(v))).fit(v)
        _, ind = nn.kneighbors(v)
        idx.append(ind[:, 1:])                      # drop self
    return np.stack(idx, axis=1).astype(np.int64)


# --------------------------------------------------------------------- corruption
def corrupt_views(views: list[np.ndarray], kind: str, ratio: float,
                  rng: np.random.Generator, view_id: int = 0) -> list[np.ndarray]:
    """Corrupt one view for the robustness study of Section VI-B4.

    kind  : 'gaussian' | 'salt_pepper' | 'outlier'
    ratio : fraction of samples of that view to corrupt
    """
    out = [v.copy() for v in views]
    v = out[view_id]
    n = v.shape[0]
    n_bad = int(round(ratio * n))
    if n_bad == 0:
        return out
    rows = rng.choice(n, size=n_bad, replace=False)

    if kind == "gaussian":
        v[rows] += rng.normal(0.0, 1.0, size=(n_bad, v.shape[1])).astype(np.float32)
    elif kind == "salt_pepper":
        m = rng.random((n_bad, v.shape[1])) < 0.2
        hi = v.max() if v.size else 1.0
        lo = v.min() if v.size else -1.0
        flip = rng.random((n_bad, v.shape[1])) < 0.5
        patch = v[rows]
        patch[m & flip] = hi
        patch[m & ~flip] = lo
        v[rows] = patch
    elif kind == "outlier":
        # confidently wrong rather than uninformative: replace by a far, coherent
        # point drawn from a shifted distribution
        shift = 5.0 * v.std(0, keepdims=True)
        v[rows] = (v[rng.choice(n, size=n_bad)] + shift).astype(np.float32)
    else:
        raise ValueError(f"unknown corruption '{kind}'")
    out[view_id] = v
    return out


def missing_mask(n: int, n_views: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Observation mask with the given missing rate, at least one view per sample."""
    mask = (rng.random((n, n_views)) >= rate).astype(np.float32)
    empty = mask.sum(1) == 0
    if empty.any():
        keep = rng.integers(0, n_views, size=int(empty.sum()))
        mask[np.where(empty)[0], keep] = 1.0
    return mask


# --------------------------------------------------------------------- dataset
@dataclass
class MultiViewData:
    views: list[np.ndarray]
    labels: np.ndarray
    mask: np.ndarray
    knn: np.ndarray | None

    @property
    def n(self) -> int:
        return len(self.labels)

    @property
    def n_views(self) -> int:
        return len(self.views)

    @property
    def dims(self) -> list[int]:
        return [v.shape[1] for v in self.views]

    @property
    def n_clusters(self) -> int:
        return int(self.labels.max()) + 1


class MultiViewDataset(Dataset):
    def __init__(self, data: MultiViewData):
        self.d = data

    def __len__(self):
        return self.d.n

    def __getitem__(self, i):
        xs = [torch.from_numpy(v[i]) for v in self.d.views]
        item = {
            "views": xs,
            "label": int(self.d.labels[i]),
            "mask": torch.from_numpy(self.d.mask[i]),
            "index": i,
        }
        return item


def collate(batch):
    n_views = len(batch[0]["views"])
    views = [torch.stack([b["views"][v] for b in batch]) for v in range(n_views)]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    mask = torch.stack([b["mask"] for b in batch])
    index = torch.tensor([b["index"] for b in batch], dtype=torch.long)
    return views, labels, mask, index


def build(name: str, root: str = "data", *, k: int = 10, standardize: bool = True,
          corruption: str | None = None, corrupt_ratio: float = 0.0,
          missing_rate: float = 0.0, seed: int = 0,
          with_knn: bool = True) -> MultiViewData:
    """Load a benchmark and apply optional corruption / missing-view masking."""
    if name not in BENCHMARKS:
        raise KeyError(f"unknown benchmark '{name}'; choose from {list(BENCHMARKS)}")
    fname, _, _ = BENCHMARKS[name]
    path = Path(root) / fname
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py --list` for sources."
        )
    views, labels = load_multiview_mat(path)
    if standardize:
        views = standardise(views)

    rng = np.random.default_rng(seed)
    if corruption and corrupt_ratio > 0:
        views = corrupt_views(views, corruption, corrupt_ratio, rng)

    mask = (missing_mask(len(labels), len(views), missing_rate, rng)
            if missing_rate > 0 else np.ones((len(labels), len(views)), dtype=np.float32))

    knn = knn_graph(views, k) if with_knn else None
    return MultiViewData(views=views, labels=labels, mask=mask, knn=knn)


def synthetic(n: int = 600, n_views: int = 3, dims=(30, 40, 50), n_clusters: int = 4,
              noise: float = 0.6, seed: int = 0, k: int = 10) -> MultiViewData:
    """A small synthetic benchmark, used by the smoke test and CI.

    Cluster structure is shared across views; each view applies its own random
    linear map and noise level, so views differ in how informative they are.
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, n_clusters, size=n)
    latent = rng.normal(0, 1, size=(n_clusters, 16))[labels]
    views = []
    for v in range(n_views):
        w = rng.normal(0, 1, size=(16, dims[v % len(dims)]))
        scale = noise * (1.0 + v)          # later views are noisier
        views.append((latent @ w + rng.normal(0, scale, size=(n, dims[v % len(dims)]))
                      ).astype(np.float32))
    views = standardise(views)
    mask = np.ones((n, n_views), dtype=np.float32)
    return MultiViewData(views=views, labels=labels.astype(np.int64), mask=mask,
                         knn=knn_graph(views, k))
