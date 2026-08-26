#!/usr/bin/env python3
"""Where to obtain the eight benchmarks.

The datasets are third-party and are NOT redistributed with this repository.
All eight are those released with GCFAgg (Yan et al., CVPR 2023); place the
.mat files under --root (default ./data) and the loaders will find them.
"""
import argparse
from pathlib import Path

SOURCES = {
    "prokaryotic.mat": "Prokaryotic (551, 3 views, 4 clusters)",
    "Synthetic3d.mat": "Synthetic3d (600, 3 views, 3 clusters)",
    "MNIST-USPS.mat":  "MNIST-USPS (5,000, 2 views, 10 clusters)",
    "CCV.mat":         "Columbia Consumer Video (6,773, 3 views, 20 clusters)",
    "hdigit.mat":      "HDigit (10,000, 2 views, 10 clusters)",
    "cifar10.mat":     "CIFAR-10 deep features (50,000, 3 views, 10 clusters)",
    "cifar100.mat":    "CIFAR-100 deep features (50,000, 3 views, 100 clusters)",
    "YouTubeFace.mat": "YouTubeFace (101,499, 5 views, 31 clusters)",
}

NOTE = """
Obtaining the data
------------------
Every file below comes from the public release accompanying

    W. Yan et al., "GCFAgg: Global and cross-view feature aggregation for
    multi-view clustering", CVPR 2023.

Follow the dataset links in that paper's repository, download the .mat files
and place them in the directory passed as --root. Do not rename them.

The loaders accept the usual layouts (cell array of views under X/data/fea,
labels under Y/gt/label, views stored either (n, d) or (d, n)). If a file is
laid out differently, adapt `load_multiview_mat` in hyperreason/data.py.

No preprocessing beyond per-feature standardisation is applied, so the features
match those used by the quoted baselines.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    print(NOTE)
    print(f"{'file':<20} {'status':<10} description")
    print("-" * 78)
    for f, desc in SOURCES.items():
        print(f"{f:<20} {'present' if (root/f).exists() else 'MISSING':<10} {desc}")


if __name__ == "__main__":
    main()
