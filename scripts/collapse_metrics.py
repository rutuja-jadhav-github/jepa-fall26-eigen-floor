"""Collapse metrics for exported JEPA embeddings (score.py .npz format).

For each file and each split (train, val, test) this prints, computed on the
256-number window summaries X_<split>:

  RankMe       effective number of directions used: exp(entropy) of the
               normalised singular values of the centred embeddings
               (Garrido et al., 2022). 1 = one line, d = all directions equal.
  top_share    share of total variance in the largest principal direction
               (largest covariance eigenvalue / sum of eigenvalues).
  vary         number of dimensions whose std across windows is >= 1e-4.
  tiny         number of dimensions whose std is < 1e-4 (barely vary).
  median_std   median over dimensions of each dimension's std (absolute size).

RankMe ignores absolute size, so a collapsed model can still score high;
read it together with `vary` and `median_std`.

Usage (from the repo root):
  python scripts/collapse_metrics.py results/vicreg_e10.npz results/sigreg_e10.npz \
      results/none_e10.npz results/len_JEPA.npz > results/collapse_metrics.txt
"""
import sys
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
TINY = 1e-4


def metrics(X):
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(axis=0)
    n = Xc.shape[0]

    # Covariance eigenvalues = variance along each principal direction.
    cov = Xc.T @ Xc / max(1, n - 1)
    evals = np.clip(np.linalg.eigvalsh(cov), 0.0, None)

    # RankMe uses singular values (square roots of the eigenvalues; the
    # constant factor sqrt(n - 1) cancels after normalising).
    s = np.sqrt(evals)
    p = s / (s.sum() + 1e-12)
    rankme = float(np.exp(-(p * np.log(p + 1e-12)).sum()))

    top_share = float(evals.max() / (evals.sum() + 1e-12))

    std = X.std(axis=0)
    tiny = int((std < TINY).sum())

    return {
        "rankme": rankme,
        "top_share": top_share,
        "vary": X.shape[1] - tiny,
        "tiny": tiny,
        "median_std": float(np.median(std)),
        "d": X.shape[1],
        "n": n,
    }


def main(paths):
    if not paths:
        print(__doc__)
        sys.exit(1)

    for split in SPLITS:
        print(f"\n== {split} ==")
        print(f"{'file':<24} {'n':>6} {'d':>4} {'RankMe':>8} {'top_share':>10} "
              f"{'vary':>5} {'tiny':>5} {'median_std':>11}")
        for path in paths:
            data = np.load(path)
            key = f"X_{split}"
            if key not in data:
                print(f"{Path(path).name:<24} (no {key})")
                continue
            m = metrics(data[key])
            print(f"{Path(path).name:<24} {m['n']:>6} {m['d']:>4} {m['rankme']:>8.1f} "
                  f"{m['top_share']:>9.1%} {m['vary']:>5} {m['tiny']:>5} {m['median_std']:>11.2e}")


if __name__ == "__main__":
    main(sys.argv[1:])
