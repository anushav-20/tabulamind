"""Stress tests: missing data, noisy features, covariate shift, label noise and adversarial perturbations."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tabulamind.prior import standardize  # noqa: F401  (re-exported for convenience)


def missing_values(X, rate: float, seed: int = 0) -> np.ndarray:
    """Set a random ``rate`` fraction of cells to NaN."""
    X = np.asarray(X, dtype=float).copy()
    X[np.random.default_rng(seed).random(X.shape) < rate] = np.nan
    return X


def add_noise_features(X, k: int, seed: int = 0) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return np.concatenate([X, np.random.default_rng(seed).standard_normal((len(X), k)) * (X.std(0).mean() + 1e-9)], 1)


def covariate_shift(X, severity: float, seed: int = 0) -> np.ndarray:
    """Shift every column by ``severity`` standard deviations in a random direction and inflate its spread."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    sd = X.std(0) + 1e-9
    return X + rng.choice([-1, 1], X.shape[1]) * severity * sd + rng.standard_normal(X.shape) * 0.2 * severity * sd


def label_noise(y, rate: float, seed: int = 0) -> np.ndarray:
    y = np.asarray(y).copy()
    rng = np.random.default_rng(seed)
    flip = rng.random(len(y)) < rate
    y[flip] = rng.choice(np.unique(y), flip.sum())
    return y


def fgsm(clf, X, y, eps: float = 0.3) -> np.ndarray:
    """Fast Gradient Sign Method against TabulaMind (single context view). ``eps`` is in units of each column's support std.

    Only numeric, non-selected-away columns are perturbed; the result lives in the original column space and can be fed to any model.
    """
    model = clf._model().eval()
    cfg = model.cfg
    X = np.asarray(X, dtype=float)
    xq_raw, cat = clf.prep_.transform(X)
    xs = clf.x_
    num = np.array([j for j in range(xs.shape[1]) if j not in cat], dtype=int)
    sd = xs[:, num].std(0) + 1e-6
    xs_p, xq_p = standardize(xs, xq_raw, cat)
    f, k = xs.shape[1], len(clf.classes_)
    xq = torch.zeros(1, len(X), cfg.max_features); xq[0, :, :f] = torch.as_tensor(xq_p); xq.requires_grad_(True)
    xs_t = torch.zeros(1, len(xs), cfg.max_features); xs_t[0, :, :f] = torch.as_tensor(xs_p)
    fm = torch.zeros(1, cfg.max_features, dtype=torch.bool); fm[0, :f] = True
    xcs = torch.zeros(1, len(xs), cfg.max_features, dtype=torch.long); xcq = torch.zeros(1, len(X), cfg.max_features, dtype=torch.long)
    cm = torch.zeros(1, cfg.max_features, dtype=torch.bool)
    for c in cat:
        xcs[0, :, c] = torch.as_tensor(xs_p[:, c]).long(); xcq[0, :, c] = torch.as_tensor(xq_p[:, c]).long(); cm[0, c] = True
    logits = model(xs_t, torch.as_tensor(clf.y_).view(1, -1), xq, fm, torch.tensor([k]), xcs, xcq, cm)[0, :, :k]
    F.cross_entropy(logits, torch.as_tensor(clf.classes_.searchsorted(y))).backward()
    step = eps * torch.sign(xq.grad[0, :, :f]).numpy()
    step[:, cat] = 0
    out = X.copy()
    keep = clf.prep_.keep_
    for col_idx, orig in enumerate(keep):
        if col_idx not in cat:
            j = list(num).index(col_idx)
            out[:, orig] = X[:, orig] + step[:, col_idx] * sd[j]
    return out
