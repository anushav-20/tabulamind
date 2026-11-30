"""Uncertainty for in-context tabular prediction.

Four sources, all returning (S, N, C) sample stacks that feed ``metrics.decompose``:

* ``context_ensemble``    - randomised views of the same context (feature order, class order, subsample)
* ``bayesian_bootstrap``  - resample the context with replacement (approximate posterior over *datasets*)
* ``mc_dropout``          - dropout applied at inference inside the transformer layers
* the model itself        - PFN-style training makes a single forward pass an amortised posterior predictive
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors

from tabulamind import metrics
from tabulamind.model import Layer


def context_ensemble(clf, X, n: int = 8) -> np.ndarray:
    c = copy.copy(clf)
    c.n_ensemble, c.bootstrap = n, False
    return c.predict_proba_samples(X)


def bayesian_bootstrap(clf, X, n: int = 8) -> np.ndarray:
    c = copy.copy(clf)
    c.n_ensemble, c.bootstrap = n, True
    return c.predict_proba_samples(X)


def mc_dropout(clf, X, n: int = 8, p: float = 0.1) -> np.ndarray:
    """Test-time dropout on every transformer layer's attention and feed-forward output."""
    model = clf._model()
    handles = []
    for m in model.modules():
        if isinstance(m, Layer):
            handles.append(m.ff.register_forward_hook(lambda mod, i, o: F.dropout(o, p, training=True)))
            handles.append(m.attn.register_forward_hook(lambda mod, i, o: F.dropout(o, p, training=True)))
    try:
        c = copy.copy(clf)
        c.n_ensemble = 1
        samples = [c.predict_proba_samples(X)[0] for _ in range(n)]
    finally:
        for h in handles:
            h.remove()
    return np.stack(samples)


def report(samples: np.ndarray) -> dict[str, np.ndarray]:
    return metrics.decompose(samples)


class DistanceOOD:
    """Distribution-shift detector in the model's own (standardised) feature space: mean distance to the k nearest context rows."""

    def __init__(self, clf, k: int = 5):
        self.clf, self.k = clf, k
        x = clf.x_.astype(np.float64)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        z = (x - self.mu) / self.sd
        self.nn = NearestNeighbors(n_neighbors=k + 1).fit(z)
        d, _ = self.nn.kneighbors(z)  # in-sample reference distribution (skip self)
        self.ref = d[:, 1:].mean(1)

    def score(self, X) -> np.ndarray:
        """Higher = further from the context than typical context rows are from each other (z-scored)."""
        xq, _ = self.clf.prep_.transform(X)
        d, _ = self.nn.kneighbors((xq - self.mu) / self.sd, n_neighbors=self.k)
        return (d.mean(1) - self.ref.mean()) / (self.ref.std() + 1e-9)


def fit_temperature(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    """Grid-search a temperature on log-probabilities (probabilities are what the ensemble hands us)."""
    logp = np.log(probs_val + metrics.EPS)
    best, best_t = np.inf, 1.0
    for t in np.linspace(0.5, 3.0, 26):
        z = logp / t
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        nll = metrics.log_loss(p, y_val)
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def apply_temperature(probs: np.ndarray, t: float) -> np.ndarray:
    z = np.log(probs + metrics.EPS) / t
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


@torch.no_grad()
def _noop():  # keeps torch imported for type-checkers when optional paths are stripped
    return None
