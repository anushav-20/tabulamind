"""Explanations for in-context predictions: SHAP, permutation importance, pairwise interactions, attention maps."""

from __future__ import annotations

import copy

import numpy as np
import torch


def _fast(clf):
    c = copy.copy(clf)
    c.n_ensemble = 1
    return c


def shap_values(clf, X_background, X, nsamples: int = 200, seed: int = 0) -> np.ndarray:
    """KernelSHAP w.r.t. the predicted-class probability. Returns (n, n_features_in). The *context* is held fixed."""
    import shap

    c = _fast(clf)
    X_bg, X = np.asarray(X_background, dtype=float), np.asarray(X, dtype=float)
    bg = shap.kmeans(X_bg, min(10, len(X_bg))) if len(X_bg) > 10 else X_bg
    pred = c.predict_proba(X).argmax(1)
    exp = shap.KernelExplainer(lambda a: c.predict_proba(a), bg, seed=seed)
    sv = np.asarray(exp.shap_values(X, nsamples=nsamples, silent=True))
    if sv.ndim == 3 and sv.shape[0] == len(X):  # (n, d, C)
        return np.stack([sv[i, :, pred[i]] for i in range(len(X))])
    return np.stack([sv[pred[i]][i] for i in range(len(X))])


def permutation_importance(clf, X, y, n_repeats: int = 5, seed: int = 0) -> np.ndarray:
    """Drop in accuracy when a column is shuffled; (n_features,)."""
    c = _fast(clf)
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    base = (c.predict(X) == y).mean()
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - (c.predict(Xp) == y).mean())
        out[j] = np.mean(drops)
    return out


def interaction_matrix(clf, X, features: list[int] | None = None, seed: int = 0) -> np.ndarray:
    """Pairwise interaction strength: (joint effect of shuffling i and j) - (effect of i) - (effect of j),
    measured as the mean absolute change in predicted-class log-probability. Positive = the model uses i and j *together*."""
    c = _fast(clf)
    X = np.asarray(X, dtype=float)
    feats = features if features is not None else list(range(X.shape[1]))
    rng = np.random.default_rng(seed)
    p0 = c.predict_proba(X)
    cls = p0.argmax(1)
    lp = lambda P: np.log(P[np.arange(len(P)), cls] + 1e-9)  # noqa: E731
    base = lp(p0)
    perm = rng.permutation(len(X))

    def effect(cols):
        Xp = X.copy()
        Xp[:, cols] = X[perm][:, cols]
        return np.abs(lp(c.predict_proba(Xp)) - base).mean()

    single = {j: effect([j]) for j in feats}
    out = np.zeros((len(feats), len(feats)))
    for a, i in enumerate(feats):
        for b, j in enumerate(feats):
            if a < b:
                out[a, b] = out[b, a] = effect([i, j]) - single[i] - single[j]
    return out


def feature_attention(clf, X) -> np.ndarray:
    """Mean feature-to-feature attention (heads and rows averaged) from the first feature layer. (f, f), f = selected features."""
    model = clf._model()
    attn = model.feature_layers[0].attn
    attn.store_attn = True
    grabbed = []
    h = attn.register_forward_hook(lambda m, i, o: grabbed.append(m.last_attn.mean((0, 1)).cpu()))
    try:
        _fast(clf).predict_proba(X)
    finally:
        h.remove()
        attn.store_attn = False
    f = len(clf.prep_.keep_)
    return torch.stack(grabbed).mean(0)[:f, :f].numpy()
