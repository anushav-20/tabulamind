"""Synthetic task generator ("prior") used to pretrain the foundation model.

Each call yields one *classification dataset* drawn from a random mixture of generating processes, with random
numbers of features / classes / irrelevant features / label noise / categorical columns. A model that is good at
learning from a handful of rows across *this* distribution of tasks is meta-trained (episodic meta-learning).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Task:
    x: np.ndarray  # (n, f) float
    y: np.ndarray  # (n,) int
    n_classes: int
    cat_cols: list[int]


def _quantile_labels(score: np.ndarray, n_classes: int, rng) -> np.ndarray:
    cuts = np.sort(rng.random(n_classes - 1)) if n_classes > 2 else np.array([rng.uniform(0.3, 0.7)])
    qs = np.quantile(score, np.r_[0, cuts, 1][1:-1]) if n_classes > 2 else np.quantile(score, cuts)
    return np.searchsorted(np.atleast_1d(qs), score).astype(int)


def _mlp_teacher(n, f, k, rng):
    x = rng.standard_normal((n, f))
    h = x
    for _ in range(int(rng.integers(1, 4))):
        w = rng.standard_normal((h.shape[1], int(rng.integers(4, 16)))) / np.sqrt(h.shape[1])
        h = np.tanh(h @ w) if rng.random() < 0.5 else np.maximum(h @ w, 0)
    w = rng.standard_normal((h.shape[1], k))
    return x, (h @ w).argmax(1)


def _tree_teacher(n, f, k, rng):
    x = rng.standard_normal((n, f))
    y = np.zeros(n, dtype=int)

    def grow(idx, depth):
        if depth == 0 or len(idx) < 8:
            y[idx] = rng.integers(0, k)
            return
        j, t = int(rng.integers(0, f)), rng.standard_normal() * 0.5
        grow(idx[x[idx, j] <= t], depth - 1)
        grow(idx[x[idx, j] > t], depth - 1)

    grow(np.arange(n), int(rng.integers(2, 5)))
    return x, y


def _cluster_teacher(n, f, k, rng):
    centers = rng.standard_normal((k, f)) * rng.uniform(0.8, 2.5)
    y = rng.integers(0, k, n)
    return centers[y] + rng.standard_normal((n, f)) * rng.uniform(0.5, 1.2), y


def _linear_teacher(n, f, k, rng):
    x = rng.standard_normal((n, f))
    x = x @ (rng.standard_normal((f, f)) * 0.3 + np.eye(f))  # correlated features
    return x, (x @ rng.standard_normal((f, k))).argmax(1)


TEACHERS = [_mlp_teacher, _tree_teacher, _cluster_teacher, _linear_teacher]


def sample_task(rng: np.random.Generator, n: int, max_features: int = 16, max_classes: int = 10, max_card: int = 16) -> Task:
    f_true = int(rng.integers(2, max_features + 1))
    k = int(rng.choice([2, 2, 2, 3, 3, 4, 5, 6, 8, 10])) if max_classes >= 10 else int(rng.integers(2, max_classes + 1))
    k = min(k, max_classes)
    f_informative = max(2, int(f_true * rng.uniform(0.4, 1.0)))
    x, y = TEACHERS[int(rng.integers(0, len(TEACHERS)))](n, f_informative, k, rng)
    if f_true > f_informative:  # irrelevant features
        x = np.concatenate([x, rng.standard_normal((n, f_true - f_informative))], 1)
    x = x[:, rng.permutation(x.shape[1])]
    # random monotone / scale distortions: models must be robust to feature scales and skew
    x = x * np.exp(rng.normal(0, 1, x.shape[1])) + rng.normal(0, 3, x.shape[1])
    skew = rng.random(x.shape[1]) < 0.2
    x[:, skew] = np.exp(np.clip(x[:, skew] / (np.abs(x[:, skew]).max(0) + 1e-9) * 2, -5, 5))
    flip = rng.random(n) < rng.uniform(0, 0.1)
    y = np.where(flip, rng.integers(0, k, n), y)
    present = np.unique(y)
    y = np.searchsorted(present, y)
    cat_cols: list[int] = []
    for j in range(x.shape[1]):  # turn some columns categorical by quantile-binning
        if rng.random() < 0.15:
            card = int(rng.integers(2, max_card + 1))
            edges = np.quantile(x[:, j], np.linspace(0, 1, card + 1)[1:-1])
            x[:, j] = np.searchsorted(edges, x[:, j]) + 1  # 1-based; 0 = missing
            cat_cols.append(j)
    return Task(x.astype(np.float32), y.astype(np.int64), len(present), cat_cols)


def standardize(xs: np.ndarray, xq: np.ndarray, cat_cols: list[int] | None = None):
    """z-score using *support* statistics only, clip outliers. Categorical columns are left as integer codes."""
    cat_cols = cat_cols or []
    num = np.array([j for j in range(xs.shape[1]) if j not in cat_cols], dtype=int)
    xs, xq = xs.copy(), xq.copy()
    if len(num):
        mu, sd = xs[:, num].mean(0), xs[:, num].std(0) + 1e-6
        xs[:, num] = np.clip((xs[:, num] - mu) / sd, -5, 5)
        xq[:, num] = np.clip((xq[:, num] - mu) / sd, -5, 5)
    return xs, xq


def sample_batch(rng: np.random.Generator, batch: int, n_support: int, n_query: int, cfg, device="cpu"):
    """Returns tensors ready for ``TabularICL.forward`` plus the query labels."""
    F, B = cfg.max_features, batch
    xs_b = np.zeros((B, n_support, F), np.float32); xq_b = np.zeros((B, n_query, F), np.float32)
    xcs = np.zeros((B, n_support, F), np.int64); xcq = np.zeros((B, n_query, F), np.int64)
    ys = np.zeros((B, n_support), np.int64); yq = np.zeros((B, n_query), np.int64)
    fm = np.zeros((B, F), bool); cm = np.zeros((B, F), bool); nc = np.zeros(B, np.int64)
    for i in range(B):
        for _ in range(20):  # resample until the support set contains >= 2 classes
            t = sample_task(rng, n_support + n_query, F, cfg.max_classes, cfg.max_cardinality)
            if len(np.unique(t.y[:n_support])) >= 2:
                break
        xs, xq = standardize(t.x[:n_support], t.x[n_support:], t.cat_cols)
        f = xs.shape[1]
        xs_b[i, :, :f], xq_b[i, :, :f] = xs, xq
        for j in t.cat_cols:
            xcs[i, :, j], xcq[i, :, j] = t.x[:n_support, j].astype(int), t.x[n_support:, j].astype(int)
            cm[i, j] = True
        ys[i], yq[i], fm[i, :f], nc[i] = t.y[:n_support], t.y[n_support:], True, t.n_classes
    T = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
    return dict(x_s=T(xs_b), y_s=T(ys), x_q=T(xq_b), feat_mask=T(fm), n_classes=T(nc), xc_s=T(xcs), xc_q=T(xcq), cat_mask=T(cm)), T(yq)
