"""Shared metrics: calibration, log loss, OOD detection, selective prediction."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-12


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(total)


def log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(probs[np.arange(len(y)), y] + EPS).mean())


def decompose(samples: np.ndarray) -> dict[str, np.ndarray]:
    """samples: (S, N, C). Total entropy = aleatoric + epistemic (mutual information)."""
    mean = samples.mean(0)
    total = -(mean * np.log(mean + EPS)).sum(1)
    alea = -(samples * np.log(samples + EPS)).sum(2).mean(0)
    return {"mean": mean, "entropy": total, "aleatoric": alea, "mutual_info": np.clip(total - alea, 0, None), "confidence": mean.max(1)}


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def risk_coverage(uncertainty: np.ndarray, correct: np.ndarray) -> dict:
    order = np.argsort(uncertainty, kind="stable")
    risk = np.cumsum(1 - correct[order].astype(float)) / np.arange(1, len(order) + 1)
    return {"coverage": np.arange(1, len(order) + 1) / len(order), "risk": risk, "aurc": float(risk.mean())}


def triage(uncertainty: np.ndarray, correct: np.ndarray, budget: float) -> dict:
    """Send the most uncertain ``budget`` fraction to a human; report what that buys."""
    k = int(np.ceil(budget * len(uncertainty)))
    flagged = np.zeros(len(uncertainty), bool)
    flagged[np.argsort(-uncertainty, kind="stable")[:k]] = True
    errors = ~correct.astype(bool)
    rest = correct[~flagged]
    return {"budget": budget, "errors_caught": float((errors & flagged).sum() / max(errors.sum(), 1)),
            "accuracy_unflagged": float(rest.mean()) if len(rest) else float("nan"), "accuracy_all": float(correct.mean())}
