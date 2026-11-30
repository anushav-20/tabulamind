"""scikit-learn compatible classifier built on the pretrained TabularICL model."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin

from tabulamind.model import TabularICL
from tabulamind.preprocess import Preprocessor
from tabulamind.prior import standardize
from tabulamind.train import DEFAULT_WEIGHTS, load


class TabulaMindClassifier(BaseEstimator, ClassifierMixin):
    """Few-shot / in-context tabular classifier.

    ``fit`` does **not** train: it stores (a subsample of) the labelled rows as the model's context. Prediction is
    one forward pass, averaged over ``n_ensemble`` randomised views of the context (feature order, class order,
    bootstrap resample) - this averaging is also what powers the uncertainty estimates.
    """

    def __init__(self, weights=None, n_ensemble: int = 4, max_support: int = 512, bootstrap: bool = False, temperature: float = 1.0,
                 categorical: list | None = None, random_state: int = 0, chunk: int = 256):
        self.weights, self.n_ensemble, self.max_support, self.bootstrap = weights, n_ensemble, max_support, bootstrap
        self.temperature, self.categorical, self.random_state, self.chunk = temperature, categorical, random_state, chunk

    # -------------------------------------------------------------- fit
    def _model(self) -> TabularICL:
        if isinstance(self.weights, TabularICL):
            return self.weights
        if not hasattr(self, "_loaded"):
            self._loaded = load(self.weights or DEFAULT_WEIGHTS)
        return self._loaded

    def fit(self, X, y):
        model = self._model()
        y = np.asarray(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        if len(self.classes_) > model.cfg.max_classes:
            raise ValueError(f"model supports at most {model.cfg.max_classes} classes, got {len(self.classes_)}")
        self.prep_ = Preprocessor(model.cfg.max_features, model.cfg.max_cardinality, self.categorical).fit(X, y_enc)
        self.x_, self.cat_cols_ = self.prep_.transform(X)
        self.y_ = y_enc.astype(np.int64)
        self.n_features_in_ = len(self.prep_.columns_)
        return self

    # ---------------------------------------------------------- predict
    def _support(self, rng) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.x_)
        if self.bootstrap:
            idx = rng.integers(0, n, min(n, self.max_support))
        elif n > self.max_support:
            idx = rng.choice(n, self.max_support, replace=False)
        else:
            idx = np.arange(n)
        return self.x_[idx], self.y_[idx]

    @torch.no_grad()
    def predict_proba_samples(self, X) -> np.ndarray:
        """(n_ensemble, n_queries, n_classes): one probability matrix per randomised view of the context."""
        model = self._model().eval()
        cfg = model.cfg
        xq_raw, _ = self.prep_.transform(X)
        rng = np.random.default_rng(self.random_state)
        k = len(self.classes_)
        out = []
        for e in range(max(1, self.n_ensemble)):
            xs, ys = self._support(rng)
            fperm = rng.permutation(xs.shape[1]) if e else np.arange(xs.shape[1])
            cperm = rng.permutation(k) if e else np.arange(k)  # label e -> cperm[e]
            cat = [int(np.where(fperm == c)[0][0]) for c in self.cat_cols_]
            xs_p, xq_p = standardize(xs[:, fperm], xq_raw[:, fperm], cat)
            f = xs_p.shape[1]
            xs_t = torch.zeros(1, len(xs), cfg.max_features); xs_t[0, :, :f] = torch.as_tensor(xs_p)
            xcs = torch.zeros(1, len(xs), cfg.max_features, dtype=torch.long)
            cm = torch.zeros(1, cfg.max_features, dtype=torch.bool)
            fm = torch.zeros(1, cfg.max_features, dtype=torch.bool); fm[0, :f] = True
            for c in cat:
                xcs[0, :, c] = torch.as_tensor(xs_p[:, c]).long(); cm[0, c] = True
            ys_t = torch.as_tensor(cperm[ys]).view(1, -1)
            probs = []
            for i in range(0, len(xq_p), self.chunk):
                q = torch.as_tensor(xq_p[i : i + self.chunk])
                xq_t = torch.zeros(1, len(q), cfg.max_features); xq_t[0, :, :f] = q
                xcq = torch.zeros(1, len(q), cfg.max_features, dtype=torch.long)
                for c in cat:
                    xcq[0, :, c] = q[:, c].long()
                logits = model(xs_t, ys_t, xq_t, fm, torch.tensor([k]), xcs, xcq, cm)[0, :, :k]
                probs.append((logits / self.temperature).softmax(-1))
            out.append(torch.cat(probs).numpy()[:, cperm])  # model class cperm[e] is original class e
        return np.stack(out)

    def predict_proba(self, X) -> np.ndarray:
        return self.predict_proba_samples(X).mean(0)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]
