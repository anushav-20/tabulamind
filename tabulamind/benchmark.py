"""Benchmark TabulaMind against gradient-boosted trees and (when installed) TabPFN / TabICL."""

from __future__ import annotations

import time
import tracemalloc
import warnings

import numpy as np
from sklearn import datasets as skd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tabulamind import metrics
from tabulamind.sklearn_api import TabulaMindClassifier

warnings.filterwarnings("ignore")


# ------------------------------------------------------------ datasets
def _syn(name, **kw):
    def f(seed=0):
        return skd.make_classification(random_state=seed, **kw)

    f.__name__ = name
    return f


def _moons(seed=0):
    return skd.make_moons(600, noise=0.25, random_state=seed)


def _circles(seed=0):
    return skd.make_circles(600, noise=0.15, factor=0.5, random_state=seed)


def _load(fn):
    def f(seed=0):
        d = fn()
        return d.data, d.target

    return f


DATASETS = {
    "iris": _load(skd.load_iris), "wine": _load(skd.load_wine), "breast_cancer": _load(skd.load_breast_cancer), "digits": _load(skd.load_digits),
    "moons": _moons, "circles": _circles,
    "synthetic_easy": _syn("e", n_samples=800, n_features=10, n_informative=6, n_classes=2, class_sep=1.5),
    "synthetic_hard": _syn("h", n_samples=800, n_features=14, n_informative=5, n_redundant=3, n_classes=3, class_sep=0.8, flip_y=0.05),
    "synthetic_multiclass": _syn("m", n_samples=1000, n_features=12, n_informative=8, n_classes=6, n_clusters_per_class=1, class_sep=1.2),
}


# ------------------------------------------------------------- models
def _xgb():
    from xgboost import XGBClassifier

    return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, verbosity=0, n_jobs=2)


def _lgbm():
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=15, min_child_samples=2, verbose=-1, n_jobs=2)


def _cat():
    from catboost import CatBoostClassifier

    return CatBoostClassifier(iterations=150, depth=4, verbose=0, thread_count=2, allow_writing_files=False)


def _tabpfn():
    from tabpfn import TabPFNClassifier

    return TabPFNClassifier(device="cpu")


def _tabicl():
    from tabicl import TabICLClassifier

    return TabICLClassifier()


MODELS = {
    "TabulaMind": lambda: TabulaMindClassifier(n_ensemble=4),
    "XGBoost": _xgb, "LightGBM": _lgbm, "CatBoost": _cat,
    "RandomForest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(200, n_jobs=2, random_state=0)),
    "LogReg": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)),
    "kNN": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(5)),
}
OPTIONAL = {"TabPFN": _tabpfn, "TabICL": _tabicl}  # need `pip install tabulamind[foundation]` + downloadable weights


def available_optional() -> dict[str, str]:
    """name -> 'ok' or the reason it cannot run here (no silent skipping)."""
    out = {}
    for name, fn in OPTIONAL.items():
        try:
            fn()
            out[name] = "ok"
        except Exception as e:  # missing package or weights not downloadable
            out[name] = f"unavailable: {type(e).__name__}: {str(e)[:80]}"
    out["Orion"] = "not implemented: no public reference implementation available to this project"
    out["TabTune"] = "not implemented: no public reference implementation available to this project"
    return out


def make_split(X, y, n_train: int | None, seed: int, test_size: float = 0.3):
    X = np.asarray(X, dtype=float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    if n_train is not None and n_train < len(X_tr):
        k = len(np.unique(y_tr))
        X_tr, _, y_tr, _ = train_test_split(X_tr, y_tr, train_size=max(n_train, k * 2), random_state=seed, stratify=y_tr)
    return X_tr, X_te, y_tr, y_te


def evaluate(model_factory, X_tr, y_tr, X_te, y_te) -> dict:
    m = model_factory()
    t0 = time.perf_counter()
    m.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    tracemalloc.start()
    t0 = time.perf_counter()
    p = m.predict_proba(X_te)
    pred_s = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    classes = np.unique(y_tr)
    y_idx = np.searchsorted(classes, y_te)
    return {"accuracy": float((p.argmax(1) == y_idx).mean()), "log_loss": metrics.log_loss(p, y_idx), "ece": metrics.ece(p, y_idx),
            "fit_s": fit_s, "predict_ms_per_row": pred_s / len(X_te) * 1000, "peak_python_mb": peak}


def run(datasets: list[str], n_trains: list[int | None], seeds: list[int], models: dict | None = None) -> list[dict]:
    rows = []
    models = models or MODELS
    for ds in datasets:
        X, y = DATASETS[ds](0)
        for n_train in n_trains:
            for seed in seeds:
                X_tr, X_te, y_tr, y_te = make_split(X, y, n_train, seed)
                for name, fac in models.items():
                    try:
                        r = evaluate(fac, X_tr, y_tr, X_te, y_te)
                    except Exception as e:  # report failures instead of hiding them
                        r = {"error": f"{type(e).__name__}: {e}"[:120]}
                    rows.append({"dataset": ds, "n_train": n_train if n_train is not None else len(X_tr), "seed": seed, "model": name, **r})
    return rows


def summarize(rows: list[dict], by=("model",)) -> list[dict]:
    import pandas as pd

    df = pd.DataFrame([r for r in rows if "error" not in r])
    cols = ["accuracy", "log_loss", "ece", "fit_s", "predict_ms_per_row"]
    g = df.groupby(list(by))[cols].mean().reset_index()
    return g.to_dict("records")


def average_rank(rows: list[dict], metric: str = "accuracy") -> dict[str, float]:
    import pandas as pd

    df = pd.DataFrame([r for r in rows if "error" not in r])
    df["rank"] = df.groupby(["dataset", "n_train", "seed"])[metric].rank(ascending=False)
    return df.groupby("model")["rank"].mean().sort_values().to_dict()
