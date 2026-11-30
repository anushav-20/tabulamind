"""FastAPI service: POST labelled rows + query rows, get probabilities, uncertainty and review flags."""

from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from tabulamind import __version__, metrics
from tabulamind.sklearn_api import TabulaMindClassifier

app = FastAPI(title="TabulaMind API", version=__version__)
MAX_ROWS = 2000


class PredictRequest(BaseModel):
    train_x: list[list[float | None]] = Field(..., min_length=2, max_length=MAX_ROWS)
    train_y: list[int | str]
    query_x: list[list[float | None]] = Field(..., min_length=1, max_length=MAX_ROWS)
    n_ensemble: int = Field(4, ge=1, le=16)
    review_threshold: float = Field(0.5, ge=0, le=1, description="Flag rows whose confidence is below this value")


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.post("/predict")
def predict(req: PredictRequest):
    if len(req.train_x) != len(req.train_y):
        raise HTTPException(422, "train_x and train_y must have the same length")
    widths = {len(r) for r in req.train_x} | {len(r) for r in req.query_x}
    if len(widths) != 1:
        raise HTTPException(422, "all rows must have the same number of columns")
    X = np.array(req.train_x, dtype=float)
    y = np.array(req.train_y)
    if len(np.unique(y)) < 2:
        raise HTTPException(422, "need at least two classes in train_y")
    try:
        clf = TabulaMindClassifier(n_ensemble=req.n_ensemble).fit(X, y)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    d = metrics.decompose(clf.predict_proba_samples(np.array(req.query_x, dtype=float)))
    return {"classes": clf.classes_.tolist(), "predictions": clf.classes_[d["mean"].argmax(1)].tolist(), "probabilities": d["mean"].tolist(),
            "confidence": d["confidence"].tolist(), "epistemic_uncertainty": d["mutual_info"].tolist(),
            "flag_for_review": (d["confidence"] < req.review_threshold).tolist()}
