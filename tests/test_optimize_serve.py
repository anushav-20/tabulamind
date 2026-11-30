import copy

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from tabulamind import TabulaMindClassifier, optimize
from tabulamind.model import ModelConfig, count_params
from tabulamind.serve import app
from tabulamind.train import DEFAULT_WEIGHTS, load


@pytest.fixture(scope="module")
def base():
    return load(DEFAULT_WEIGHTS)


def test_lora_starts_identical_and_freezes_base(base, wine):
    Xtr, Xte, ytr, _ = wine
    m = optimize.apply_lora(copy.deepcopy(base), r=4)
    a = TabulaMindClassifier(weights=base, n_ensemble=1).fit(Xtr, ytr).predict_proba(Xte)
    b = TabulaMindClassifier(weights=m, n_ensemble=1).fit(Xtr, ytr).predict_proba(Xte)
    assert np.allclose(a, b, atol=1e-5)
    trainable = count_params(m, trainable_only=True)
    assert 0 < trainable < 0.2 * count_params(m)
    assert all(not p.requires_grad for n, p in m.named_parameters() if "A" not in n.split(".")[-1] and "B" not in n.split(".")[-1])


def test_lora_finetune_changes_only_adapters_and_merge_preserves_function(base, wine):
    Xtr, Xte, ytr, _ = wine
    ctx = TabulaMindClassifier(weights=base, n_ensemble=1).fit(Xtr, ytr)
    m = optimize.apply_lora(copy.deepcopy(base), r=4)
    before = {n: p.clone() for n, p in m.named_parameters() if not p.requires_grad}
    optimize.finetune(m, ctx.x_, ctx.y_, ctx.cat_cols_, steps=5, lr=1e-2, n_support=24, n_query=16, batch=2)
    assert all(torch.equal(before[n], p) for n, p in m.named_parameters() if n in before)
    pre = TabulaMindClassifier(weights=m, n_ensemble=1).fit(Xtr, ytr).predict_proba(Xte)
    optimize.merge_lora(m)
    post = TabulaMindClassifier(weights=m, n_ensemble=1).fit(Xtr, ytr).predict_proba(Xte)
    assert np.allclose(pre, post, atol=1e-4)


def test_quantization_shrinks_model_and_keeps_predictions(base, wine):
    Xtr, Xte, ytr, yte = wine
    q = optimize.quantize_int8(base)
    assert optimize.model_size_mb(q) < 0.6 * optimize.model_size_mb(base)
    fp = TabulaMindClassifier(weights=base, n_ensemble=1).fit(Xtr, ytr).predict(Xte)
    i8 = TabulaMindClassifier(weights=q, n_ensemble=1).fit(Xtr, ytr).predict(Xte)
    assert (fp == i8).mean() > 0.8


def test_pruning_reaches_requested_sparsity(base):
    m, sp = optimize.prune_global(base, 0.5)
    assert sp == pytest.approx(0.5, abs=0.01)
    assert sum(int((p == 0).sum()) for n, p in m.named_parameters() if n.endswith("weight") and p.dim() == 2) > 0


def test_distillation_runs_and_student_is_smaller(base):
    cfg = ModelConfig(d_model=16, n_heads=2, n_row_layers=1)
    s = optimize.distill(base, cfg, steps=5, batch=4, support_range=(8, 16), n_query=8)
    assert count_params(s) < 0.3 * count_params(base)


def test_benchmark_forward_reports_fields(base):
    b = optimize.benchmark_forward(base, 32, 32, repeats=3)
    assert b["latency_ms_p50"] > 0 and b["params"] == count_params(base) and b["size_mb"] > 0


def test_api_predict_and_validation(wine):
    c = TestClient(app)
    Xtr, Xte, ytr, _ = wine
    r = c.post("/predict", json={"train_x": Xtr.tolist(), "train_y": ytr.tolist(), "query_x": Xte[:4].tolist(), "n_ensemble": 2}).json()
    assert len(r["predictions"]) == 4 and all(0 <= x <= 1 for x in r["confidence"]) and len(r["flag_for_review"]) == 4
    assert c.get("/health").json()["status"] == "ok"
    bad = c.post("/predict", json={"train_x": [[1, 2], [3, 4]], "train_y": [0], "query_x": [[1, 2]]})
    assert bad.status_code == 422
    assert c.post("/predict", json={"train_x": [[1, 2], [3, 4]], "train_y": [0, 0], "query_x": [[1, 2]]}).status_code == 422
    assert c.post("/predict", json={"train_x": [[1, 2], [3, 4]], "train_y": [0, 1], "query_x": [[1, 2, 3]]}).status_code == 422


def test_benchmark_harness_and_optional_baselines():
    from tabulamind import benchmark as B

    rows = B.run(["iris"], [15], [0], {"TabulaMind": B.MODELS["TabulaMind"], "LogReg": B.MODELS["LogReg"]})
    assert {r["model"] for r in rows} == {"TabulaMind", "LogReg"} and all("error" not in r for r in rows)
    assert B.average_rank(rows)
    avail = B.available_optional()
    assert set(avail) >= {"TabPFN", "TabICL", "Orion", "TabTune"}
