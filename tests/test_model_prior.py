import numpy as np
import torch

from tabulamind.model import ModelConfig, TabularICL, count_params
from tabulamind.prior import sample_batch, sample_task, standardize
from tabulamind.train import DEFAULT_WEIGHTS, load, pretrain, save


def test_prior_tasks_are_valid(rng):
    for _ in range(40):
        t = sample_task(rng, 80)
        assert t.x.shape[0] == 80 and 2 <= t.x.shape[1] <= 16
        assert t.y.min() == 0 and t.y.max() == t.n_classes - 1 and t.n_classes >= 1
        for j in t.cat_cols:
            assert t.x[:, j].min() >= 1 and t.x[:, j].max() <= 16


def test_standardize_uses_support_statistics_only():
    xs = np.array([[1.0, 5], [3.0, 5]], dtype=np.float32)
    xq = np.array([[100.0, 5]], dtype=np.float32)
    s, q = standardize(xs, xq)
    assert np.allclose(s[:, 0], [-1, 1], atol=1e-3) and q[0, 0] == 5.0  # clipped at +5


def test_forward_shapes_and_class_masking(rng):
    cfg = ModelConfig()
    model = TabularICL(cfg).eval()
    inp, yq = sample_batch(rng, 3, 20, 7, cfg)
    logits = model(**inp)
    assert logits.shape == (3, 7, cfg.max_classes)
    for i, k in enumerate(inp["n_classes"].tolist()):
        assert (logits[i, :, k:] < -1e8).all()


def test_queries_do_not_see_each_other_or_leak(rng):
    """A query's output must not depend on the other queries in the batch (they are masked out as keys)."""
    cfg = ModelConfig()
    model = TabularICL(cfg).eval()
    inp, _ = sample_batch(rng, 1, 24, 6, cfg)
    base = model(**inp)
    inp2 = dict(inp)
    inp2["x_q"] = inp["x_q"].clone()
    inp2["x_q"][:, 1:] = torch.randn_like(inp2["x_q"][:, 1:])  # change every query except #0
    assert torch.allclose(base[:, 0], model(**inp2)[:, 0], atol=1e-5)


def test_support_row_order_is_irrelevant(rng):
    cfg = ModelConfig()
    model = TabularICL(cfg).eval()
    inp, _ = sample_batch(rng, 1, 24, 6, cfg)
    perm = torch.randperm(24)
    inp2 = dict(inp)
    for k in ("x_s", "y_s", "xc_s"):
        inp2[k] = inp[k][:, perm]
    assert torch.allclose(model(**inp), model(**inp2), atol=1e-4)


def test_pretraining_reduces_loss_and_checkpoint_roundtrip(tmp_path):
    model, hist = pretrain(ModelConfig(d_model=16, n_heads=2, n_row_layers=1), steps=200, batch=16, log=None, support_range=(8, 24), n_query=8, lr=3e-3)
    assert np.mean(hist[-30:]) < np.mean(hist[:30]) - 0.05
    save(model, tmp_path / "m.pt")
    m2 = load(tmp_path / "m.pt")
    assert count_params(m2) == count_params(model)


def test_shipped_weights_load():
    assert DEFAULT_WEIGHTS.exists()
    assert count_params(load(DEFAULT_WEIGHTS)) > 10_000
