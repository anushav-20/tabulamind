import numpy as np
import pandas as pd
import pytest

from tabulamind import TabulaMindClassifier, metrics
from tabulamind.preprocess import Preprocessor


def test_fit_predict_beats_chance_few_shot(wine):
    Xtr, Xte, ytr, yte = wine
    clf = TabulaMindClassifier(n_ensemble=2).fit(Xtr, ytr)
    assert (clf.predict(Xte) == yte).mean() > 0.8
    p = clf.predict_proba(Xte)
    assert p.shape == (len(Xte), 3) and np.allclose(p.sum(1), 1, atol=1e-5)


def test_predictions_are_deterministic(fitted, wine):
    a, b = fitted.predict_proba(wine[1]), fitted.predict_proba(wine[1])
    assert np.allclose(a, b)


def test_string_labels_and_dataframe(cancer):
    Xtr, Xte, ytr, yte = cancer
    names = np.array(["benign", "malignant"])
    clf = TabulaMindClassifier(n_ensemble=2).fit(pd.DataFrame(Xtr), names[ytr])
    assert set(clf.predict(pd.DataFrame(Xte))) <= {"benign", "malignant"}


def test_wide_data_is_reduced_to_model_width(cancer):
    Xtr, Xte, ytr, _ = cancer  # 30 features > 16
    clf = TabulaMindClassifier(n_ensemble=1).fit(Xtr, ytr)
    assert len(clf.prep_.keep_) == 16 and clf.predict(Xte).shape == (len(Xte),)


def test_missing_values_and_categoricals():
    rng = np.random.default_rng(0)
    n = 80
    color = rng.choice(["red", "green", "blue"], n)
    x = rng.standard_normal(n)
    y = ((color == "red") ^ (x > 0.5)).astype(int)
    df = pd.DataFrame({"color": color, "x": x, "noise": rng.standard_normal(n)})
    df.loc[::9, "x"] = np.nan
    clf = TabulaMindClassifier(n_ensemble=2).fit(df.iloc[:60], y[:60])
    assert clf.prep_.is_cat_.tolist() == [True, False, False]
    assert (clf.predict(df.iloc[60:]) == y[60:]).mean() > 0.55
    unseen = df.iloc[60:].copy(); unseen["color"] = "purple"  # unseen category must not crash
    assert len(clf.predict(unseen)) == 20


def test_too_many_classes_rejected():
    X = np.random.randn(60, 3)
    with pytest.raises(ValueError, match="at most"):
        TabulaMindClassifier().fit(X, np.arange(60) % 12)


def test_class_label_permutation_invariance(wine):
    Xtr, Xte, ytr, yte = wine
    a = TabulaMindClassifier(n_ensemble=1).fit(Xtr, ytr).predict(Xte)
    b = TabulaMindClassifier(n_ensemble=1).fit(Xtr, (ytr + 1) % 3).predict(Xte)
    assert ((a + 1) % 3 == b).mean() > 0.85


def test_preprocessor_median_imputation():
    p = Preprocessor().fit(np.array([[1.0, 2], [3, np.nan], [5, 4]]), [0, 1, 0])
    out, cats = p.transform(np.array([[np.nan, np.nan]]))
    assert out.tolist() == [[3.0, 3.0]] and cats == []


def test_cli_roundtrip(tmp_path, wine):
    from tabulamind.cli import main

    Xtr, Xte, ytr, _ = wine
    tr = pd.DataFrame(Xtr, columns=[f"f{i}" for i in range(13)]); tr["y"] = ytr
    te = pd.DataFrame(Xte, columns=tr.columns[:-1])
    tr.to_csv(tmp_path / "tr.csv", index=False); te.to_csv(tmp_path / "te.csv", index=False)
    assert main(["predict", str(tmp_path / "tr.csv"), str(tmp_path / "te.csv"), "--target", "y", "--out", str(tmp_path / "o.csv"), "--ensemble", "2"]) == 0
    out = pd.read_csv(tmp_path / "o.csv")
    assert list(out.columns) == ["prediction", "confidence", "epistemic_uncertainty"] and len(out) == len(te)
    assert main(["info"]) == 0


def test_metrics_basics():
    p = np.array([[1.0, 0], [0.5, 0.5]])
    assert metrics.log_loss(p, np.array([0, 0])) == pytest.approx(-np.log(0.5) / 2, abs=1e-6)
    s = np.stack([np.eye(2)[[0, 1]]] * 3)
    assert metrics.decompose(s)["mutual_info"].max() == pytest.approx(0, abs=1e-9)
    assert metrics.auroc(np.zeros(5), np.ones(5)) == 1.0
    t = metrics.triage(np.array([.9, .1, .8]), np.array([0, 1, 1]), 0.34)
    assert t["errors_caught"] == 1.0


def test_every_randomised_view_is_individually_correct(wine):
    """Regression test: each class/feature-permuted view must map its outputs back to the original class order."""
    Xtr, Xte, ytr, yte = wine
    views = TabulaMindClassifier(n_ensemble=6).fit(Xtr, ytr).predict_proba_samples(Xte)
    accs = [(v.argmax(1) == yte).mean() for v in views]
    assert min(accs) > 0.6, accs
