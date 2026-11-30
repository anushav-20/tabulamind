import numpy as np
import pytest

from tabulamind import explain, metrics, robustness, uncertainty


def test_uncertainty_sources_shapes(fitted, wine):
    X = wine[1]
    for fn in (uncertainty.context_ensemble, uncertainty.bayesian_bootstrap, uncertainty.mc_dropout):
        s = fn(fitted, X, 3)
        assert s.shape == (3, len(X), 3) and np.allclose(s.sum(-1), 1, atol=1e-4)


def test_mc_dropout_adds_variance_and_cleans_up(fitted, wine):
    X = wine[1]
    s = uncertainty.mc_dropout(fitted, X, 4, p=0.2)
    assert s.std(0).mean() > 0
    assert not any(h for m in fitted._model().modules() for h in getattr(m, "_forward_hooks", {}).values())  # hooks removed


def test_bootstrap_has_more_epistemic_spread_than_identical_views(fitted, wine):
    X = wine[1]
    mi_boot = metrics.decompose(uncertainty.bayesian_bootstrap(fitted, X, 6))["mutual_info"].mean()
    assert mi_boot > 0


def test_distance_ood_separates_shift(fitted, wine):
    X = wine[1]
    det = uncertainty.DistanceOOD(fitted)
    assert det.score(robustness.covariate_shift(X, 2.0)).mean() > det.score(X).mean()


def test_temperature_fit_is_valid(rng):
    p = np.array([[0.99, 0.01]] * 20 + [[0.01, 0.99]] * 20)
    y = np.array([0] * 15 + [1] * 5 + [1] * 15 + [0] * 5)  # overconfident: 75% right at 99%
    t = uncertainty.fit_temperature(p, y)
    assert t > 1
    assert metrics.ece(uncertainty.apply_temperature(p, t), y) < metrics.ece(p, y)


def test_robustness_transformations(rng):
    X = rng.standard_normal((200, 5))
    assert np.isnan(robustness.missing_values(X, 0.3)).mean() == pytest.approx(0.3, abs=0.05)
    assert robustness.add_noise_features(X, 4).shape == (200, 9)
    assert abs(robustness.covariate_shift(X, 2.0).mean() - X.mean()) > 0.2
    y = np.arange(200) % 2
    assert (robustness.label_noise(y, 0.5) != y).mean() > 0.15


def test_fgsm_hurts_more_than_random_noise(wine):
    Xtr, Xte, ytr, yte = wine
    from tabulamind import TabulaMindClassifier

    clf = TabulaMindClassifier(n_ensemble=1).fit(Xtr, ytr)
    clean = (clf.predict(Xte) == yte).mean()
    adv = (clf.predict(robustness.fgsm(clf, Xte, yte, 0.5)) == yte).mean()
    rnd = (clf.predict(Xte + np.random.default_rng(0).choice([-1, 1], Xte.shape) * 0.5 * Xtr.std(0)) == yte).mean()
    assert adv < clean and adv <= rnd


def test_fgsm_zero_eps_is_identity(fitted, wine):
    assert np.allclose(robustness.fgsm(fitted, wine[1], wine[3], 0.0), wine[1])


def test_permutation_importance_finds_signal():
    from tabulamind import TabulaMindClassifier

    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 4))
    y = (X[:, 0] > 0).astype(int)
    clf = TabulaMindClassifier(n_ensemble=1).fit(X[:60], y[:60])
    imp = explain.permutation_importance(clf, X[60:], y[60:], 5)
    assert imp.argmax() == 0 and imp[0] > 0.1


def test_shap_interaction_attention_shapes(fitted, wine):
    Xtr, Xte = wine[0], wine[1]
    sv = explain.shap_values(fitted, Xtr[:20], Xte[:3], nsamples=50)
    assert sv.shape == (3, 13)
    inter = explain.interaction_matrix(fitted, Xte[:15], features=[0, 1, 2, 3])
    assert inter.shape == (4, 4) and np.allclose(inter, inter.T)
    att = explain.feature_attention(fitted, Xte[:5])
    assert att.shape == (13, 13) and np.allclose(att.sum(-1), 1, atol=1e-4)
