import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import train_test_split


def _split(d, n_train=40, seed=0):
    return train_test_split(d.data, d.target, train_size=n_train, random_state=seed, stratify=d.target)


@pytest.fixture(scope="session")
def wine():
    return _split(load_wine(), 50)


@pytest.fixture(scope="session")
def cancer():
    return _split(load_breast_cancer(), 60)


@pytest.fixture(scope="session")
def iris():
    return _split(load_iris(), 30)


@pytest.fixture(scope="session")
def fitted(wine):
    from tabulamind import TabulaMindClassifier

    Xtr, Xte, ytr, yte = wine
    return TabulaMindClassifier(n_ensemble=3).fit(Xtr, ytr)


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(0)
