import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier as SkTree

from dtree import DecisionTreeClassifier, entropy, gini


def test_impurity_formulas():
    counts = np.array([[5.0, 5.0], [10.0, 0.0]])
    n = counts.sum(axis=1)
    assert np.allclose(gini(counts, n), [0.5, 0.0])
    assert np.allclose(entropy(counts, n), [1.0, 0.0])


def test_perfectly_separable_data_is_fit_exactly():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    tree = DecisionTreeClassifier().fit(X, y)
    assert (tree.predict(X) == y).all()
    assert tree.depth() == 2
    assert tree.n_leaves() == 2


def test_predict_proba_is_a_distribution():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    proba = DecisionTreeClassifier().fit(X, y).predict_proba([[0.4], [2.6]])
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert proba.shape == (2, 2)


def test_max_depth_limits_the_tree():
    X, y = make_classification(n_samples=200, n_features=4, random_state=0)
    shallow = DecisionTreeClassifier(max_depth=1).fit(X, y)
    deep = DecisionTreeClassifier(max_depth=5).fit(X, y)
    assert shallow.depth() == 2          # root + one split level
    assert deep.depth() > shallow.depth()


def test_min_samples_leaf_is_respected():
    X, y = make_classification(n_samples=200, n_features=3, n_informative=2,
                               n_redundant=0, random_state=1)
    tree = DecisionTreeClassifier(min_samples_leaf=20).fit(X, y)

    def leaves(node):
        if "feature" not in node:
            return [node["n"]]
        return leaves(node["left"]) + leaves(node["right"])

    assert min(leaves(tree.tree_)) >= 20


def test_gini_and_entropy_agree_on_an_easy_problem():
    X, y = make_classification(n_samples=300, n_features=6, n_informative=3,
                               n_redundant=2, class_sep=3.0, random_state=2)
    a = DecisionTreeClassifier(criterion="gini").fit(X, y).predict(X)
    b = DecisionTreeClassifier(criterion="entropy").fit(X, y).predict(X)
    assert (a == b).mean() > 0.97


def test_matches_sklearn_on_held_out_data():
    X, y = make_classification(n_samples=600, n_features=6, n_informative=4,
                               n_classes=3, class_sep=1.5, random_state=3)
    ours = DecisionTreeClassifier(max_depth=4).fit(X[:400], y[:400])
    theirs = SkTree(max_depth=4, criterion="gini", random_state=0).fit(X[:400], y[:400])
    a, b = ours.predict(X[400:]), theirs.predict(X[400:])
    assert (a == b).mean() > 0.95
    assert (a == y[400:]).mean() > 0.8


def test_feature_importances_rank_informative_features_first():
    X, y = make_classification(n_samples=500, n_features=8, n_informative=2,
                               n_redundant=0, shuffle=False, random_state=4)
    tree = DecisionTreeClassifier(max_depth=3).fit(X, y)
    imp = tree.feature_importances_
    assert np.isclose(imp.sum(), 1.0)
    assert set(np.argsort(-imp)[:2].tolist()) == {0, 1}


def test_single_class_data():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([7, 7, 7])
    tree = DecisionTreeClassifier().fit(X, y)
    assert (tree.predict(X) == 7).all()
    assert tree.n_leaves() == 1


def test_validation_errors():
    with pytest.raises(ValueError):
        DecisionTreeClassifier(criterion="mae")
    with pytest.raises(ValueError):
        DecisionTreeClassifier(max_depth=-1)
    with pytest.raises(ValueError):
        DecisionTreeClassifier(min_samples_split=1)
    with pytest.raises(ValueError):
        DecisionTreeClassifier(min_samples_leaf=0)
    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit(np.zeros((3, 2)), np.zeros(2))
    with pytest.raises(RuntimeError):
        DecisionTreeClassifier().predict(np.zeros((1, 2)))
