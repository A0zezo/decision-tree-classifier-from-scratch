"""A CART classification tree in NumPy, with gini or entropy splits.

Split search is exact per feature: sort the column once, then use cumulative
per-class counts so every candidate threshold is scored in vectorised form.
"""
from __future__ import annotations

import numpy as np


def gini(counts: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Gini impurity for each row of class counts (n is the row total)."""
    return 1.0 - ((counts ** 2).sum(axis=1) / np.clip(n ** 2, 1e-12, None))


def entropy(counts: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Shannon entropy in bits for each row of class counts."""
    safe = np.clip(counts, 1e-12, None)
    logs = np.where(counts > 0, np.log2(safe), 0.0)
    return np.log2(np.clip(n, 1e-12, None)) - (counts * logs).sum(axis=1) / np.clip(n, 1e-12, None)


class DecisionTreeClassifier:
    def __init__(self, criterion: str = "gini", max_depth: int | None = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: int | None = None, seed: int = 0):
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be >= 0")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        if max_features is not None and max_features < 1:
            raise ValueError("max_features must be >= 1")
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self._impurity = gini if criterion == "gini" else entropy
        self.tree_ = None
        self.classes_ = None
        self.feature_importances_ = None

    # ---------- fitting ----------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2d and have the same length as y")
        if len(X) == 0:
            raise ValueError("cannot fit on an empty data set")
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.n_features_ = X.shape[1]
        self._rng = np.random.default_rng(self.seed)
        self._importances = np.zeros(self.n_features_)
        self.tree_ = self._build(X, y_enc, depth=0)
        total = self._importances.sum()
        self.feature_importances_ = (self._importances / total) if total > 0 else self._importances
        return self

    def _counts(self, y_enc):
        counts = np.zeros((1, len(self.classes_)))
        np.add.at(counts, (0, y_enc), 1)
        return counts

    def _build(self, X, y_enc, depth):
        counts = self._counts(y_enc)
        node = {"n": len(y_enc), "counts": counts[0].copy(), "depth": depth}
        n = len(y_enc)
        pure = (counts[0] > 0).sum() == 1
        if pure or (self.max_depth is not None and depth >= self.max_depth) or n < self.min_samples_split:
            return node
        split = self._best_split(X, y_enc)
        if split is None:
            return node
        feature, threshold, gain = split
        mask = X[:, feature] <= threshold
        node.update({"feature": feature, "threshold": threshold})
        node["left"] = self._build(X[mask], y_enc[mask], depth + 1)
        node["right"] = self._build(X[~mask], y_enc[~mask], depth + 1)
        self._importances[feature] += gain * n
        return node

    def _best_split(self, X, y_enc):
        n, p = X.shape
        n_classes = len(self.classes_)
        onehot = np.zeros((n, n_classes))
        onehot[np.arange(n), y_enc] = 1.0
        parent_counts = onehot.sum(axis=0, keepdims=True)
        parent_impurity = float(self._impurity(parent_counts, np.array([n]))[0])

        features = np.arange(p)
        if self.max_features is not None and self.max_features < p:
            features = self._rng.choice(p, size=self.max_features, replace=False)

        best = None
        min_leaf = self.min_samples_leaf
        for f in features:
            order = np.argsort(X[:, f], kind="mergesort")
            xs = X[order, f]
            csum = np.cumsum(onehot[order], axis=0)
            left_n = np.arange(1, n)
            right_n = n - left_n
            valid = (left_n >= min_leaf) & (right_n >= min_leaf) & (xs[1:] > xs[:-1])
            if not valid.any():
                continue
            left_counts = csum[:-1]
            right_counts = csum[-1] - csum[:-1]
            left_imp = self._impurity(left_counts, left_n)
            right_imp = self._impurity(right_counts, right_n)
            weighted = (left_n * left_imp + right_n * right_imp) / n
            gain = np.where(valid, parent_impurity - weighted, -np.inf)
            j = int(np.argmax(gain))
            if gain[j] > 1e-12 and (best is None or gain[j] > best[2]):
                best = (int(f), float((xs[j] + xs[j + 1]) / 2.0), float(gain[j]))
        return best

    # ---------- prediction ----------
    def _proba(self, node):
        counts = node["counts"]
        return counts / counts.sum()

    def predict_proba(self, X):
        if self.tree_ is None:
            raise RuntimeError("call fit before predict")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = np.empty((len(X), len(self.classes_)))
        for i, row in enumerate(X):
            node = self.tree_
            while "feature" in node:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            out[i] = self._proba(node)
        return out

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]

    # ---------- inspection ----------
    def depth(self) -> int:
        def walk(node):
            if "feature" not in node:
                return 1
            return 1 + max(walk(node["left"]), walk(node["right"]))
        return walk(self.tree_)

    def n_leaves(self) -> int:
        def walk(node):
            if "feature" not in node:
                return 1
            return walk(node["left"]) + walk(node["right"])
        return walk(self.tree_)
