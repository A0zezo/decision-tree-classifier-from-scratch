"""Compare this CART implementation with scikit-learn on the same split."""
import time

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as SkTree

from dtree import DecisionTreeClassifier

X, y = make_classification(n_samples=2000, n_features=10, n_informative=5,
                           n_redundant=2, class_sep=1.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
print(f"train rows: {len(X_train)}  test rows: {len(X_test)}  features: {X.shape[1]}")
print()

print(f"{'model':<34}{'test acc':>10}{'depth':>7}{'leaves':>8}{'fit ms':>9}")
for criterion in ("gini", "entropy"):
    t0 = time.perf_counter()
    mine = DecisionTreeClassifier(criterion=criterion).fit(X_train, y_train)
    fit_ms = (time.perf_counter() - t0) * 1000
    acc = (mine.predict(X_test) == y_test).mean()
    print(f"{'this repo (' + criterion + ')':<34}{acc:>10.4f}{mine.depth():>7}{mine.n_leaves():>8}{fit_ms:>9.1f}")

for criterion in ("gini", "entropy"):
    t0 = time.perf_counter()
    ref = SkTree(criterion=criterion, random_state=0).fit(X_train, y_train)
    fit_ms = (time.perf_counter() - t0) * 1000
    acc = (ref.predict(X_test) == y_test).mean()
    print(f"{'sklearn (criterion=' + criterion + ')':<34}{acc:>10.4f}{ref.get_depth():>7}{ref.get_n_leaves():>8}{fit_ms:>9.1f}")

print()
print("agreement with sklearn predictions:")
for criterion in ("gini", "entropy"):
    a = DecisionTreeClassifier(criterion=criterion).fit(X_train, y_train).predict(X_test)
    b = SkTree(criterion=criterion, random_state=0).fit(X_train, y_train).predict(X_test)
    print(f"  {criterion:<9}{(a == b).mean():.4f}")

print()
print("top 5 feature importances (gini, this repo):")
mine = DecisionTreeClassifier(criterion="gini").fit(X_train, y_train)
order = np.argsort(-mine.feature_importances_)[:5]
for i in order:
    print(f"  feature {i:>2}  {mine.feature_importances_[i]:.4f}")
