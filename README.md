# decision-tree-classifier-from-scratch

A CART decision tree classifier in numpy. Gini and entropy splitting, a vectorised split search
over cumulative class counts, `max_depth` / `min_samples_split` / `min_samples_leaf` /
`max_features`, plus `feature_importances_`, `depth()` and `n_leaves()` for inspecting the tree.
The demo trains it next to scikit-learn's tree on the same split.

## Layout

```
dtree/tree.py      the classifier: impurity, split search, recursive growth, predict
tests/test_tree.py 10 tests, including a prediction-agreement check against sklearn
demo.py            the run whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py` on a 2000-row synthetic set (1500 train / 500 test, 10 features):

```
train rows: 1500  test rows: 500  features: 10

model                               test acc  depth  leaves   fit ms
this repo (gini)                      0.8740     14     102     40.3
this repo (entropy)                   0.8760     14      91     47.2
sklearn (criterion=gini)              0.8760     13     102     10.9
sklearn (criterion=entropy)           0.8820     13      93      9.5

agreement with sklearn predictions:
  gini     0.9740
  entropy  0.9700

top 5 feature importances (gini, this repo):
  feature  3  0.3643
  feature  1  0.2803
  feature  9  0.0946
  feature  0  0.0875
  feature  6  0.0682
```

`python -m pytest -q`:

```
10 passed in 0.57s
```

## What the numbers say

- Test accuracy lands within 0.6 points of scikit-learn on both criteria (0.8740 vs 0.8760 gini,
  0.8760 vs 0.8820 entropy), and the two models agree on 97 to 98 percent of test rows.
- Fitting is about 4 times slower than sklearn here: 40 ms against 11 ms for 1500 rows by 10
  features. The split search is vectorised per feature but runs in Python, and there is no
  presorting or histogram trick.
- Tree depth comes out one level deeper than sklearn (14 against 13) because the stopping rules
  are not identical: sklearn also applies a minimum impurity decrease that this code does not have.

## Limits

- Dense float64 input only, no missing-value handling, no categorical features. Encode them first.
- `predict_proba` returns the class frequencies of the leaf, so it is a rough score rather than a
  calibrated probability.
- No pruning, no sample weights, no min_impurity_decrease, single-threaded.
- The demo uses synthetic data from `make_classification`; no real dataset is included.
