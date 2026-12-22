"""HistGradientBoosting wrapper robust to sparse columns and rare classes."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def _usable(c):
    v = c[np.isfinite(c)]
    if len(v) < 20:
        return False
    _, cnt = np.unique(v, return_counts=True)
    return len(cnt) >= 2 and (len(v) - cnt.max()) >= 10


class SafeHGB:
    """HistGradientBoosting that ignores columns with < 2 distinct values in the fitting data and uses
    early stopping only when every class has enough members."""

    def __init__(self, y, seed, max_iter=300, lr=0.05, leaves=31):
        counts = np.unique(np.asarray(y), return_counts=True)[1]
        es = bool(len(counts) > 1 and counts.min() >= 20 and len(y) >= 200)
        self.m = HistGradientBoostingClassifier(max_iter=max_iter if es else min(max_iter, 150), learning_rate=lr,
                                                max_leaf_nodes=leaves, early_stopping=es, validation_fraction=0.1,
                                                random_state=seed)

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, np.float32)
        self.cols = np.array([_usable(c) for c in X.T], bool)
        if not self.cols.any():
            self.cols[:] = True
        self.m.fit(X[:, self.cols], y, sample_weight=sample_weight)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, np.float32)[:, self.cols])


def hgb(y, seed, max_iter=300, lr=0.05, leaves=31):
    return SafeHGB(y, seed, max_iter, lr, leaves)
