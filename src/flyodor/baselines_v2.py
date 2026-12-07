"""Adaptive conventional detectors for a fair comparison with M3 (docs/MEMORY_DESIGN_SPEC.md, Section 6).

Each has the frozen v1 detector's fit/score behaviour plus `update(X, gate)`, which receives only
standardised features and the detector's OWN gate (score <= its calibration quantile), never labels.
Online settings are fixed a priori (documented in docs/RESEARCH_LOG.md), not tuned on future data.

  AdaptiveKNN          appends gated samples to its reference set (FIFO cap on the added samples)
  AdaptiveMahalanobis  self-assigns each gated sample to its nearest familiar-gas mean and moves
                       that mean toward the assigned samples (EMA, rate lam); covariance frozen
  AdaptiveOCSVM        refits on the Batch-1 fit set plus a sliding window of recent gated samples,
                       with gamma frozen at its Batch-1 value
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM

from .baselines import KNNDetector, MahalanobisDetector, OCSVMDetector


class AdaptiveKNN(KNNDetector):
    adaptive = True

    def __init__(self, k: int = 5, metric: str = "euclidean", max_added: int = 2000):
        super().__init__(k=k, metric=metric)
        self.max_added = int(max_added)
        if self.max_added < 0:
            raise ValueError("max_added must be non-negative")

    def fit(self, X, y=None):
        self.base_ = np.asarray(X, float)
        self.added_ = np.empty((0, self.base_.shape[1]))
        return super().fit(self.base_)

    def update(self, X, gate):
        gate = np.asarray(gate, bool)
        if self.max_added == 0 or not gate.any():
            return
        self.added_ = np.vstack([self.added_, np.asarray(X, float)[gate]])[-self.max_added:]
        ref = np.vstack([self.base_, self.added_])
        algo = "brute" if self.metric == "cosine" else "auto"
        self.nn_ = NearestNeighbors(n_neighbors=self.k, metric=self.metric, algorithm=algo).fit(ref)


class AdaptiveMahalanobis(MahalanobisDetector):
    adaptive = True

    def __init__(self, lam: float = 0.2):
        super().__init__()
        if not 0.0 < lam <= 1.0:
            raise ValueError("lam must be in (0, 1]")
        self.lam = lam

    def _distances(self, X):
        d = np.empty((X.shape[0], self.means_.shape[0]))
        for j, m in enumerate(self.means_):
            diff = X - m
            d[:, j] = np.einsum("ij,jk,ik->i", diff, self.precision_, diff)
        return d

    def update(self, X, gate):
        gate = np.asarray(gate, bool)
        if not gate.any():
            return
        Xg = np.asarray(X, float)[gate]
        assign = self._distances(Xg).argmin(axis=1)        # self-labelling, no true labels
        for j in np.unique(assign):
            self.means_[j] = (1 - self.lam) * self.means_[j] + self.lam * Xg[assign == j].mean(axis=0)


class AdaptiveOCSVM(OCSVMDetector):
    adaptive = True

    def __init__(self, nu: float = 0.05, gamma_mult: float = 1.0, window: int | None = None):
        super().__init__(nu=nu, gamma_mult=gamma_mult)
        if window is not None and int(window) < 0:
            raise ValueError("window must be non-negative")
        self.window = window

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.base_ = X
        self.added_ = np.empty((0, X.shape[1]))
        self.gamma_ = self.gamma_mult / (X.shape[1] * X.var())
        self.window_ = int(self.window) if self.window is not None else len(X)
        self.model_ = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma_).fit(X)
        return self

    def update(self, X, gate):
        gate = np.asarray(gate, bool)
        if self.window_ == 0 or not gate.any():
            return
        self.added_ = np.vstack([self.added_, np.asarray(X, float)[gate]])[-self.window_:]
        self.model_ = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma_).fit(
            np.vstack([self.base_, self.added_]))
