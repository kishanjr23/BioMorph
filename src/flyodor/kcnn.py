"""KC nearest-neighbour detectors: the fly model's sparse KC code WITHOUT the synaptic familiarity memory.

Score = 1 - max overlap with any stored reference code (overlap = shared active KCs / k). Same encoder,
wiring seed and settings as the fly models, so a comparison with them isolates the memory rule.

  KCNearestNeighbour       static: reference = Batch-1 fit codes (identical to v1 variant 'kc_nn')
  AdaptiveKCNearestNeighbour  adds accepted samples' codes to a FIFO-bounded buffer (max_added)
"""
from __future__ import annotations

import numpy as np

from .encoder import overlap
from .flymodel import FlyFamiliarityDetector


class KCNearestNeighbour:
    adaptive = False

    def __init__(self, seed: int = 0, n_kc: int = 2000, conn: int = 7, active_frac: float = 0.05):
        self.det = FlyFamiliarityDetector(seed=seed, n_kc=n_kc, conn=conn, active_frac=active_frac,
                                          variant="kc_nn")

    def fit(self, X, y=None):
        self.det.fit(X)
        self.base_ = self.det.stored_.copy()
        return self

    def codes(self, X):
        return self.det.codes(X)

    def score(self, X):
        return 1.0 - overlap(self.det.codes(X), self.det.stored_).max(axis=1)


class AdaptiveKCNearestNeighbour(KCNearestNeighbour):
    adaptive = True

    def __init__(self, max_added: int = 500, **kw):
        super().__init__(**kw)
        self.max_added = int(max_added)
        if self.max_added < 0:
            raise ValueError("max_added must be non-negative")

    def fit(self, X, y=None):
        super().fit(X)
        self.added_ = np.zeros((0, self.base_.shape[1]), dtype=bool)
        return self

    def update(self, X, accepted):
        accepted = np.asarray(accepted, bool)
        if self.max_added == 0 or not accepted.any():
            return
        self.added_ = np.vstack([self.added_, self.det.codes(np.asarray(X)[accepted])])[-self.max_added:]
        self.det.stored_ = np.vstack([self.base_, self.added_])
