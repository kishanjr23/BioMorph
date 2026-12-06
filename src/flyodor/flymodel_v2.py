"""Fly detector with an injectable familiarity memory (v2). The v1 detector in flymodel.py is unchanged.

FlyDetectorV2 reuses the v1 encoder and ablation logic (FlyFamiliarityDetector) and only replaces
how the memory is built:  memory_factory(seed) -> a memory from memory_v2 (M0-M3).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .flymodel import FlyFamiliarityDetector
from .memory_v2 import MemoryBase


class FlyDetectorV2(FlyFamiliarityDetector):
    def __init__(self, memory_factory: Callable[[int], MemoryBase], seed: int = 0, n_kc: int = 2000,
                 conn: int = 7, active_frac: float = 0.05, variant: str = "full"):
        if variant == "kc_nn":
            raise ValueError("kc_nn replaces the memory with stored codes; use the v1 detector for it")
        super().__init__(seed=seed, n_kc=n_kc, conn=conn, active_frac=active_frac, beta=0.0,
                         variant=variant)
        self.memory_factory = memory_factory

    def fit(self, X: np.ndarray, y=None) -> "FlyDetectorV2":
        self.encoder_ = self._build_encoder(X.shape[1])
        self.memory_ = self.memory_factory(self.seed).fit(self.codes(X, _fit=True))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.memory_.score(self.codes(X))

    @property
    def adaptive(self) -> bool:
        return getattr(self.memory_, "adaptive", False)

    def update(self, X: np.ndarray, gate: np.ndarray) -> None:
        """Online, label-free adaptation (M3). Raises for frozen memories."""
        self.memory_.update(self.codes(X), gate)
