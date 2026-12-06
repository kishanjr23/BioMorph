"""Revised KC->MBON familiarity memories M0-M3 (design: docs/MEMORY_DESIGN_SPEC.md, Section 4).

All memories share one interface and one novelty score:
    fit(codes)            learn from Batch-1 familiar KC codes (bool array, n x m)
    score(codes)          s(x) = mean weight over the sample's active KCs, in [0, 1]
    update(codes, gate)   online adaptation (M3 only); `gate` comes from the model's OWN scores,
                          never from labels
    state_summary()       saturation monitors

Provenance (see the spec): [P] published, [E] our engineering choice.
    M0  binary depression, w -> 0                         [P] Dasgupta et al. 2018, delta = eps = 0
    M1  graded depression, w -> delta * w                 [P] Dasgupta et al. 2018, eps = 0
    M2  M1 + additive recovery of inactive KCs, w <= 1    [P] Eq. 2 of Dasgupta et al. 2018; cap [E]
    M3  M2 training + gated, label-free, batch-level
        depression and soft recovery after Batch 1        [E], motivated by Hattori et al. 2017
"""
from __future__ import annotations

import numpy as np


class MemoryBase:
    """Single-output KC->MBON memory with weights w in [0, 1]^m, initialised to 1."""

    adaptive = False

    def __init__(self):
        self.w_: np.ndarray | None = None

    # ---------------------------------------------------------------- interface
    def fit(self, codes: np.ndarray) -> "MemoryBase":
        codes = np.asarray(codes, dtype=bool)
        self.w_ = np.ones(codes.shape[1])
        self._train(codes)
        return self

    def score(self, codes: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("fit() first")
        codes = np.asarray(codes, dtype=bool)
        n_active = codes.sum(axis=1)
        s = (codes.astype(float) @ self.w_) / np.maximum(n_active, 1)
        s[n_active == 0] = 1.0                      # nothing to recognise -> completely novel
        return s

    def update(self, codes: np.ndarray, gate: np.ndarray) -> None:
        raise RuntimeError(f"{type(self).__name__} is frozen after training (no online update)")

    def state_summary(self) -> dict:
        if self.w_ is None:
            raise RuntimeError("fit() first")
        return {"frac_silenced": float((self.w_ < 0.05).mean()),
                "mean_w": float(self.w_.mean()),
                "frac_untouched": float((self.w_ >= 1.0).mean())}

    # ---------------------------------------------------------------- per variant
    def _train(self, codes: np.ndarray) -> None:
        raise NotImplementedError


class BinaryMemory(MemoryBase):
    """M0: any KC active for a training sample is silenced (w = 0). Identical to v1 with beta = 0."""

    def _train(self, codes):
        self.w_[codes.any(axis=0)] = 0.0


class GradedDepressionMemory(MemoryBase):
    """M1: w_j = delta ** n_j, where n_j = number of training samples that activated KC j.
    Order-independent (multiplication commutes). delta = 0 reduces to M0."""

    def __init__(self, delta: float = 0.9):
        super().__init__()
        if not 0.0 <= delta < 1.0:
            raise ValueError("delta must be in [0, 1)")
        self.delta = delta

    def _train(self, codes):
        self.w_ = np.power(self.delta, codes.sum(axis=0), dtype=float)


class RecoveryMemory(MemoryBase):
    """M2: per training presentation (Dasgupta et al. 2018, Eq. 2), with an upper bound [E]:
        w_j <- delta * w_j                    if KC j is active
        w_j <- min(w_max, w_j + eps)          otherwise
    Presentation order matters once eps > 0, so samples are presented in a seeded random order."""

    def __init__(self, delta: float = 0.5, eps: float = 0.01, w_max: float = 1.0, seed: int = 0):
        super().__init__()
        if not 0.0 <= delta < 1.0:
            raise ValueError("delta must be in [0, 1)")
        if not 0.0 <= eps <= 1.0:
            raise ValueError("eps must be in [0, 1]")
        self.delta, self.eps, self.w_max, self.seed = delta, eps, w_max, seed

    def _present(self, active: np.ndarray) -> None:
        self.w_ = np.where(active, self.w_ * self.delta, np.minimum(self.w_max, self.w_ + self.eps))

    def _train(self, codes):
        order = np.random.default_rng(self.seed).permutation(len(codes))
        for i in order:
            self._present(codes[i])


class AdaptiveMemory(RecoveryMemory):
    """M3: trained exactly like M2 on Batch 1, then adapted once per later batch [E]:
        n_j   = number of GATED samples in the batch that activate KC j
        w_j  <- w_j * delta_a ** min(n_j, n_cap)        if n_j > 0   (familiarity consolidation)
        w_j  <- w_j + eps_a * (1 - w_j)                 if n_j = 0   (soft, bounded recovery)
    The gate is the model's own decision (score <= a Batch-1 calibration quantile), so no label is
    used. Counts make the update independent of row order inside a batch."""

    adaptive = True

    def __init__(self, delta: float = 0.5, eps: float = 0.01, delta_a: float = 0.95,
                 eps_a: float = 0.01, n_cap: int = 5, w_max: float = 1.0, seed: int = 0):
        super().__init__(delta=delta, eps=eps, w_max=w_max, seed=seed)
        if not 0.0 < delta_a <= 1.0:
            raise ValueError("delta_a must be in (0, 1]")
        if not 0.0 <= eps_a <= 1.0:
            raise ValueError("eps_a must be in [0, 1]")
        if int(n_cap) < 1:
            raise ValueError("n_cap must be >= 1")
        self.delta_a, self.eps_a, self.n_cap = delta_a, eps_a, int(n_cap)
        self.history_: list[dict] = []

    def update(self, codes: np.ndarray, gate: np.ndarray) -> None:
        if self.w_ is None:
            raise RuntimeError("fit() first")
        codes = np.asarray(codes, dtype=bool)
        gate = np.asarray(gate, dtype=bool)
        if gate.shape != (codes.shape[0],):
            raise ValueError("gate must have one entry per sample")
        counts = codes[gate].sum(axis=0)
        hit = counts > 0
        w = self.w_.copy()
        w[hit] *= np.power(self.delta_a, np.minimum(counts[hit], self.n_cap))
        w[~hit] += self.eps_a * (self.w_max - w[~hit])
        self.w_ = w
        self.history_.append({"n_gated": int(gate.sum()), "n_batch": int(len(gate)), **self.state_summary()})


MEMORIES = {"M0": BinaryMemory, "M1": GradedDepressionMemory, "M2": RecoveryMemory, "M3": AdaptiveMemory}
