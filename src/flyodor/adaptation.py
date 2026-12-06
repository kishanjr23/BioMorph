"""Phase 5: controlled online adaptation for the KC->MBON familiarity memory (variants A0-A5).

Design: docs/PHASE5_ADAPTATION_DESIGN.md. Three decisions are kept separate:
  * novelty prediction   s(x) > tau_decision            (frozen, Batch-1 calibration, 95th percentile)
  * adaptation eligibility s(x) <= tau_accept            (conservative, stricter than tau_decision)
  * trusted admission    s(x) <= tau_trust (A5 only)     (stricter still)
These thresholds are applied by the runner (adaptive_runner.py) from the model's OWN scores; labels are
never available here. `score()` is pure: it never changes the memory.

ControlledAdaptiveMemory
  training (Batch 1):  for each fit sample in seeded order
        w_j <- max(w_min, delta * w_j)              if KC j is active
        w_j <- min(1, w_j + eps)                    otherwise                 (eps = 0: graded M1)
  online update(codes, accept, trust):
        n_j = accepted samples activating j (capped at n_cap)
        w_j <- max(w_min, w_j * delta_a ** n_j)     depression on accepted samples only
        recovery (timing configurable, see RECOVERY_MODES), bounded:
        w_j <- w_j + eps_a * (1 - w_j)              for recovering cells
        A5 retention: cells supported by trusted codes are exempt from recovery. trusted_core=True (Phase 5
        default) counts the Batch-1 core (all fit codes) as trusted; trusted_core=False uses only the bounded
        online buffer (Phase 6 benchmark A5, see docs/BENCHMARK_PROTOCOL_V2.md Section 2)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .memory_v2 import MemoryBase

RECOVERY_MODES = ("none", "every_update", "periodic", "inactivity")
HIST_BINS = np.linspace(0.0, 1.0, 11)


class ControlledAdaptiveMemory(MemoryBase):
    def __init__(self, delta: float = 0.5, eps: float = 0.0, w_min: float = 0.0,
                 online: bool = True, delta_a: float = 0.95, eps_a: float = 0.01, n_cap: int = 5,
                 recovery_mode: str = "every_update", recovery_period: int = 1, idle_updates: int = 3,
                 use_trusted: bool = False, buffer_size: int = 500, trusted_core: bool = True, seed: int = 0):
        super().__init__()
        if not 0.0 <= delta < 1.0:
            raise ValueError("delta must be in [0, 1)")
        if not 0.0 <= w_min < 1.0:
            raise ValueError("w_min must be in [0, 1)")
        if not 0.0 < delta_a <= 1.0 or not 0.0 <= eps_a <= 1.0 or not 0.0 <= eps <= 1.0:
            raise ValueError("delta_a in (0, 1], eps and eps_a in [0, 1]")
        if recovery_mode not in RECOVERY_MODES:
            raise ValueError(f"recovery_mode must be one of {RECOVERY_MODES}")
        if int(n_cap) < 1 or int(recovery_period) < 1 or int(idle_updates) < 1 or int(buffer_size) < 0:
            raise ValueError("n_cap, recovery_period, idle_updates >= 1; buffer_size >= 0")
        self.delta, self.eps, self.w_min, self.seed = delta, eps, w_min, seed
        self.online, self.delta_a, self.eps_a, self.n_cap = online, delta_a, eps_a, int(n_cap)
        self.recovery_mode, self.recovery_period = recovery_mode, int(recovery_period)
        self.idle_updates, self.use_trusted, self.buffer_size = int(idle_updates), use_trusted, int(buffer_size)
        self.trusted_core = bool(trusted_core)            # False: protection from the bounded online buffer only
        self.adaptive = bool(online)
        self.log_: list[dict] = []

    # ---------------------------------------------------------------- training
    def _train(self, codes):
        m = codes.shape[1]
        self.step_ = 0
        self.last_active_ = np.full(m, -10**9)
        for i in np.random.default_rng(self.seed).permutation(len(codes)):
            a = codes[i]
            self.w_ = np.where(a, np.maximum(self.w_min, self.w_ * self.delta),
                               np.minimum(1.0, self.w_ + self.eps))
            self.last_active_[a] = 0
        self.core_ = codes.copy()                         # Batch-1 trusted core (A5), never evicted
        self.buffer_ = np.zeros((0, m), dtype=bool)       # trusted online samples (A5), FIFO

    # ---------------------------------------------------------------- online
    def trusted_support(self) -> np.ndarray:
        if not self.use_trusted:
            return np.zeros_like(self.w_, dtype=bool)
        support = self.buffer_.any(axis=0)
        return support | self.core_.any(axis=0) if self.trusted_core else support

    def update(self, codes, accept, trust=None) -> dict:
        if self.w_ is None:
            raise RuntimeError("fit() first")
        if not self.online:
            raise RuntimeError("this memory is frozen (online=False)")
        codes = np.asarray(codes, dtype=bool)
        accept = np.asarray(accept, dtype=bool)
        trust = np.zeros_like(accept) if trust is None else (np.asarray(trust, dtype=bool) & accept)
        if accept.shape != (codes.shape[0],):
            raise ValueError("accept must have one entry per sample")
        self.step_ += 1
        counts = np.minimum(codes[accept].sum(axis=0), self.n_cap)
        hit = counts > 0
        w = self.w_.copy()
        w[hit] = np.maximum(self.w_min, w[hit] * np.power(self.delta_a, counts[hit]))
        self.last_active_[hit] = self.step_

        if self.recovery_mode == "none":
            rec = np.zeros_like(hit)
        elif self.recovery_mode == "every_update":
            rec = ~hit
        elif self.recovery_mode == "periodic":
            rec = ~hit if self.step_ % self.recovery_period == 0 else np.zeros_like(hit)
        else:                                             # inactivity
            rec = (self.step_ - self.last_active_) >= self.idle_updates
        protected = self.trusted_support()
        rec = rec & ~protected
        before = w[rec].copy()
        w[rec] += self.eps_a * (1.0 - w[rec])
        self.w_ = w

        if self.use_trusted and trust.any():
            self.buffer_ = np.vstack([self.buffer_, codes[trust]])[-self.buffer_size:] \
                if self.buffer_size > 0 else self.buffer_
        entry = {"step": self.step_, "n_offered": int(len(accept)), "n_accepted": int(accept.sum()),
                 "n_rejected": int((~accept).sum()), "n_trusted": int(trust.sum()),
                 "cells_depressed": int(hit.sum()), "cells_recovered": int(rec.sum()),
                 "recovery_gain": float((w[rec] - before).sum()), "cells_protected": int(protected.sum()),
                 "buffer_size": int(len(self.buffer_)), **self.state_summary()}
        self.log_.append(entry)
        return entry

    def state_summary(self) -> dict:
        s = super().state_summary()
        s["frac_at_floor"] = float((self.w_ <= self.w_min + 1e-12).mean()) if self.w_min > 0 else s["frac_silenced"]
        s["w_hist"] = np.histogram(self.w_, bins=HIST_BINS)[0].tolist()
        return s


# ------------------------------------------------------------------ variants and policy
@dataclass(frozen=True)
class AdaptationPolicy:
    """How the runner turns the model's own scores into decisions. q_* are quantiles of the Batch-1
    CALIBRATION scores (never of test data)."""
    gated: bool = True                  # False = update on every sample (naive negative control)
    q_decision: float = 0.95            # novelty threshold (95th percentile -> 5% target FPR)
    q_accept: float = 0.5               # eligibility: score <= this calibration quantile
    q_trust: float = 0.25               # A5: trusted admission (stricter)
    max_accept_frac: float = 1.0        # cap on accepted share of an update (most familiar first)
    recalibrate: bool = False           # after each update, recompute all thresholds by re-scoring the
                                        # Batch-1 CALIBRATION samples under the current memory (historical,
                                        # familiar-by-construction data; keeps score units consistent)


# Phase-5 defaults, fixed from SYNTHETIC exploration only (no real data); Phase 7 tunes them on Batches 1-5.
# delta_a = 0.8 (depression rate 0.2): online learning must be comparable to the training rule, otherwise
# accepted drifted samples never become familiar (delta_a = 0.95 failed to track any drift).
ONLINE_DEFAULTS = dict(delta_a=0.8, eps_a=0.01, n_cap=5, buffer_size=500)
GATED = AdaptationPolicy(gated=True, q_accept=0.8, q_trust=0.5, recalibrate=True)
UNGATED = AdaptationPolicy(gated=False, q_accept=0.8, q_trust=0.5, recalibrate=True)

# name -> (memory kwargs beyond training params, policy). Training params (delta, eps, w_min) come from
# Batch-1 tuning or from Phase 7 and are passed in separately. Recovery timing defaults to once per
# update (= once per batch in the batch-causal runner); synthetic streams override it with a period.
VARIANTS = {
    "A0 frozen binary": (dict(online=False), GATED),
    "A1 frozen graded": (dict(online=False), GATED),
    "A2 online, no recovery (naive)": (dict(recovery_mode="none"), UNGATED),
    "A3 online + recovery": (dict(recovery_mode="every_update"), UNGATED),
    "A4 gated + recovery": (dict(recovery_mode="every_update"), GATED),
    "A5 gated + recovery + trusted": (dict(recovery_mode="every_update", use_trusted=True), GATED),
}


def make_variant_memory(name: str, delta: float, eps: float = 0.0, w_min: float = 0.0, seed: int = 0,
                        **overrides) -> ControlledAdaptiveMemory:
    kw, _ = VARIANTS[name]
    if name.startswith("A0"):
        delta, eps, w_min = 0.0, 0.0, 0.0                 # binary memory
    params = {**ONLINE_DEFAULTS, **kw, **overrides}
    return ControlledAdaptiveMemory(delta=delta, eps=eps, w_min=w_min, seed=seed, **params)
