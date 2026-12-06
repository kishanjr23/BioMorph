"""Prequential (score-then-adapt) protocol for adaptive detectors (docs/MEMORY_DESIGN_SPEC.md, Section 6).

For one held-out gas and seed:
  1. Batch 1: fit the standardiser and detector on the fit set; set the decision threshold tau
     (95th percentile of calibration scores) and the gate threshold tau_g (q_gate quantile of the
     SAME calibration scores). Both are then frozen.
  2. For b = 2..10 in chronological order:
       a. score every sample of batch b with the CURRENT model  -> these are the reported scores
       b. gate = (score <= tau_g)        the model's own decision; no label is read
       c. detector.update(Z_b, gate)     (adaptive detectors only)
Labels are used only AFTER the run, for evaluation (test_novel) and the evaluation-only monitor
`gate_heldout_frac`. A frozen detector gives exactly the same scores as protocol.run_detector.

SUPERSEDED (Phase 5) by adaptive_runner.run_batch_causal. Guarded since the Phase 6 audit: it runs the
development batches 2-5 by default and refuses the locked batches 6-10 unless allow_locked=True.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import config as C
from .preprocess import FrozenStandardizer
from .protocol import RunResult, Split, check_no_leakage

DEV_BATCHES = (2, 3, 4, 5)
LOCKED_BATCHES = (6, 7, 8, 9, 10)


@dataclass
class PrequentialResult(RunResult):
    gate_threshold: float = float("nan")
    monitors: list[dict] = field(default_factory=list)   # one row per test batch


def run_prequential(name: str, factory: Callable[[int], object], df: pd.DataFrame, X: np.ndarray,
                    s: Split, q_gate: float | None = 0.5,
                    target_fpr: float = C.TARGET_FPR, batches=DEV_BATCHES,
                    allow_locked: bool = False) -> PrequentialResult:
    batches = tuple(batches)
    if not allow_locked and set(batches) & set(LOCKED_BATCHES):
        raise PermissionError("batches 6-10 are locked for the final V2 evaluation (Phase 8)")
    if list(batches) != sorted(set(batches)):
        raise ValueError("batches must be distinct and in ascending (chronological) order")
    check_no_leakage(df, s)
    gas = df["gas_id"].to_numpy()
    batch = df["batch"].to_numpy()
    s = Split(s.heldout_gas, s.seed, s.fit_idx, s.calib_idx, s.test_idx[np.isin(batch[s.test_idx], batches)])

    scaler = FrozenStandardizer().fit(X[s.fit_idx])
    det = factory(s.seed).fit(scaler.transform(X[s.fit_idx]), gas[s.fit_idx])
    adaptive = bool(getattr(det, "adaptive", False))

    calib_scores = det.score(scaler.transform(X[s.calib_idx]))
    threshold = float(np.quantile(calib_scores, 1.0 - target_fpr))
    # q_gate=None: ungated diagnostic, every sample updates the model (still label-free)
    gate_threshold = float("inf") if q_gate is None else float(np.quantile(calib_scores, q_gate))
    calib_fpr = float(np.mean(calib_scores > threshold))
    b1_novel_idx = np.flatnonzero((batch == C.TRAIN_BATCH) & (gas == s.heldout_gas))
    b1_novel_scores = det.score(scaler.transform(X[b1_novel_idx]))    # state after Batch 1 only

    test_batch = batch[s.test_idx]
    test_scores = np.empty(len(s.test_idx))
    monitors = []
    for b in batches:
        pos = np.flatnonzero(test_batch == b)          # positions inside test_idx, file order
        Zb = scaler.transform(X[s.test_idx[pos]])
        sb = det.score(Zb)                              # a. score with the current state
        test_scores[pos] = sb
        gate = sb <= gate_threshold                     # b. own decision only
        row = {"batch": b, "n": len(pos), "n_gated": int(gate.sum())}
        if adaptive:
            det.update(Zb, gate)                        # c. adapt AFTER scoring
            if hasattr(det, "state_summary"):
                row.update(det.state_summary())
        monitors.append(row)

    test_novel = (gas[s.test_idx] == s.heldout_gas).astype(int)
    for row in monitors:                                # evaluation-only, computed after the run
        pos = np.flatnonzero(test_batch == row["batch"])
        g = test_scores[pos] <= gate_threshold
        row["gate_heldout_frac"] = float(test_novel[pos][g].mean()) if g.any() else 0.0

    return PrequentialResult(
        heldout_gas=s.heldout_gas, seed=s.seed, detector=name, threshold=threshold,
        calib_fpr=calib_fpr, test_scores=test_scores, test_novel=test_novel, test_batch=test_batch,
        calib_scores=calib_scores, b1_novel_scores=b1_novel_scores,
        gate_threshold=gate_threshold, monitors=monitors)
