"""Test-then-update runners for adaptive detectors (Phase 5).

Real data, batch-causal (primary; row order inside a batch is NOT physical time, see
docs/PHASE5_ADAPTATION_DESIGN.md Section 1). For each batch b in order:
  1. preprocess with the frozen Batch-1 standardiser       (only historical information)
  2. KC codes                                              (pure)
  3. novelty scores with the CURRENT memory                (pure: scoring never changes state)
  4. record scores and predictions for the whole batch
  5. decide eligibility / acceptance / trust from those scores only (no labels)
  6. update the memory, then move to batch b+1

The benchmark processes each adaptive batch in a seeded permutation of its feature rows.
This gives bounded buffers a deterministic choice when only part of a batch fits.

Synthetic streams have a true time order, so `run_stream` applies the same steps per sample.

Labels enter ONLY in `evaluate_adaptation`, after the run.
Development batches 2-5 are the default; locked batches 6-10 require allow_locked=True (Phase 8).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .adaptation import AdaptationPolicy, ControlledAdaptiveMemory
from .metrics import _metrics
from .preprocess import FrozenStandardizer
from .protocol import Split, check_no_leakage

DEV_BATCHES = (2, 3, 4, 5)
LOCKED_BATCHES = (6, 7, 8, 9, 10)


@dataclass
class Thresholds:
    decision: float
    accept: float
    trust: float


def calibrate(calib_scores: np.ndarray, policy: AdaptationPolicy) -> Thresholds:
    q = lambda p: float(np.quantile(calib_scores, p))  # noqa: E731
    return Thresholds(q(policy.q_decision), q(policy.q_accept), q(policy.q_trust))


def decide(scores: np.ndarray, policy: AdaptationPolicy, th: Thresholds):
    """Eligibility, acceptance and trust from the model's own scores only."""
    eligible = scores <= th.accept if policy.gated else np.ones(len(scores), bool)
    accepted = eligible.copy()
    if policy.max_accept_frac < 1.0 and eligible.any():
        budget = int(np.floor(policy.max_accept_frac * len(scores)))
        cand = np.flatnonzero(eligible)
        keep = cand[np.argsort(scores[cand], kind="stable")[:budget]]   # most familiar first
        accepted = np.zeros_like(eligible)
        accepted[keep] = True
    trusted = accepted & (scores <= th.trust)
    return eligible, accepted, trusted


def _memory(det):
    mem = getattr(det, "memory_", None)
    return mem if isinstance(mem, ControlledAdaptiveMemory) else None


def _score(det, Z):
    """Pure scoring; returns (scores, codes or None)."""
    mem = _memory(det)
    if mem is not None:
        codes = det.codes(Z)
        return mem.score(codes), codes
    return det.score(Z), None


def _update(det, Z, codes, accepted, trusted) -> dict:
    mem = _memory(det)
    if mem is not None:
        return mem.update(codes, accepted, trusted)
    det.update(Z, accepted)
    return {"n_offered": int(len(accepted)), "n_accepted": int(accepted.sum()),
            "n_rejected": int((~accepted).sum()), "n_trusted": int(trusted.sum())}


def _is_adaptive(det) -> bool:
    mem = _memory(det)
    return mem.adaptive if mem is not None else bool(getattr(det, "adaptive", False))


_DIAGNOSTIC_ATTRS = ("log_",)          # run logs, not model state


def model_bytes(det) -> int:
    """Bytes of state needed to score AND update the detector: arrays counted by nbytes, nested objects
    walked recursively, opaque compiled objects (e.g. sklearn KD-trees, tree ensembles) by pickled size.
    Excluded: diagnostic logs, callables (factories), and A5's trusted core/buffer unless the memory uses them."""
    import pickle
    import types

    seen: set[int] = set()

    def size(o) -> int:
        if id(o) in seen:
            return 0
        seen.add(id(o))
        if isinstance(o, np.ndarray):                      # a view holds its base buffer: count the base once
            root = o
            while isinstance(root.base, np.ndarray):
                root = root.base
            if root is not o:
                if id(root) in seen:
                    return 0
                seen.add(id(root))
            return int(root.nbytes)
        if o is None or isinstance(o, (bool, int, float, str, np.generic)):
            return 8
        if isinstance(o, (types.FunctionType, types.MethodType, type)):
            return 0
        if isinstance(o, dict):
            return sum(size(v) for v in o.values())
        if isinstance(o, (list, tuple)):
            return sum(size(v) for v in o)
        if hasattr(o, "__dict__"):
            skip = set(_DIAGNOSTIC_ATTRS)
            if isinstance(o, ControlledAdaptiveMemory):
                if not o.use_trusted:
                    skip |= {"core_", "buffer_"}
                elif not getattr(o, "trusted_core", True):
                    skip |= {"core_"}
            return sum(size(v) for k, v in vars(o).items() if k not in skip)
        try:
            return len(pickle.dumps(o, protocol=pickle.HIGHEST_PROTOCOL))
        except Exception:                                  # pragma: no cover - unpicklable opaque object
            return 0

    return size(det)


def utilization(det) -> dict:
    """Reference-memory use after the latest update. Fly memory: share of KCs depressed (w < 0.05) and mean
    weight. Buffer-based detectors: size and fill of the online buffer (cap = max_added or window)."""
    mem = _memory(det)
    if mem is not None:
        s = mem.state_summary()
        return {"util_frac_silenced": s["frac_silenced"], "util_mean_w": s["mean_w"],
                "util_buffer_n": int(len(getattr(mem, "buffer_", ()))) if mem.use_trusted else 0}
    inner = getattr(det, "det", det)                     # KC-NN wraps the v1 detector
    added = getattr(det, "added_", getattr(inner, "added_", None))
    cap = getattr(det, "max_added", None) or getattr(det, "window_", None)
    out = {"util_buffer_n": int(len(added)) if added is not None else 0}
    if added is not None and cap:
        out["util_buffer_fill"] = float(len(added) / cap)
    return out


@dataclass
class AdaptiveRun:
    name: str
    heldout_gas: int
    seed: int
    thresholds: Thresholds                # INITIAL thresholds (Batch-1 calibration)
    calib_scores: np.ndarray
    b1_novel_scores: np.ndarray
    samples: pd.DataFrame                 # one row per scored test sample (no labels), incl. the
                                          # decision threshold in force when it was predicted
    updates: list[dict] = field(default_factory=list)
    final_thresholds: Thresholds | None = None
    adaptive: bool = False                # whether the detector could update during the run


def run_batch_causal(name, factory, df: pd.DataFrame, X: np.ndarray, s: Split,
                     policy: AdaptationPolicy, batches=DEV_BATCHES, allow_locked: bool = False,
                     track_costs: bool = True, *, preserve_input_order: bool = False) -> AdaptiveRun:
    """Run the benchmark order by default. Phase 5 replay can use its historical input order."""
    batches = tuple(batches)
    if not allow_locked and set(batches) & set(LOCKED_BATCHES):
        raise PermissionError("batches 6-10 are locked for the final V2 evaluation (Phase 8)")
    if list(batches) != sorted(set(batches)):
        raise ValueError("batches must be distinct and in ascending (chronological) order")
    check_no_leakage(df, s)
    gas, batch = df["gas_id"].to_numpy(), df["batch"].to_numpy()

    scaler = FrozenStandardizer().fit(X[s.fit_idx])
    t0 = time.perf_counter()
    det = factory(s.seed).fit(scaler.transform(X[s.fit_idx]), gas[s.fit_idx])
    t_fit = time.perf_counter() - t0
    calib_scores, _ = _score(det, scaler.transform(X[s.calib_idx]))
    th = th0 = calibrate(calib_scores, policy)
    Z_calib = scaler.transform(X[s.calib_idx])
    b1_nov = np.flatnonzero((batch == C.TRAIN_BATCH) & (gas == s.heldout_gas))
    b1_novel_scores, _ = _score(det, scaler.transform(X[b1_nov]))
    adaptive = _is_adaptive(det)

    rows, updates = [], []
    for b in batches:
        idx = s.test_idx[batch[s.test_idx] == b]
        if len(idx) == 0:
            raise ValueError(f"batch {b} has no test samples")
        Xb = X[idx]
        record_order = slice(None)
        if adaptive and not preserve_input_order:
            # Canonicalize feature rows so the same seed permutes the same observations
            # regardless of file order. Identical feature rows are interchangeable in memory.
            canonical = np.lexsort(Xb.T[::-1])
            order = np.random.default_rng([s.seed, b]).permutation(canonical)
            Xb = Xb[order]
            record_order = np.argsort(order)
        Zb = scaler.transform(Xb)                                     # 1
        t0 = time.perf_counter()
        sb, codes = _score(det, Zb)                                     # 2-3 (pure)
        t_score = time.perf_counter() - t0
        elig, acc, trust = decide(sb, policy, th)                       # 5 (own scores only)
        rows.append(pd.DataFrame({"row": idx, "batch": b, "score": sb[record_order],
                                  "pred_novel": sb[record_order] > th.decision,
                                  "eligible": elig[record_order] & adaptive,
                                  "accepted": acc[record_order] & adaptive,
                                  "trusted": trust[record_order] & adaptive, "tau_decision": th.decision}))  # 4
        q = np.quantile(sb, [0.05, 0.25, 0.5, 0.75, 0.95])
        entry = {"batch": b, "tau_decision": th.decision, "tau_accept": th.accept, "tau_trust": th.trust,
                 "score_q05": q[0], "score_q25": q[1], "score_q50": q[2], "score_q75": q[3], "score_q95": q[4],
                 "n_scored": int(len(idx)), "t_fit_s": t_fit, "t_score_s": t_score, "t_update_s": 0.0,
                 "t_recalib_s": 0.0}
        if adaptive:
            t0 = time.perf_counter()
            entry.update(_update(det, Zb, codes, acc, trust))           # 6
            entry["t_update_s"] = time.perf_counter() - t0
            if policy.recalibrate:                                      # historical B1 data only
                t0 = time.perf_counter()
                th = calibrate(_score(det, Z_calib)[0], policy)
                entry["t_recalib_s"] = time.perf_counter() - t0
                entry.update({"tau_decision_next": th.decision, "tau_accept_next": th.accept,
                              "tau_trust_next": th.trust})
        elif _memory(det) is not None:
            entry.update(_memory(det).state_summary())
        if track_costs:
            entry["model_bytes"] = model_bytes(det)
            entry.update(utilization(det))
        updates.append(entry)
    return AdaptiveRun(name, s.heldout_gas, s.seed, th0, calib_scores, b1_novel_scores,
                       pd.concat(rows, ignore_index=True), updates, final_thresholds=th, adaptive=adaptive)


def run_stream(det, Z_stream: np.ndarray, policy: AdaptationPolicy, th: Thresholds,
               Z_calib: np.ndarray | None = None, recalibrate_every: int = 1) -> AdaptiveRun:
    """Per-sample test-then-update on a stream with TRUE time order (synthetic data only).
    With policy.recalibrate, thresholds are recomputed from Z_calib every `recalibrate_every` samples."""
    if policy.recalibrate and Z_calib is None:
        raise ValueError("recalibration needs the Batch-1 calibration samples (Z_calib)")
    adaptive = _is_adaptive(det)
    th0 = th
    rows, updates = [], []
    for t in range(len(Z_stream)):
        z = Z_stream[t:t + 1]
        s, codes = _score(det, z)
        elig, acc, trust = decide(s, policy, th)
        rows.append({"row": t, "batch": t, "score": float(s[0]), "pred_novel": bool(s[0] > th.decision),
                     "eligible": bool(elig[0] and adaptive), "accepted": bool(acc[0] and adaptive),
                     "trusted": bool(trust[0] and adaptive), "tau_decision": th.decision,
                     "tau_accept": th.accept})
        if adaptive:
            updates.append({"t": t, **_update(det, z, codes, acc, trust)})
            if policy.recalibrate and (t + 1) % recalibrate_every == 0:
                th = calibrate(_score(det, Z_calib)[0], policy)
    return AdaptiveRun("stream", -1, -1, th0, np.array([]), np.array([]), pd.DataFrame(rows), updates,
                       final_thresholds=th, adaptive=adaptive)


# ------------------------------------------------------------------ evaluation (labels allowed here only)
def evaluate_adaptation(run: AdaptiveRun, novel: np.ndarray) -> pd.DataFrame:
    """Per batch: AUROC/AUPRC/FPR/detection plus adaptation contamination. `novel` is aligned with
    run.samples rows and is read only here, after the run."""
    smp = run.samples.assign(novel=np.asarray(novel, int))
    out = []
    for b, g in smp.groupby("batch", sort=False):
        m = _metrics(g["score"].to_numpy(), g["novel"].to_numpy(), run.thresholds.decision)
        acc = g["accepted"].to_numpy()
        nov = g["novel"].to_numpy() == 1
        # threshold-dependent metrics come from the RECORDED predictions (threshold in force at the time)
        pred = g["pred_novel"].to_numpy()
        m["fpr_familiar"] = float(pred[~nov].mean()) if (~nov).any() else np.nan
        m["detection_rate"] = float(pred[nov].mean()) if nov.any() else np.nan
        m.update({"batch": b, "n_accepted": int(acc.sum()), "n_rejected": int((~acc).sum()),
                  "accepted_novel": int((acc & nov).sum()),
                  "contamination": float((acc & nov).sum() / acc.sum()) if acc.any() else 0.0,
                  "novel_acceptance_rate": float(acc[nov].mean()) if nov.any() else np.nan,
                  "familiar_acceptance_rate": float(acc[~nov].mean()) if (~nov).any() else np.nan,
                  "n_trusted": int(g["trusted"].sum()),
                  "trusted_novel": int((g["trusted"].to_numpy() & nov).sum())})
        out.append(m)
    return pd.DataFrame(out)
