"""Phase 6 benchmark metrics (docs/BENCHMARK_PROTOCOL_V2.md, Section 5).

Labels are used ONLY here, after a run has finished. Three families are kept strictly apart:

  threshold-independent   AUROC, AUPRC, AUROC degradation vs the Batch-1 reference, and ORACLE TPR at a
                          fixed FPR (an upper bound that uses test labels to place the threshold; it is a
                          ranking diagnostic, never an operational result)
  threshold-dependent     computed from the predictions RECORDED during the run (the threshold in force
                          when each sample was scored): FPR, TPR (= detection rate), FNR, TNR, balanced
                          accuracy, precision, F1, predicted-novel rate
  adaptation / cost       contamination, acceptance rates, timing, model size, memory utilisation

Aggregation: run (gas x seed) -> per batch; "macro" = mean over batches within a run (each batch weighted
equally, as in v1), then mean over seeds, then mean over held-out gases (each gas weighted equally).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

THRESHOLD_INDEPENDENT = ("auroc", "auprc", "auroc_degradation", "oracle_tpr_at_fpr05", "oracle_tpr_at_fpr10")
THRESHOLD_DEPENDENT = ("fpr", "tpr", "fnr", "tnr", "balanced_accuracy", "precision", "f1", "pred_novel_rate")
ADAPTATION = ("n_accepted", "contamination", "novel_acceptance_rate", "familiar_acceptance_rate")

# degeneracy rules (Section 6): flagged models cannot "win" on FPR
DEGENERATE_RATE = (0.05, 0.95)   # predicted-novel rate outside this band = (almost) constant prediction
MIN_TPR = 0.5                    # detects fewer than half of the novel samples = rejects novelty


def _oracle_tpr(novel, scores, fpr_target):
    fpr, tpr, _ = roc_curve(novel, scores)
    return float(tpr[fpr <= fpr_target + 1e-12].max())


def threshold_independent(scores, novel, ref_auroc: float = np.nan) -> dict:
    scores, novel = np.asarray(scores, float), np.asarray(novel, int)
    both = (novel == 0).any() and (novel == 1).any()
    if not both:
        return {k: np.nan for k in THRESHOLD_INDEPENDENT}
    auroc = float(roc_auc_score(novel, scores))
    return {"auroc": auroc, "auprc": float(average_precision_score(novel, scores)),
            "auroc_degradation": float(ref_auroc - auroc) if np.isfinite(ref_auroc) else np.nan,
            "oracle_tpr_at_fpr05": _oracle_tpr(novel, scores, 0.05),
            "oracle_tpr_at_fpr10": _oracle_tpr(novel, scores, 0.10)}


def threshold_dependent(pred_novel, novel) -> dict:
    pred, nov = np.asarray(pred_novel, bool), np.asarray(novel, int) == 1
    fam = ~nov
    tp, fn = int((pred & nov).sum()), int((~pred & nov).sum())
    fp, tn = int((pred & fam).sum()), int((~pred & fam).sum())
    tpr = tp / (tp + fn) if nov.any() else np.nan
    tnr = tn / (tn + fp) if fam.any() else np.nan
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    return {"fpr": 1 - tnr if fam.any() else np.nan, "tpr": tpr, "fnr": 1 - tpr if nov.any() else np.nan,
            "tnr": tnr, "balanced_accuracy": (tpr + tnr) / 2 if (nov.any() and fam.any()) else np.nan,
            "precision": precision, "f1": f1, "pred_novel_rate": float(pred.mean()) if len(pred) else np.nan,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def adaptation_metrics(accepted, novel, adaptive: bool = True) -> dict:
    """Contamination is UNDEFINED (NaN) when nothing was accepted; for a non-adaptive run every adaptation
    metric is NaN (not 0), so static models never show a misleading "0% contamination"."""
    acc, nov = np.asarray(accepted, bool), np.asarray(novel, int) == 1
    if not adaptive:
        return {k: np.nan for k in ("n_accepted", "accepted_novel", "contamination", "novel_acceptance_rate",
                                    "familiar_acceptance_rate")}
    return {"n_accepted": int(acc.sum()), "accepted_novel": int((acc & nov).sum()),
            "contamination": float((acc & nov).sum() / acc.sum()) if acc.any() else np.nan,
            "novel_acceptance_rate": float(acc[nov].mean()) if nov.any() else np.nan,
            "familiar_acceptance_rate": float(acc[~nov].mean()) if (~nov).any() else np.nan}


def reference_auroc(run) -> float:
    """No-drift reference: Batch-1 calibration (familiar) vs Batch-1 held-out gas, under the INITIAL model."""
    s = np.r_[run.calib_scores, run.b1_novel_scores]
    y = np.r_[np.zeros(len(run.calib_scores), int), np.ones(len(run.b1_novel_scores), int)]
    return float(roc_auc_score(y, s))


def evaluate_run(run, novel, gas=None) -> pd.DataFrame:
    """One row per test batch plus a 'pooled' row (all test batches together). `novel` (and optionally the
    true gas id `gas`, for per-familiar-gas FPR) are aligned with run.samples and read only here."""
    smp = run.samples.assign(novel=np.asarray(novel, int))
    if gas is not None:
        smp = smp.assign(gas=np.asarray(gas, int))
    ref = reference_auroc(run)
    rows = []
    groups = [(str(b), g) for b, g in smp.groupby("batch", sort=False)] + [("pooled", smp)]
    for b, g in groups:
        nov = g["novel"].to_numpy()
        row = {"batch": b, "n": len(g), "n_novel": int(nov.sum()), "novel_prevalence": float(nov.mean()),
               "ref_auroc": ref,
               **threshold_independent(g["score"].to_numpy(), nov, ref),
               **threshold_dependent(g["pred_novel"].to_numpy(), nov),
               **adaptation_metrics(g["accepted"].to_numpy(), nov, getattr(run, "adaptive", True))}
        if gas is not None:
            for gid, gg in g[g["novel"] == 0].groupby("gas"):
                row[f"fpr_gas{int(gid)}"] = float(gg["pred_novel"].mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.insert(0, "detector", run.name)
    out.insert(1, "heldout_gas", run.heldout_gas)
    out.insert(2, "seed", run.seed)
    return out


def run_costs(run) -> dict:
    """Timing, size and utilisation from the runner's per-batch log."""
    u = pd.DataFrame(run.updates)
    n = u["n_scored"].sum()
    out = {"detector": run.name, "heldout_gas": run.heldout_gas, "seed": run.seed,
           "t_fit_s": float(u["t_fit_s"].iloc[0]),
           "t_score_per_sample_ms": float(1e3 * u["t_score_s"].sum() / n) if n else np.nan,
           "t_update_per_batch_s": float(u["t_update_s"].mean()),
           "t_recalib_per_batch_s": float(u["t_recalib_s"].mean())}
    if "model_bytes" in u:
        out.update({"model_bytes_initial": int(u["model_bytes"].iloc[0]),
                    "model_bytes_final": int(u["model_bytes"].iloc[-1]),
                    "model_bytes_max": int(u["model_bytes"].max())})
    for c in [c for c in u.columns if c.startswith("util_")]:
        out[c + "_final"] = float(u[c].iloc[-1])
    return out


# ------------------------------------------------------------------ aggregation
def macro(per_batch: pd.DataFrame, metrics=None, by=("detector",)) -> pd.DataFrame:
    """Batch-macro within each run, then mean over seeds (with SD), then mean over held-out gases.
    Returns one row per `by` group with <metric> (macro mean) and <metric>_sd_seed (mean over gases of the
    across-seed SD). 'pooled' rows are excluded."""
    metrics = list(metrics or THRESHOLD_INDEPENDENT + THRESHOLD_DEPENDENT + ADAPTATION)
    d = per_batch[per_batch["batch"] != "pooled"]
    keys = list(by)
    run_lvl = d.groupby(keys + ["heldout_gas", "seed"])[metrics].mean()
    gas_mean = run_lvl.groupby(keys + ["heldout_gas"]).mean()
    gas_sd = run_lvl.groupby(keys + ["heldout_gas"]).std(ddof=1)
    out = gas_mean.groupby(keys).mean()
    sd = gas_sd.groupby(keys).mean().add_suffix("_sd_seed")
    return pd.concat([out, sd], axis=1).reset_index()


def per_gas(per_batch: pd.DataFrame, metrics=None) -> pd.DataFrame:
    metrics = list(metrics or THRESHOLD_INDEPENDENT + THRESHOLD_DEPENDENT + ADAPTATION)
    d = per_batch[per_batch["batch"] != "pooled"]
    return (d.groupby(["detector", "heldout_gas", "seed"])[metrics].mean()
            .groupby(["detector", "heldout_gas"]).mean().reset_index())


def per_batch_mean(per_batch: pd.DataFrame, metrics=None) -> pd.DataFrame:
    """Mean over seeds then gases for each batch (batches with missing classes give NaN AUROC and are
    skipped by the mean)."""
    metrics = list(metrics or THRESHOLD_INDEPENDENT + THRESHOLD_DEPENDENT + ADAPTATION)
    d = per_batch[per_batch["batch"] != "pooled"]
    return (d.groupby(["detector", "batch", "heldout_gas"])[metrics].mean()
            .groupby(["detector", "batch"]).mean().reset_index())


# ------------------------------------------------------------------ success rules (Section 6)
def flags(row: pd.Series | dict) -> dict:
    """Degeneracy flags on one aggregate row (macro, per gas or per batch). An UNDEFINED (NaN) value is
    flagged: a model whose prediction rate or detection rate cannot be computed cannot pass the rule."""
    r = dict(row)
    lo, hi = DEGENERATE_RATE
    rate, tpr = r.get("pred_novel_rate", np.nan), r.get("tpr", np.nan)
    return {"flag_constant_prediction": bool(not np.isfinite(rate) or rate < lo or rate > hi),
            "flag_rejects_novelty": bool(not np.isfinite(tpr) or tpr < MIN_TPR)}


def flags_by_level(per_batch: pd.DataFrame) -> pd.DataFrame:
    """Per detector: flags on the macro row, plus the number of held-out gases whose per-gas row is flagged.
    The success rule requires a model to be unflagged at the macro level AND in every gas (Section 6)."""
    pg = per_gas(per_batch, metrics=["pred_novel_rate", "tpr"])
    f = pd.concat([pg[["detector"]], pg.apply(lambda r: pd.Series(flags(r)), axis=1)], axis=1)
    return (f.groupby("detector")[["flag_constant_prediction", "flag_rejects_novelty"]].sum()
            .rename(columns=lambda c: f"n_gases_{c}").reset_index())


def fpr_gain_counts(candidate: dict, reference: dict, max_tpr_drop: float = 0.05) -> bool:
    """Descriptive point-estimate rule on macro rows (inferential requirements: protocol Section 8).
    An FPR reduction of `candidate` vs `reference` counts ONLY if detection (TPR) drops by at most
    `max_tpr_drop` (absolute, i.e. 5 percentage points), balanced accuracy is strictly higher, and the
    candidate is not flagged. Any NaN input makes the rule fail."""
    f = flags(candidate)
    if any(v > 0 for k, v in dict(candidate).items() if k.startswith("n_gases_flag")):
        return False                                   # flagged in at least one held-out gas
    return bool(candidate["fpr"] < reference["fpr"]
                and reference["tpr"] - candidate["tpr"] <= max_tpr_drop
                and candidate["balanced_accuracy"] > reference["balanced_accuracy"]
                and not (f["flag_constant_prediction"] or f["flag_rejects_novelty"]))
