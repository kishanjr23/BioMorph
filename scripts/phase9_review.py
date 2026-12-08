"""Audit Phase 9 outputs and export the locked A4 and fly-ablation diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_benchmark_v2 import ROOT, data_sha256, fingerprint
from flyodor import benchmark_analysis as BA
from flyodor import config as C

LOCKED = ROOT / "results/v2_locked/primary"
INFERENCE = ROOT / "results/v2_analysis/phase9_primary"
REVIEW = ROOT / "results/v2_analysis/phase9_review"
SENSITIVITY = ROOT / "results/v2_dev/phase9_sensitivity"
DEVELOPMENT = ROOT / "results/v2_dev/phase8_development/continuous"
EXPECTED_CONFIG = "0bed28c343b65f88"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def adjusted(p):
    """Independent step-down computation used by the artifact audit."""
    ordered = np.argsort(p)
    factors = np.arange(len(p), 0, -1)
    out = np.empty_like(p)
    out[ordered] = np.minimum(1.0, np.maximum.accumulate(p[ordered] * factors))
    return out


def validate_inference():
    manifest = read_json(LOCKED / "manifest.json")
    primary_hash = fingerprint(LOCKED / "manifest.json")
    review = read_json(INFERENCE / "summary.json")
    check((INFERENCE / "COMPLETE").read_text().strip() == primary_hash == review["source_manifest_sha256"]
          and manifest["analysis_sha256"] == review["analysis_sha256"]
          and review["config_hash"] == EXPECTED_CONFIG and review["replicates"] == 2000
          and review["bootstrap_seed"] == 20261208 and review["prior_v1_exposure"] and review["confirmatory"],
          "Locked inference provenance mismatch")
    check(all(fingerprint(LOCKED / f) == h for f, h in manifest["artifacts_sha256"].items()),
          "Locked source payload changed")
    table = pd.read_csv(INFERENCE / "contrasts.csv")
    macro = pd.read_csv(LOCKED / "macro.csv").set_index("detector")
    for con, row in zip(BA.contrasts(manifest["detectors"]), table.itertuples(index=False), strict=True):
        label = " + ".join(f"{sign} × {name}" for name, sign in con.terms)
        check((row.family, row.contrast, row.terms) == (con.family, con.label, label), "Unexpected contrast")
        for metric in BA.METRICS:
            estimate = sum(sign * macro.loc[name, metric] for name, sign in con.terms)
            check(np.isclose(getattr(row, "d_" + metric), estimate, rtol=0, atol=1e-13),
                  "Locked contrast point estimate differs from the verified macro table")
            lo, hi = getattr(row, "lo_" + metric), getattr(row, "hi_" + metric)
            check(np.isfinite(lo) and np.isfinite(hi) and lo <= hi, "Invalid interval")
    for family, expected in (("F1", 5), ("F2", 11)):
        f = table[table["family"] == family]
        check(len(f) == expected, "Incorrect family size")
        p = f[["p_auroc", "p_balanced_accuracy"]].max(axis=1).to_numpy()
        pos = f[["d_auroc", "d_balanced_accuracy"]].gt(0).all(axis=1)
        neg = f[["d_auroc", "d_balanced_accuracy"]].lt(0).all(axis=1)
        for actual, expected_p in (
            ("p_iut_holm", adjusted(np.where(pos, p, 1.0))),
            ("p_joint_either_direction_holm", adjusted(np.where(pos | neg, p, 1.0))),
            ("p_balanced_accuracy_holm", adjusted(f["p_balanced_accuracy"].to_numpy())),
        ):
            check(np.allclose(f[actual], expected_p, rtol=0, atol=1e-13), "Holm correction differs")
    def flagged(name):
        if name not in macro.index:
            return False
        record = macro.loc[name]
        return bool(record["tpr"] < 0.5 or not 0.05 <= record["pred_novel_rate"] <= 0.95
                    or record["n_gases_flag_constant_prediction"] or record["n_gases_flag_rejects_novelty"])

    inferential = table[table["family"] != "exploratory"]
    for row in inferential.itertuples(index=False):
        concordant = row.p_joint_either_direction_holm <= 0.05
        forward = row.p_iut_holm <= 0.05 and concordant and not flagged(row.model_a)
        reverse = (concordant and row.d_auroc < 0 and row.d_balanced_accuracy < 0
                   and not flagged(row.model_b))
        false_alarm = (row.model_a == BA.A4 and not flagged(row.model_a)
                       and row.d_fpr < 0 and row.hi_fpr < 0 and row.lo_tpr > -0.05
                       and row.d_balanced_accuracy > 0 and row.p_balanced_accuracy_holm <= 0.05)
        check((row.supports_joint_advantage, row.supports_reverse_advantage, row.supports_fpr_gain)
              == (forward, reverse, false_alarm), "Protocol claim flags differ from the audit")
    primary = inferential[inferential["family"] == "F1"]
    check(review["supports_architectural_advantage"] == bool(primary["supports_joint_advantage"].all()),
          "Primary architecture claim differs from the audited comparisons")
    intervals = pd.read_csv(INFERENCE / "detectors.csv").set_index("detector")
    check(set(intervals.index) == set(macro.index) and all(np.allclose(intervals[k], macro.loc[intervals.index, k])
                                                           for k in BA.METRICS), "Detector interval point estimates differ")
    return table, primary_hash


def validate_sensitivity():
    manifest = read_json(SENSITIVITY / "manifest.json")
    check((SENSITIVITY / "COMPLETE").read_text().strip() == fingerprint(SENSITIVITY / "manifest.json")
          and manifest["config_hash"] == EXPECTED_CONFIG and manifest["batches"] == [1, 2, 3, 4, 5]
          and manifest["development_data_sha256"] == data_sha256(manifest["batches"])
          and all(fingerprint(SENSITIVITY / f) == h for f, h in manifest["artifacts_sha256"].items()),
          "Development sensitivity provenance mismatch")
    check(fingerprint(ROOT / "scripts/phase9_sensitivity.py") == manifest["runner_sha256"],
          "Development sensitivity source differs from its manifest")
    shots = pd.read_csv(SENSITIVITY / "per_batch.csv", dtype={"batch": str})
    key = ["detector", "batch", "heldout_gas", "seed"]
    source = pd.read_csv(DEVELOPMENT / "per_batch.csv", dtype={"batch": str}).set_index(key)
    split_key = ["heldout_gas", "seed"]
    splits = pd.read_csv(SENSITIVITY / "splits.csv").sort_values(split_key).reset_index(drop=True)
    reference_splits = pd.read_csv(DEVELOPMENT / "splits.csv").sort_values(split_key).reset_index(drop=True)
    check(len(splits) == 10 and splits.equals(reference_splits), "Development split receipts differ")
    repeated = shots[shots["arm"] == "frozen"].set_index(key)
    baseline = source.loc[repeated.index]
    metrics = [*BA.METRICS, "n_accepted", "contamination"]
    check(np.allclose(repeated[metrics], baseline[metrics], equal_nan=True), "Frozen development controls changed")
    check(len(shots) == 3360 and not shots.duplicated([*key, "arm", "override_capacity"]).any()
          and set(shots["heldout_gas"]) == set(range(1, 6)) and set(shots["seed"]) == {0, 1}
          and set(shots["batch"]) == {"2", "3", "4", "5"}
          and shots.groupby(["detector", "arm", "override_capacity"]).size().eq(40).all(),
          "Incomplete sensitivity design")
    budgets = shots[shots["arm"].isin(["capped_gate", "equal_quota"])]
    exact = budgets["arm"] == "equal_quota"
    cap = np.floor(budgets["n"] * manifest["accept_fraction"])
    check(budgets["n_accepted"].le(cap).all() and budgets.loc[exact, "n_accepted"].eq(cap[exact]).all(),
          "Admission budget not matched")
    costs = pd.read_csv(SENSITIVITY / "costs.csv")
    buffered = costs[costs["arm"] == "buffer"]
    check(buffered.groupby("detector")["override_capacity"].nunique().eq(6).all()
          and buffered["detector"].nunique() == 9 and
          buffered.loc[buffered["override_capacity"] == 0, "logical_online_bytes"].eq(0).all(),
          "Incomplete or unbounded buffer sweep")
    check(np.allclose(costs["logical_bytes"], costs[["logical_model_bytes", "logical_base_reference_bytes",
                                                   "logical_online_bytes"]].sum(axis=1))
          and costs["online_capacity_fill"].dropna().between(0, 1).all(), "Incorrect logical storage accounting")
    hist = pd.read_csv(SENSITIVITY / "weight_histograms.csv")
    check(len(hist) == 640 and hist.filter(regex="^bin_").sum(axis=1).eq(2000).all(),
          "Incorrect histogram counts")
    return len(shots), len(hist)


def diagnostics(contrasts):
    metrics = ["auroc", "balanced_accuracy", "fpr", "tpr", "n_accepted", "accepted_novel",
               "novel_acceptance_rate", "contamination", "oracle_tpr_at_fpr05", "pred_novel_rate"]
    m = pd.read_csv(LOCKED / "per_batch.csv", dtype={"batch": str})
    match = (m["detector"] == BA.A4) & (m["batch"] != "pooled")
    gas_batch = m[match].groupby(["heldout_gas", "batch"])[metrics].mean().reset_index()
    gas_batch.insert(1, "heldout_name", gas_batch["heldout_gas"].map(C.GAS_NAMES))
    check(len(gas_batch) == 25, "Missing A4 gas/batch cells")
    pairs = [(BA.A4, BA.A3), (BA.A2, BA.A3), (BA.A5, BA.A4), (BA.A1, "KC-NN"), (BA.A4, BA.A1)]
    selected = []
    for a, b in pairs:
        row = contrasts[(contrasts["model_a"] == a) & (contrasts["model_b"] == b)].copy()
        if row.empty:
            row = contrasts[(contrasts["model_a"] == b) & (contrasts["model_b"] == a)].copy()
        check(len(row) == 1, "Missing fly comparison")
        selected.append(row)
    return gas_batch, pd.concat(selected, ignore_index=True)


def main():
    contrasts, manifest = validate_inference()
    batch_records, histograms = validate_sensitivity()
    a4, ablations = diagnostics(contrasts)
    REVIEW.mkdir(parents=True)
    a4.to_csv(REVIEW / "a4_by_gas_and_batch.csv", index=False)
    ablations.to_csv(REVIEW / "fly_comparisons.csv", index=False)
    info = {"locked_source_manifest_sha256": manifest, "locked_contrasts_checked": len(contrasts),
            "development_detector_batch_records_checked": batch_records, "development_histograms_checked": histograms}
    (REVIEW / "audit.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
