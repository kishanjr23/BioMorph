"""Read the small reporting snapshot linked to the verified V2 archive."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "results/v2_report"
LOCKED = ROOT / "results/v2_locked/primary"
ANALYSIS = ROOT / "results/v2_analysis/phase9_primary"
REVIEW = ROOT / "results/v2_analysis/phase9_review"
SENSITIVITY = ROOT / "results/v2_dev/phase9_sensitivity"
REPLAY = ROOT / "results/v2_dev/phase8_development/analysis"
FROZEN = ROOT / "results/v2_dev/phase7/frozen_config.json"
LOCKED_FILES = ("COMPLETE", "manifest.json", "config.json", "macro.csv", "per_gas.csv",
                "per_batch_mean.csv", "splits.csv", "costs_mean.csv")
A4 = "Fly A4 gated + recovery"
MAHA = "aMahalanobis [gated]"
KC = "aKC-NN [gated]"
METRICS = ("auroc", "balanced_accuracy", "fpr", "tpr")
GASES = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia", 4: "Acetaldehyde", 5: "Acetone"}


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def config_digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def validate_snapshot(folder):
    manifest = read_json(folder / "manifest.json")
    summary = read_json(ANALYSIS / "summary.json")
    checked(digest(folder / "manifest.json") == summary["source_manifest_sha256"]
            == (ANALYSIS / "COMPLETE").read_text().strip()
            == read_json(REVIEW / "audit.json")["locked_source_manifest_sha256"],
            "The reporting snapshot and phase 9 results identify different locked runs.")
    checked((folder / "COMPLETE").read_text().strip() == manifest["finished"],
            "Locked completion marker differs from the manifest.")
    checked(manifest["split"] == "locked" and manifest["prior_v1_exposure"]
            and manifest["fit_calibration_batch"] == 1 and manifest["first_update_batch"] == 6
            and manifest["batches"] == [6, 7, 8, 9, 10] and manifest["gases"] == list(GASES)
            and manifest["seed_list"] == list(range(20)) and len(manifest["detectors"]) == 23,
            "The evaluation scenario differs from the completed locked protocol.")
    for name in LOCKED_FILES[2:]:
        checked(digest(folder / name) == manifest["artifacts_sha256"][name], f"Changed locked reporting file: {name}")
    cfg = read_json(folder / "config.json")
    checked(config_digest(cfg) == manifest["config_hash"] == manifest["approved_config_hash"]
            == summary["config_hash"] == (FROZEN.parent / "COMPLETE").read_text().strip()
            and cfg == read_json(FROZEN), "The report configuration is not the approved Phase 7 configuration.")
    checked(manifest["analysis_sha256"] == summary["analysis_sha256"] and summary["confirmatory"]
            and summary["replicates"] == 2000, "The locked inference provenance differs.")
    splits = records(folder / "splits.csv")
    checked(len(splits) == 100 and {(int(row["heldout_gas"]), int(row["seed"])) for row in splits}
            == {(gas, seed) for gas in GASES for seed in manifest["seed_list"]}, "Incomplete split inventory.")
    return manifest, summary


def refresh_snapshot():
    if LOCKED.exists():
        validate_snapshot(LOCKED)
        SNAPSHOT.mkdir(parents=True, exist_ok=True)
        for name in LOCKED_FILES:
            source, destination = LOCKED / name, SNAPSHOT / name
            if not destination.is_file() or digest(destination) != digest(source):
                shutil.copyfile(source, destination)


def load_evidence():
    manifest, summary = validate_snapshot(SNAPSHOT)
    macro = {r["detector"]: r for r in records(SNAPSHOT / "macro.csv")}
    intervals = {r["detector"]: r for r in records(ANALYSIS / "detectors.csv")}
    checked(set(macro) == set(intervals) == set(manifest["detectors"]), "Incomplete detector tables.")
    for name, row in intervals.items():
        for metric in METRICS:
            checked(math.isclose(float(row[metric]), float(macro[name][metric]), rel_tol=0, abs_tol=1e-12)
                    and float(row[f"lo_{metric}"]) <= float(row[f"hi_{metric}"]), f"Inconsistent interval for {name}")
    contrasts = records(ANALYSIS / "contrasts.csv")
    f1 = [row for row in contrasts if row["family"] == "F1"]
    f2 = [row for row in contrasts if row["family"] == "F2"]
    checked(len(f1) == summary["primary_comparisons"] == 5 and len(f2) == summary["secondary_comparisons"] == 11,
            "Incorrect inference family sizes.")
    checked(summary["supports_architectural_advantage"] == all(row["supports_joint_advantage"] == "True" for row in f1),
            "Inconsistent primary claim flag.")
    for row in f1:
        checked(row["model_a"] == A4, "Invalid A4 primary contrast.")
        for metric in METRICS:
            estimate = float(macro[A4][metric]) - float(macro[row["model_b"]][metric])
            checked(math.isclose(estimate, float(row[f"d_{metric}"]), rel_tol=0, abs_tol=1e-12),
                    "A4 primary contrast differs from saved detector metrics.")
    dev = read_json(SENSITIVITY / "manifest.json")
    checked(dev["split"] == "development" and dev["batches"] == [1, 2, 3, 4, 5] and dev["seeds"] == [0, 1]
            and dev["config_hash"] == summary["config_hash"]
            and (SENSITIVITY / "COMPLETE").read_text().strip() == digest(SENSITIVITY / "manifest.json")
            and digest(SENSITIVITY / "macro.csv") == dev["artifacts_sha256"]["macro.csv"],
            "The sensitivity data do not match their development manifest.")
    return {"manifest": manifest, "summary": summary, "macro": macro, "intervals": intervals,
            "f1": f1, "f2": f2, "gas": records(SNAPSHOT / "per_gas.csv"),
            "batch": records(SNAPSHOT / "per_batch_mean.csv"), "dev": records(SENSITIVITY / "macro.csv")}
