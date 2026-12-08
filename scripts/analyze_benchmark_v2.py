"""Validate a completed V2 run and apply the frozen revision-2 statistical analysis."""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from run_benchmark_v2 import (FROZEN, ROOT, RUN_FILES, analysis_sha256, code_sha256, data_sha256,
                              fingerprint, git_commit, split_digest, uncommitted_code)
from flyodor import bench_metrics as BM
from flyodor import bench_registry as BR
from flyodor import benchmark_analysis as BA
from flyodor import config as C
from flyodor.adaptive_runner import DEV_BATCHES, LOCKED_BATCHES
from flyodor.data import load_batch
from flyodor.protocol import make_split

KEYS = ["detector", "heldout_gas", "seed"]
BATCH_KEYS = [*KEYS, "batch"]
CHANNELS = ("row", "score", "pred", "eligible", "accepted", "trusted", "tau")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Archive:
    """Validate the run envelope up front. Reconstruct the metric cells from saved predictions."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        m = self.manifest = read_json(self.root / "manifest.json")
        cfg = read_json(self.root / "config.json")
        require((self.root / "COMPLETE").read_text(encoding="utf-8").strip() == m["finished"],
                "Missing or inconsistent COMPLETE marker")
        require(BR.config_hash(cfg) == m["config_hash"] and cfg["status"] == m["config_status"],
                "Config provenance mismatch")
        self.gases, self.seeds, self.batches = map(tuple, (m["gases"], m["seed_list"], m["batches"]))
        self.detectors = tuple(m["detectors"])
        known = tuple(s.name for s in BR.specs(cfg.get("shared")))
        require(self.detectors and set(self.detectors) <= set(known) and len(set(self.detectors)) == len(self.detectors),
                "Invalid detector inventory")
        require(self.gases and set(self.gases) <= set(C.PRIMARY_HELDOUT_GASES)
                and len(set(self.gases)) == len(self.gases)
                and self.seeds and self.seeds == tuple(range(m["seeds"])), "Invalid gas or seed inventory")
        require(m["split"] in ("dev", "locked"), "Unknown benchmark split")
        self.locked = m["split"] == "locked"
        if self.locked:
            self.verify_locked(cfg, known)
            input_batches = tuple(range(1, C.N_BATCHES + 1))
        else:
            require(self.batches in tuple(DEV_BATCHES[i:] for i in range(len(DEV_BATCHES))),
                    "Invalid development batches")
            input_batches = (C.TRAIN_BATCH, *DEV_BATCHES)
        require(m["input_batches"] == list(input_batches) and m["data_sha256"] == data_sha256(input_batches),
                "Raw data provenance mismatch")
        require(m["fit_calibration_batch"] == C.TRAIN_BATCH and m["first_update_batch"] == self.batches[0]
                and m["adaptive_batch_order"] == "seeded_feature_permutation", "Run protocol metadata mismatch")
        require(set(m["artifacts_sha256"]) == set(RUN_FILES)
                and all(fingerprint(self.root / f) == m["artifacts_sha256"][f] for f in RUN_FILES),
                "Run payload is missing or has changed")
        self.data = pd.concat([load_batch(b) for b in input_batches], ignore_index=True)
        self.rows = np.flatnonzero(self.data["batch"].isin(self.batches))
        self.row_batches = self.data["batch"].to_numpy()[self.rows]
        self.verify_tables()
        self.records = []

    def verify_locked(self, cfg, known):
        m = self.manifest
        require(self.root.parent == ROOT / "results" / "v2_locked", "Locked archive is outside its official root")
        require(self.batches == LOCKED_BATCHES and self.gases == tuple(C.PRIMARY_HELDOUT_GASES)
                and self.seeds == tuple(range(C.N_SEEDS)) and self.detectors == known,
                "Locked run does not contain the full precommitted grid")
        require(cfg["status"] == "frozen" and cfg == read_json(ROOT / FROZEN)
                and m.get("approved_config_hash") == m["config_hash"]
                and m["config_hash"] == (ROOT / FROZEN.parent / "COMPLETE").read_text().strip(),
                "Locked run lacks the exact recorded and approved frozen configuration")
        attempt = read_json(self.root.parent / "ATTEMPT.json")
        require(attempt == {"tag": self.root.name, "config_hash": m["config_hash"], "git_commit": m["git_commit"]},
                "Locked attempt receipt differs from manifest")
        require(m["prior_v1_exposure"] is True and not m["uncommitted_code"] and not uncommitted_code()
                and m["git_commit"] != "unknown" and git_commit() != "unknown"
                and m["code_sha256"] == code_sha256() and m["analysis_sha256"] == analysis_sha256(),
                "Locked run code or analysis provenance mismatch")

    def verify_tables(self):
        splits = pd.read_csv(self.root / "splits.csv")
        expected_splits = {(g, seed): split_digest(make_split(self.data, g, seed))
                           for g, seed in product(self.gases, self.seeds)}
        require(len(splits) == len(expected_splits) and
                splits.set_index(["heldout_gas", "seed"])["split_sha"].to_dict() == expected_splits,
                "Split hashes do not reproduce")
        runs = set(product(self.detectors, self.gases, self.seeds))
        days = set(product(self.detectors, self.gases, self.seeds, self.batches))
        costs = pd.read_csv(self.root / "costs.csv")
        updates = pd.read_csv(self.root / "updates.csv")
        saved = pd.read_csv(self.root / "per_batch.csv", dtype={"batch": str})
        require(len(costs) == len(runs) and set(costs[KEYS].itertuples(index=False, name=None)) == runs,
                "Incomplete costs table")
        require(len(updates) == len(days) and set(updates[BATCH_KEYS].itertuples(index=False, name=None)) == days,
                "Incomplete update table")
        metrics_grid = {(n, g, s, str(b)) for n, g, s, b in days} | {(n, g, s, "pooled") for n, g, s in runs}
        require(len(saved) == len(metrics_grid)
                and set(saved[BATCH_KEYS].itertuples(index=False, name=None)) == metrics_grid, "Incomplete per-batch table")
        self.thresholds = updates.set_index(BATCH_KEYS)["tau_decision"]
        self.saved = saved.set_index(BATCH_KEYS)

    def cells(self):
        """Recompute AUROC, FPR, TPR and balanced accuracy while reading each stored vector once."""
        expected = {f"{d}|{g}|{s}|{channel}" for d, g, s, channel in
                    product(self.detectors, self.gases, self.seeds, CHANNELS)}
        gases = self.data["gas_id"].to_numpy()[self.rows]
        masks = {b: self.row_batches == b for b in self.batches}
        self.records.clear()
        with np.load(self.root / "samples.npz", allow_pickle=False) as archive:
            require(len(archive.files) == len(expected) and set(archive.files) == expected,
                    "Sample archive has missing or unexpected channels")
            shape = (len(self.seeds), len(self.detectors), len(self.rows))
            for g in self.gases:
                novel = gases == g
                scores = np.empty(shape)
                predictions = np.empty(shape, dtype=bool)
                for si, s in enumerate(self.seeds):
                    for di, d in enumerate(self.detectors):
                        key = f"{d}|{g}|{s}|"
                        row, score, pred, elig, acc, trust, tau = (archive[key + c] for c in CHANNELS)
                        require(all(v.shape == self.rows.shape for v in (row, score, pred, elig, acc, trust, tau))
                                and np.issubdtype(row.dtype, np.integer) and np.array_equal(row, self.rows),
                                f"Unpaired or malformed stored rows: {key}")
                        require(all(x.dtype == bool for x in (pred, elig, acc, trust))
                                and np.isfinite(score).all() and np.isfinite(tau).all()
                                and np.array_equal(pred, score > tau) and not np.any(acc & ~elig)
                                and not np.any(trust & ~acc), f"Inconsistent recorded decisions: {key}")
                        scores[si, di] = score
                        predictions[si, di] = pred
                        for b, mask in masks.items():
                            require(np.all(tau[mask] == tau[mask][0]) and
                                    np.isclose(self.thresholds.loc[(d, g, s, b)], tau[mask][0], rtol=1e-12, atol=1e-12),
                                    f"Recorded threshold differs from update table: {key}{b}")
                            self.compare_metrics(d, g, s, str(b), novel[mask], score[mask], pred[mask])
                        self.compare_metrics(d, g, s, "pooled", novel, score, pred)
                for b, mask in masks.items():
                    yield g, b, novel[mask], scores[:, :, mask], predictions[:, :, mask]

    def compare_metrics(self, d, g, seed, b, labels, score, pred):
        require(labels.any() and (~labels).any(), "A benchmark batch needs familiar and novel observations")
        actual = BM.threshold_dependent(pred, labels)
        actual["auroc"] = float(roc_auc_score(labels, score))
        fields = [*BA.METRICS, "pred_novel_rate"]
        saved = self.saved.loc[(d, g, seed, b)]
        require(saved["n"] == len(labels) and saved["n_novel"] == labels.sum()
                and np.allclose([actual[k] for k in fields], saved[fields].to_numpy(float), rtol=1e-12, atol=1e-12),
                f"Saved metrics differ from recorded predictions: {d}|{g}|{seed}|{b}")
        if b != "pooled":
            self.records.append(dict(zip(BATCH_KEYS, (d, g, seed, b))) | {k: actual[k] for k in fields})

    def points(self):
        records = pd.DataFrame(self.records)
        macro = BM.macro(records, metrics=[*BA.METRICS, "pred_novel_rate"]).set_index("detector")
        gas_flags = BM.flags_by_level(records).set_index("detector")
        result = macro.join(gas_flags).sort_index()
        saved = pd.read_csv(self.root / "macro.csv", index_col="detector").sort_index()
        require(result.index.equals(saved.index) and
                np.allclose(result.to_numpy(), saved[result.columns].to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True),
                "Saved macro table differs from recomputed batch-macro values")
        return result.to_dict(orient="index")


def compare_development(warm, cold):
    require(not warm.locked and not cold.locked and warm.batches == DEV_BATCHES and cold.batches == (4, 5)
            and warm.gases == cold.gases and warm.seeds == cold.seeds and warm.detectors == cold.detectors
            and warm.manifest["config_hash"] == cold.manifest["config_hash"]
            and warm.manifest["code_sha256"] == cold.manifest["code_sha256"]
            and warm.manifest["data_sha256"] == cold.manifest["data_sha256"], "The development runs are not matched")
    w = pd.DataFrame(warm.records).set_index(BATCH_KEYS)
    c = pd.DataFrame(cold.records).set_index(BATCH_KEYS)
    require(c.index.isin(w.index).all(), "Continuous and cold runs use different evaluation cells")
    delta = (w.loc[c.index, list(BA.METRICS)] - c[list(BA.METRICS)]).reset_index()
    return BM.macro(delta, metrics=BA.METRICS), BM.per_gas(delta, metrics=BA.METRICS)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--cold-dev-run", type=Path)
    args = p.parse_args(argv)
    if args.verify_only and (args.out or args.cold_dev_run):
        p.error("--verify-only does not write analysis")
    run = Archive(args.run)
    if args.verify_only:
        for _ in run.cells():
            pass
        run.points()
        print(f"Verified run {run.root} | {run.manifest['config_hash']} | {len(run.records)} detector-batch cells")
        return
    if not args.out or args.out.exists() or args.out.resolve().is_relative_to(run.root):
        p.error("Use a new output directory outside the source run")
    draws = BA.bootstrap(run.cells(), run.gases, run.batches, len(run.seeds), len(run.detectors))
    points = run.points()
    contrasts, decisions = BA.inference(run.detectors, points, draws, run.locked)
    interval = BA.detector_intervals(run.detectors, points, draws)
    continuous = None
    if args.cold_dev_run:
        cold = Archive(args.cold_dev_run)
        for _ in cold.cells():
            pass
        cold.points()
        continuous = compare_development(run, cold)
    args.out.mkdir(parents=True)
    contrasts.to_csv(args.out / "contrasts.csv", index=False)
    interval.to_csv(args.out / "detectors.csv", index=False)
    if continuous is not None:
        for table, name in zip(continuous, ("continuous_vs_cold.csv", "continuous_vs_cold_by_gas.csv")):
            table.to_csv(args.out / name, index=False)
    summary = {**decisions, "replicates": BA.REPLICATES, "bootstrap_seed": BA.BOOTSTRAP_SEED,
               "source_tag": run.root.name, "source_manifest_sha256": fingerprint(run.root / "manifest.json"),
               "config_hash": run.manifest["config_hash"], "analysis_sha256": analysis_sha256(),
               "prior_v1_exposure": run.manifest["prior_v1_exposure"]}
    if continuous is not None:
        summary["cold_dev_manifest_sha256"] = fingerprint(cold.root / "manifest.json")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "COMPLETE").write_text(summary["source_manifest_sha256"] + "\n", encoding="utf-8")
    print(f"Verified and analyzed {run.root.name}: {len(run.records)} detector-batch cells")


if __name__ == "__main__":
    main()
