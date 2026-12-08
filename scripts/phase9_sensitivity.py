"""Development-only Phase 9 buffer and update-budget sensitivity."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from run_benchmark_v2 import FROZEN, ROOT, data_sha256, fingerprint, git_commit, split_digest
from flyodor import bench_metrics as BM
from flyodor import bench_registry as BR
from flyodor import benchmark_analysis as BA
from flyodor import config as C
from flyodor.adaptive_runner import DEV_BATCHES, run_batch_causal
from flyodor.baselines_v2 import AdaptiveKNN, AdaptiveMahalanobis, AdaptiveOCSVM
from flyodor.data import feature_matrix, load_batch
from flyodor.flymodel_v2 import FlyDetectorV2
from flyodor.kcnn import AdaptiveKCNearestNeighbour
from flyodor.protocol import make_split

INPUT_BATCHES = (C.TRAIN_BATCH, *DEV_BATCHES)
SEEDS = (0, 1)
CAPS = (0, 100, 250, 500, 1000, 2000)
ACCEPT_FRAC = 0.10
BUFFER_MODELS = {"akNN-E", "akNN-cos", "aOCSVM", "aKC-NN"}
DEFAULT_OUTPUT = ROOT / "results/v2_dev/phase9_sensitivity"


def cases(specs):
    for spec in specs:
        if spec.group.startswith("adaptive") or spec.name in (BA.A0, BA.A1):
            yield "frozen", spec, -1
        if spec.name.split(" [")[0] in BUFFER_MODELS or spec.name == BA.A5:
            for size in CAPS:
                yield "buffer", spec, size
        if spec.group == "adaptive-gated":
            yield "capped_gate", spec, -1
            yield "equal_quota", spec, -1


def variant(spec, cfg, gas, arm, size):
    settings = deepcopy(cfg["gases"][C.GAS_NAMES[gas]]["detectors"][BR.tuning_key(spec)])
    if arm == "buffer":
        if spec.name == BA.A5:
            settings["online"]["fly_online"]["buffer_size"] = size
        else:
            settings["online"]["buffer"] = size
    shared = {**BR.SHARED_DEFAULTS, **cfg["shared"]}
    factory, policy = BR.candidate_setting(spec, settings, shared)
    if arm in ("capped_gate", "equal_quota"):
        policy = replace(policy, max_accept_frac=ACCEPT_FRAC, gated=arm == "capped_gate")
    return factory, policy


def logical_storage(det):
    """Compact detector payload required to score and update, measured after the final batch."""
    model = reference = online = 0
    width = 0
    capacity = None
    if isinstance(det, FlyDetectorV2):
        mem = det.memory_
        n = len(mem.w_)
        model = n * det.conn + n * 8             # one byte per input index, one float64 weight per cell
        if mem.recovery_mode == "inactivity":
            model += n * 8
        if mem.use_trusted:
            width, capacity = (n + 7) // 8, mem.buffer_size
            reference = len(mem.core_) * width if mem.trusted_core else 0
            online = len(mem.buffer_) * width
    elif isinstance(det, AdaptiveKCNearestNeighbour):
        n = det.det.n_kc
        model = n * det.det.conn
        width, capacity = (n + 7) // 8, det.max_added
        reference, online = len(det.base_) * width, len(det.added_) * width
    elif isinstance(det, (AdaptiveKNN, AdaptiveOCSVM)):
        width = det.base_.shape[1] * 8
        reference, online = len(det.base_) * width, len(det.added_) * width
        if isinstance(det, AdaptiveOCSVM):
            capacity = det.window_
            # Reference vectors appear once. Each support vector needs an index and a coefficient.
            model = len(det.model_.support_) * (4 + 8) + 8
        else:
            capacity = det.max_added
    elif isinstance(det, AdaptiveMahalanobis):
        n = det.precision_.shape[0]
        model = (det.means_.size + n * (n + 1) // 2) * 8
    else:
        raise TypeError(f"No logical storage definition for {type(det).__name__}")
    return {"logical_bytes": model + reference + online, "logical_model_bytes": model,
            "logical_base_reference_bytes": reference, "logical_online_bytes": online,
            "capacity_samples": capacity, "capacity_online_bytes": None if capacity is None else capacity * width,
            "online_capacity_fill": online / (capacity * width) if capacity else None}


def evaluate(gas, cfg):
    data = pd.concat([load_batch(b) for b in INPUT_BATCHES], ignore_index=True)
    X, labels = feature_matrix(data), data["gas_id"].to_numpy()
    folds = {seed: make_split(data, gas, seed) for seed in SEEDS}
    metrics, costs, histograms = [], [], []
    for arm, spec, size in cases(BR.specs(cfg["shared"])):
        for seed in SEEDS:
            factory, policy = variant(spec, cfg, gas, arm, size)
            det = factory(seed)
            run = run_batch_causal(spec.name, lambda _: det, data, X, folds[seed], policy)
            novel = labels[run.samples["row"].to_numpy()] == gas
            identity = {"arm": arm, "override_capacity": size}
            batch = BM.evaluate_run(run, novel)
            batch = batch[batch["batch"] != "pooled"].assign(**identity)
            batch["accept_fraction"] = batch["n_accepted"] / batch["n"]
            if arm in ("capped_gate", "equal_quota"):
                budget = np.floor(batch["n"] * ACCEPT_FRAC)
                if not (batch["n_accepted"] <= budget).all():
                    raise ValueError("Acceptance exceeded the declared per-batch budget")
                if arm == "equal_quota" and not batch["n_accepted"].eq(budget).all():
                    raise ValueError("The equal-quota condition did not match admission counts")
            metrics.append(batch)
            costs.append({**identity, **BM.run_costs(run), **logical_storage(det)})
            for u in run.updates:
                if "w_hist" in u:
                    histograms.append({**identity, "detector": spec.name, "heldout_gas": gas, "seed": seed,
                                       "batch": u["batch"], **{f"bin_{i}": v for i, v in enumerate(u["w_hist"])}})
    print(f"Completed development sensitivity for {C.GAS_NAMES[gas]}", flush=True)
    splits = [{"heldout_gas": gas, "seed": s, "split_sha": split_digest(fold)} for s, fold in folds.items()]
    return pd.concat(metrics, ignore_index=True), costs, histograms, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ROOT / "results/v2_locked"):
        parser.error("Use a development output directory")
    cfg = json.loads((ROOT / FROZEN).read_text(encoding="utf-8"))
    digest = BR.config_hash(cfg)
    if digest != (ROOT / FROZEN.parent / "COMPLETE").read_text().strip():
        raise ValueError("Frozen settings differ from the Phase 7 receipt")
    out.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        groups = list(pool.map(evaluate, C.PRIMARY_HELDOUT_GASES, [cfg] * len(C.PRIMARY_HELDOUT_GASES)))
    scores = pd.concat([g[0] for g in groups], ignore_index=True)
    costs, hist, splits = (pd.DataFrame([r for g in groups for r in g[i]]) for i in (1, 2, 3))
    keys = ["detector", "arm", "override_capacity"]
    macro = BM.macro(scores, metrics=[*BA.METRICS, "accept_fraction", "contamination"], by=keys)
    mean_cost = costs.drop(columns=["seed", "heldout_gas"]).groupby(keys).mean().reset_index()
    files = {"per_batch.csv": scores, "costs.csv": costs, "weight_histograms.csv": hist,
             "splits.csv": splits, "macro.csv": macro.merge(mean_cost, on=keys, validate="one_to_one")}
    for name, table in files.items():
        table.to_csv(out / name, index=False)
    manifest = {"split": "development", "batches": INPUT_BATCHES, "seeds": SEEDS, "gases": C.PRIMARY_HELDOUT_GASES,
                "config_hash": digest, "git_commit": git_commit(), "development_data_sha256": data_sha256(INPUT_BATCHES),
                "runner_sha256": fingerprint(Path(__file__).resolve()), "caps": CAPS, "accept_fraction": ACCEPT_FRAC,
                "artifacts_sha256": {name: fingerprint(out / name) for name in files}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "COMPLETE").write_text(fingerprint(out / "manifest.json") + "\n", encoding="utf-8")
    print(f"Wrote {len(scores)} development detector-batch records to {out}")


if __name__ == "__main__":
    main()
