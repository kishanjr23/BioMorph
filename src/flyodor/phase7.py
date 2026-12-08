"""Phase 7 development-only model selection for the Phase 6 benchmark."""
from __future__ import annotations

import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import bench_registry as BR
from . import config as C
from .adaptive_runner import DEV_BATCHES, run_batch_causal
from .bench_metrics import threshold_dependent
from .data import feature_matrix
from .protocol import make_split
from .registry import FLY_FULL, SPECS as V1_SPECS
from .registry_v2 import GRID_M1

BUDGET = 72
SEEDS = (0,)
Q_ACCEPT = (0.8, 0.5)
BUFFER = (500, 100, 250, 1000)
LAM = (0.2, 0.05, 0.1, 0.5)
FLOOR = (0.0, 0.01, 0.05)
DELTA_A = (0.8, 0.5, 0.95)
EPS_A = (0.01, 0.0, 0.05)
N_CAP = (5, 1, 3, 10, 20)
FLY_KEY = BR.FLY_ADAPTIVE_KEY
ENCODERS = tuple({k: v for k, v in p.items() if k != "beta"} for p in V1_SPECS[FLY_FULL].grid if p["beta"] == 0)
BASELINES = {
    "kNN (Euclidean)": "knn_euclidean",
    "kNN (cosine)": "knn_cosine",
    "One-Class SVM": "ocsvm",
    "Isolation Forest": "iforest",
}
ADAPTIVE = {
    "akNN-E [gated]": "kNN (Euclidean)",
    "akNN-cos [gated]": "kNN (cosine)",
    "aOCSVM [gated]": "One-Class SVM",
}


def setting(model=None, online=None, q_accept=None):
    result = {"model": model or {}}
    if online is not None:
        result["online"] = online
    if q_accept is not None:
        result["q_accept"] = q_accept
    return result


def fixed_grids():
    grids = {key: [setting()] for key in ("Mahalanobis", "Random (sanity)")}
    for name, key in BASELINES.items():
        grids[name] = [setting({key: p}) for p in V1_SPECS[name].grid]
    grids["Fly binary (A0)"] = [setting({"encoder": e, "fly": {"delta": 0.0}}) for e in ENCODERS]
    grids["Fly graded (A1)"] = [setting({"encoder": e, "fly": d}) for e, d in product(ENCODERS, GRID_M1)]
    grids["KC-NN"] = [setting({"encoder": e}) for e in ENCODERS]
    for name, static in ADAPTIVE.items():
        grids[name] = [setting(p["model"], {"buffer": b}, q)
                       for p, b, q in product(grids[static], BUFFER, Q_ACCEPT)]
    grids["aKC-NN [gated]"] = [setting({"encoder": e}, {"buffer": b}, q)
                              for e, b, q in product(ENCODERS, BUFFER, Q_ACCEPT)]
    grids["aMahalanobis [gated]"] = [setting(online={"maha_lambda": lam}, q_accept=q)
                                   for lam, q in product(LAM, Q_ACCEPT)]
    return grids


def fly_setting(encoder, memory, delta_a=0.8, eps_a=0.01, n_cap=5, q_accept=0.8):
    return setting({"encoder": encoder, "fly": memory},
                   {"fly_online": {"delta_a": delta_a, "eps_a": eps_a, "n_cap": n_cap, "buffer_size": 500}},
                   q_accept)


def plan():
    """Machine-readable grid and objective, included in every tuning record."""
    return {
        "budget_per_detector_per_outer_gas": BUDGET,
        "seeds": list(SEEDS),
        "fit_calibration_batch": C.TRAIN_BATCH,
        "selection_batches": list(DEV_BATCHES),
        "outer_gases": C.PRIMARY_HELDOUT_GASES,
        "inner_pseudo_novel_gases": "all other primary gases; Toluene always familiar",
        "order": ["mean inner batch-macro AUROC", "mean inner batch-macro balanced accuracy", "first evaluation"],
        "paired_selection": "mean of gated and naive objective scores; A2/A5 inherit selected A3/A4 settings",
        "fixed_grids": fixed_grids(),
        "fly_stages": ["encoder", "training memory", "online and gate", "depression cap", "mixed grid sample",
                       "evaluate A2/A5 at the winning common settings"],
        "fly_mixed_search_seed": 7,
        "fly_axes": {"encoder": ENCODERS, "delta": [p["delta"] for p in GRID_M1], "w_min": FLOOR,
                     "delta_a": DELTA_A, "eps_a": EPS_A, "n_cap": N_CAP, "q_accept": Q_ACCEPT},
    }


def outer_data(df: pd.DataFrame, outer: int):
    """Remove outer-gas records before forming any split or standardizing any feature."""
    allowed = (C.TRAIN_BATCH, *DEV_BATCHES)
    if outer not in C.PRIMARY_HELDOUT_GASES or not df["batch"].isin(allowed).all():
        raise ValueError("Phase 7 expects a primary outer gas and batches 1-5 only")
    data = df.loc[df["gas_id"] != outer].reset_index(drop=True)
    folds = [make_split(data, inner, seed)
             for inner, seed in product(C.PRIMARY_HELDOUT_GASES, SEEDS) if inner != outer]
    for split in folds:
        test = data.iloc[split.test_idx]
        if any(test.loc[test["batch"] == b, "gas_id"].eq(split.heldout_gas).nunique() != 2 for b in DEV_BATCHES):
            raise ValueError(f"Missing development classes for outer {outer}, inner {split.heldout_gas}")
    return data, feature_matrix(data), folds


def score_member(spec, params, df, X, folds):
    factory, policy = BR.candidate_setting(spec, params, BR.SHARED_DEFAULTS)
    gas = df["gas_id"].to_numpy()
    detail = []
    for split in folds:
        identity = {"inner_gas": split.heldout_gas, "seed": split.seed}
        try:
            run = run_batch_causal(spec.name, factory, df, X, split, policy, track_costs=False)
            for batch, records in run.samples.groupby("batch", sort=False):
                labels = gas[records["row"].to_numpy()] == split.heldout_gas
                detail.append({**identity, "batch": int(batch),
                               "auroc": float(roc_auc_score(labels, records["score"])),
                               "balanced_accuracy": threshold_dependent(records["pred_novel"], labels)["balanced_accuracy"]})
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            detail.append({**identity, "error": f"{type(exc).__name__}: {exc}"})
    return detail


def score_candidate(members, params, df, X, folds, cache):
    detail = {}
    for spec in members:
        effective = params
        if spec.group == "adaptive-naive" and "q_accept" in params:
            # q_accept is ignored by the ungated rules, including trust and recalibration.
            effective = {k: v for k, v in params.items() if k != "q_accept"}
        key = spec.name, json.dumps(effective, sort_keys=True)
        if key not in cache:
            cache[key] = score_member(spec, params, df, X, folds)
        detail[spec.name] = cache[key]
    rows = [r for values in detail.values() for r in values]
    valid = len(rows) == len(members) * len(folds) * len(DEV_BATCHES) and not any("error" in r for r in rows)
    objective = None
    if valid:
        objective = {m: float(np.mean([r[m] for r in rows])) for m in ("auroc", "balanced_accuracy")}
    return detail, objective


def best(records):
    valid = [r for r in records if r["objective"] is not None]
    if not valid:
        raise ValueError("All candidates in the selection stage failed")
    return max(valid, key=lambda r: (r["objective"]["auroc"], r["objective"]["balanced_accuracy"], -r["id"]))


def tune_group(key, members, df, X, folds):
    """Evaluate a complete small grid or the predeclared staged fly search."""
    active = [s for s in members if s.name.startswith(("Fly A3 ", "Fly A4 "))] if key == FLY_KEY else members
    records, seen, cache = [], set(), {}

    def evaluate(stage, settings):
        for params in settings:
            digest = json.dumps(params, sort_keys=True)
            if digest in seen:
                continue
            if len(records) == BUDGET:
                break
            seen.add(digest)
            detail, objective = score_candidate(active, params, df, X, folds, cache)
            records.append({"id": len(records), "stage": stage, "settings": params,
                            "objective": objective, "scores": detail})

    if key == FLY_KEY:
        initial = {"delta": 0.5, "w_min": 0.0}
        memory = [{**d, "w_min": w} for d, w in product(GRID_M1, FLOOR)]
        evaluate("encoder", (fly_setting(e, initial) for e in ENCODERS))
        enc = best(records)["settings"]["model"]["encoder"]
        evaluate("training_memory", (fly_setting(enc, m) for m in memory))
        train = best(records)["settings"]["model"]["fly"]
        evaluate("online_gate", (fly_setting(enc, train, d, e, 5, q)
                                 for d, e, q in product(DELTA_A, EPS_A, Q_ACCEPT)))
        online_winner = best(records)["settings"]
        online = online_winner["online"]["fly_online"]
        evaluate("depression_cap", (fly_setting(enc, train, online["delta_a"], online["eps_a"], n,
                                               online_winner["q_accept"]) for n in N_CAP))
        full = list(product(ENCODERS, memory, DELTA_A, EPS_A, N_CAP, Q_ACCEPT))
        order = np.random.default_rng(7).permutation(len(full))
        evaluate("mixed", (fly_setting(*full[i]) for i in order))
        if len(records) != BUDGET:
            raise ValueError("Fly search did not fill its predeclared budget")
    else:
        settings = fixed_grids()[key]
        if len(settings) > BUDGET:
            raise ValueError(f"{key} exceeds the budget for an exhaustive search")
        evaluate("exhaustive", settings)
        if len(records) != len(settings):
            raise ValueError(f"Duplicate configurations in {key}")
    winner = best(records)
    ablations = [s for s in members if s not in active]
    if ablations:
        detail, objective = score_candidate(ablations, winner["settings"], df, X, folds, cache)
        winner["scores"].update(detail)
        if objective is None:
            raise ValueError("The matched A2/A5 settings failed development evaluation")
    counts = {s.name: sum(s.name in r["scores"] for r in records) for s in members}
    return {"detectors": [s.name for s in members], "selected_id": winner["id"],
            "counts": counts, "candidates": records}

