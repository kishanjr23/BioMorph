"""Run or validate the Phase 7 development search. Only data files for batches 1-5 are opened."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from platform import python_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import sklearn

from flyodor import bench_registry as BR
from flyodor import config as C
from flyodor import phase7 as P
from flyodor.adaptive_runner import DEV_BATCHES
from flyodor.data import load_batch
from run_benchmark_v2 import git_commit, sha256_files, split_digest, uncommitted_code

OUTPUT = C.RESULTS_DIR / "v2_dev" / "phase7"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def groups():
    result = {}
    for spec in BR.specs():
        result.setdefault(BR.tuning_key(spec), []).append(spec)
    return result


def outer_run(outer, out):
    folder = out / f"gas-{outer}"
    folder.mkdir(exist_ok=True)
    data = pd.concat([load_batch(b) for b in (C.TRAIN_BATCH, *DEV_BATCHES)], ignore_index=True)
    frame, features, folds = P.outer_data(data, outer)
    split_records = []
    for split in folds:
        split_records.append({"outer_gas": outer, "inner_gas": split.heldout_gas, "seed": split.seed,
                              "sha": split_digest(split), "fit_n": len(split.fit_idx),
                              "calibration_n": len(split.calib_idx),
                              "validation_counts": frame.iloc[split.test_idx]["batch"]
                              .value_counts().sort_index().to_dict()})
    write_json(folder / "splits.json", split_records)
    for index, (key, members) in enumerate(groups().items()):
        path = folder / f"group-{index:02d}.json"
        if path.exists():
            continue
        record = P.tune_group(key, members, frame, features, folds)
        write_json(path, {"outer_gas": outer, "group": key, **record})
        print(f"{C.GAS_NAMES[outer]} | {key} | {len(record['candidates'])} candidates", flush=True)
    return outer


def expected_counts(key, members):
    if key == P.FLY_KEY:
        return {s.name: P.BUDGET if s.name.startswith(("Fly A3 ", "Fly A4 ")) else 1 for s in members}
    return {s.name: len(P.fixed_grids()[key]) for s in members}


def freeze(out):
    gases, failed, counts = {}, 0, {}
    for outer in C.PRIMARY_HELDOUT_GASES:
        folder = out / f"gas-{outer}"
        splits = read_json(folder / "splits.json")
        assert {(s["outer_gas"], s["inner_gas"], s["seed"]) for s in splits} == {
            (outer, inner, seed) for inner in C.PRIMARY_HELDOUT_GASES if inner != outer for seed in P.SEEDS}
        settings, gas_counts = {}, {}
        for index, (key, members) in enumerate(groups().items()):
            record = read_json(folder / f"group-{index:02d}.json")
            records = record["candidates"]
            names = [s.name for s in members]
            assert record["outer_gas"] == outer and record["group"] == key and record["detectors"] == names
            unique = {json.dumps(r["settings"], sort_keys=True) for r in records}
            expected = expected_counts(key, members)
            assert len(unique) == len(records) == max(expected.values()) <= P.BUDGET
            assert [r["id"] for r in records] == list(range(len(records)))
            actual = {name: sum(name in r["scores"] for r in records) for name in names}
            assert actual == expected == record["counts"]
            assert all(r["objective"] is None or all(np.isfinite(list(r["objective"].values()))) for r in records)
            if key != P.FLY_KEY:
                assert [r["settings"] for r in records] == P.fixed_grids()[key]
            winner = P.best(records)
            assert winner["id"] == record["selected_id"]
            assert set(winner["scores"]) == set(names)
            cells = {(inner, seed, b) for inner in C.PRIMARY_HELDOUT_GASES if inner != outer
                     for seed in P.SEEDS for b in DEV_BATCHES}
            for scores in winner["scores"].values():
                assert len(scores) == len(cells)
                assert {(r["inner_gas"], r["seed"], r["batch"]) for r in scores} == cells
                assert all(0 <= r["auroc"] <= 1 and 0 <= r["balanced_accuracy"] <= 1 for r in scores)
            settings[key] = winner["settings"]
            gas_counts.update(actual)
            failed += sum(r["objective"] is None for r in records)
        name = C.GAS_NAMES[outer]
        counts[name] = gas_counts
        gases[name] = {"detectors": settings}
    cfg = {"status": "frozen", "schema_version": 2, "gases": gases, "shared": BR.SHARED_DEFAULTS,
           "selection": {"budget_per_detector_per_outer_gas": P.BUDGET, "counts": counts,
                         "seeds": list(P.SEEDS), "batches": list(DEV_BATCHES), "failed_candidates": failed,
                         "paired_selection": "joint objective; A2/A5 share A3/A4 settings"}}
    for outer in C.PRIMARY_HELDOUT_GASES:
        for spec in BR.specs(cfg["shared"]):
            factory, policy = BR.configured(spec, cfg, outer)
            factory(P.SEEDS[0])
            if spec.pair:
                pair = next(other for other in BR.specs(cfg["shared"]) if other.name == spec.pair)
                assert BR.tuning_key(spec) == BR.tuning_key(pair)
                assert policy.gated != BR.configured(pair, cfg, outer)[1].gated
    return cfg


def provenance():
    plan = json.loads(json.dumps(P.plan()))
    source = list((ROOT / "src" / "flyodor").glob("*.py"))
    source += [Path(__file__).resolve(), ROOT / "scripts" / "run_benchmark_v2.py"]
    files = [C.RAW_DIR / f"batch{b}.dat" for b in (C.TRAIN_BATCH, *DEV_BATCHES)]
    return {"plan": plan, "code_sha256": sha256_files(source), "development_data_sha256": sha256_files(files),
            "python": python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    lock = out / "manifest.json"
    current = provenance()
    if lock.exists():
        existing = read_json(lock)
        if any(existing[key] != val for key, val in current.items()):
            raise SystemExit("This output was created with a different plan, source, data, or runtime")
    elif args.validate_only:
        raise SystemExit("No tuning manifest found")
    else:
        out.mkdir(parents=True, exist_ok=True)
        write_json(lock, {**current, "git_commit": git_commit(), "uncommitted_code": uncommitted_code()})
    if not args.validate_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(outer_run, outer, out) for outer in C.PRIMARY_HELDOUT_GASES]
            for job in as_completed(pending):
                print(f"Completed outer gas {C.GAS_NAMES[job.result()]}", flush=True)
    cfg = freeze(out)
    digest = BR.config_hash(cfg)
    frozen = out / "frozen_config.json"
    marker = out / "COMPLETE"
    if frozen.exists() or args.validate_only:
        if read_json(frozen) != cfg:
            raise SystemExit("Frozen configuration differs from audited winners")
    else:
        write_json(frozen, cfg)
    if args.validate_only:
        if marker.read_text(encoding="utf-8").strip() != digest:
            raise SystemExit("Frozen configuration hash does not match COMPLETE")
    else:
        marker.write_text(digest + "\n", encoding="utf-8")
    print(f"Frozen configuration: {frozen}\nHash: {digest}", flush=True)


if __name__ == "__main__":
    main()
