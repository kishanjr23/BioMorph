"""Build or check the three recorded V2 samples used by the presentation page."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report.v2_evidence import A4, LOCKED, SNAPSHOT, checked, digest, read_json, records, validate_snapshot

DEMO_CASES = SNAPSHOT / "presentation_cases.json"
OUTCOMES = ((False, False), (True, True), (True, False))


def load_cases(manifest):
    replay = read_json(DEMO_CASES)
    checked(replay["source_manifest_sha256"] == digest(SNAPSHOT / "manifest.json")
            and replay["config_hash"] == manifest["config_hash"]
            and replay["samples_sha256"] == manifest["artifacts_sha256"]["samples.npz"]
            and replay["data_sha256"] == manifest["data_sha256"], "The replay does not match the locked evidence.")
    checked(replay["detector"] == A4 and replay["batch"] in manifest["batches"]
            and replay["seed"] in manifest["seed_list"] and replay["withheld_id"] in manifest["gases"],
            "The replay identifies a configuration outside the benchmark.")
    cases = replay["cases"]
    checked(tuple((r["actual_unfamiliar"], r["predicted_unfamiliar"]) for r in cases) == OUTCOMES
            and len({r["row_id"] for r in cases}) == len(OUTCOMES)
            and len({r["threshold"] for r in cases}) == 1,
            "The three presentation cases must use distinct rows and the same threshold.")
    for case in cases:
        checked(all(math.isfinite(case[k]) and 0 <= case[k] <= 1 for k in ("score", "threshold"))
                and (case["score"] > case["threshold"]) == case["predicted_unfamiliar"]
                and (case["gas_id"] == replay["withheld_id"]) == case["actual_unfamiliar"],
                "A presentation case disagrees with the recorded decision rule.")
    return replay


def build_cases():
    # Raw data and archive are used only by the maintainer command.
    import numpy as np

    from scripts.run_benchmark_v2 import data_sha256, split_digest
    from flyodor.config import GAS_NAMES
    from flyodor.data import load_all
    from flyodor.protocol import make_split

    manifest, _ = validate_snapshot(SNAPSHOT)
    source = LOCKED / "samples.npz"
    withheld, seed, batch = 3, 0, 7
    checked(digest(source) == manifest["artifacts_sha256"]["samples.npz"]
            and data_sha256(manifest["input_batches"]) == manifest["data_sha256"],
            "The archive or input data differ from the locked run.")
    data = load_all()
    split = make_split(data, withheld, seed)
    receipt = next(s for s in records(SNAPSHOT / "splits.csv")
                   if int(s["heldout_gas"]) == withheld and int(s["seed"]) == seed)
    checked(split_digest(split) == receipt["split_sha"], "The example split does not match the locked run.")
    with np.load(source, allow_pickle=False) as archive:
        prefix = f"{A4}|{withheld}|{seed}|"
        rows, pred, scores, threshold = (archive[prefix + key] for key in ("row", "pred", "score", "tau"))
    checked(np.array_equal(rows, np.flatnonzero(data["batch"].isin(manifest["batches"])))
            and np.array_equal(pred, scores > threshold), "The stored sample rows or predictions differ.")
    scored = data.iloc[rows]
    novel = scored["gas_id"].to_numpy() == withheld
    in_batch = scored["batch"].to_numpy() == batch
    cases = []
    for actual, predicted in OUTCOMES:
        candidates = np.flatnonzero(in_batch & (novel == actual) & (pred == predicted))
        checked(candidates.size > 0, "An example outcome is missing.")
        # Select a typical distance from the threshold for each outcome, breaking ties by locked row ID.
        distance = abs(scores[candidates] - threshold[candidates])
        index = candidates[int(np.argmin(abs(distance - np.median(distance))))]
        row_id = int(rows[index])
        row = data.iloc[row_id]
        cases.append({"row_id": row_id, "row_in_batch": int(row["row_in_batch"]), "gas_id": int(row["gas_id"]),
                      "gas": GAS_NAMES[int(row["gas_id"])], "score": float(scores[index]),
                      "threshold": float(threshold[index]), "actual_unfamiliar": actual,
                      "predicted_unfamiliar": bool(pred[index])})
    return {"source_manifest_sha256": digest(SNAPSHOT / "manifest.json"), "config_hash": manifest["config_hash"],
            "samples_sha256": manifest["artifacts_sha256"]["samples.npz"], "data_sha256": manifest["data_sha256"],
            "detector": A4, "withheld_id": withheld, "withheld_gas": GAS_NAMES[withheld],
            "seed": seed, "batch": batch, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Confirm that the committed fixture matches the archive")
    args = parser.parse_args()
    result = build_cases()
    if args.check:
        checked(result == read_json(DEMO_CASES), "The presentation fixture should be rebuilt from the locked run.")
    else:
        DEMO_CASES.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(result['cases'])} recorded presentation cases in {DEMO_CASES}")


if __name__ == "__main__":
    main()
