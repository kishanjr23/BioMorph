"""Phase 4b: evaluate memories M0-M3 and frozen/adaptive baselines (5 held-out gases x 20 seeds).

Writes ONLY to results/v2/ (v1 results are never touched):
  tuning_v2.json     Batch-1-only tuning of M1 (delta) and M2 (delta, eps)
  metrics_v2.csv     one row per detector x gas x seed x batch (same format as v1)
  monitors_v2.csv    per test batch: gated count, evaluation-only held-out share in the gate, memory state
  scores_v2.npz      per-sample test scores + thresholds (for the paired bootstrap; large, regenerable)
  run_info_v2.json   settings, consistency check against v1, versions, runtime
"""
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from flyodor import config as C  # noqa: E402
from flyodor.data import feature_matrix, load_all  # noqa: E402
from flyodor.metrics import evaluate  # noqa: E402
from flyodor.protocol import make_split  # noqa: E402
from flyodor.protocol_v2 import run_prequential  # noqa: E402
from flyodor import registry_v2 as R  # noqa: E402

OUT = C.RESULTS_DIR / "v2"


def main() -> None:
    raise SystemExit("run_v2.py (Phase 4b) is SUPERSEDED and disabled: it evaluated batches 2-10, and batches "
                     "6-10 are now locked. Use scripts/run_benchmark_v2.py (docs/BENCHMARK_PROTOCOL_V2.md).")
    assert OUT.parent == C.RESULTS_DIR and OUT.name == "v2"
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    df = load_all()
    X = feature_matrix(df)
    v1 = R.v1_params()

    tuned = R.tune_memories(df, X, v1)
    (OUT / "tuning_v2.json").write_text(json.dumps({C.GAS_NAMES[g]: v for g, v in tuned.items()}, indent=1))
    for g in C.PRIMARY_HELDOUT_GASES:
        print(f"tuned {C.GAS_NAMES[g]:<13} M1={tuned[g]['M1']['chosen']} M2={tuned[g]['M2']['chosen']}", flush=True)

    frames, mons, scores, thr = [], [], {}, {}
    for g in C.PRIMARY_HELDOUT_GASES:
        specs = R.eval_specs(g, v1, tuned)
        for seed in range(C.N_SEEDS):
            split = make_split(df, g, seed)
            for sp in specs:
                r = run_prequential(sp.name, sp.build, df, X, split, q_gate=sp.q_gate)
                out = evaluate(r)
                out["group"], out["adaptive"] = sp.group, sp.adaptive
                frames.append(out)
                for m in r.monitors:
                    mons.append({"detector": sp.name, "heldout_gas": g, "seed": seed, **m})
                scores[(sp.name, g, seed)] = r.test_scores
                thr[(sp.name, g, seed)] = r.threshold
        print(f"evaluated held-out {C.GAS_NAMES[g]:<13} ({time.time() - t0:.0f}s)", flush=True)

    res = pd.concat(frames, ignore_index=True)
    res["heldout_name"] = res["heldout_gas"].map(C.GAS_NAMES)
    res.to_csv(OUT / "metrics_v2.csv", index=False)
    pd.DataFrame(mons).to_csv(OUT / "monitors_v2.csv", index=False)
    np.savez_compressed(OUT / "scores_v2.npz", scores=np.array(scores, dtype=object),
                        thr=np.array(thr, dtype=object))

    # consistency: M0 and the frozen conventional baselines must reproduce v1 exactly
    v1m = pd.read_csv(C.RESULTS_DIR / "benchmark_metrics.csv", dtype={"batch": str})
    pairs = [("M0 binary", "Fly model (full)")] + [(n, n) for n in R.V1_FROZEN]
    worst = {}
    for new, old in pairs:
        a = res[res.detector == new].set_index(["heldout_gas", "seed", "batch"])["auroc"]
        b = v1m[v1m.detector == old].set_index(["heldout_gas", "seed", "batch"])["auroc"]
        worst[new] = float((a - b.reindex(a.index)).abs().max())
    print("consistency with v1 (max |AUROC diff|):", worst, flush=True)

    (OUT / "run_info_v2.json").write_text(json.dumps({
        "seeds": list(range(C.N_SEEDS)), "heldout_gases": C.PRIMARY_HELDOUT_GASES,
        "target_fpr": C.TARGET_FPR, "q_gate": R.Q_GATE, "online_m3": R.ONLINE,
        "adaptive_baselines": {"aKNN_max_added": 2000, "aMahalanobis_lam": 0.2,
                               "aOCSVM_window": "size of Batch-1 fit set"},
        "grids": {"M1": R.GRID_M1, "M2": R.GRID_M2},
        "consistency_with_v1_max_abs_auroc_diff": worst,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "sklearn": sklearn.__version__, "runtime_s": round(time.time() - t0)}, indent=1))

    later = res[res["batch"].isin([str(b) for b in C.TEST_BATCHES])]
    macro = later.groupby(["detector", "heldout_name", "seed"])[["auroc", "fpr_familiar", "detection_rate"]].mean()
    summ = macro.groupby("detector").mean().sort_values("auroc", ascending=False).round(3)
    print("\n=== Batches 2-10, macro over batches, mean over 5 gases x 20 seeds ===")
    print(summ.to_string())
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
