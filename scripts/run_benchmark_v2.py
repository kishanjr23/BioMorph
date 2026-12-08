"""Phase 6 benchmark driver (docs/BENCHMARK_PROTOCOL_V2.md).

  python scripts/run_benchmark_v2.py --split dev [--gases 1 2] [--seeds 2] [--detectors "KC-NN" ...]
  python scripts/run_benchmark_v2.py --split locked --config <frozen.json> --locked-approval <config hash>

dev     Batches 2-5, writes results/v2_dev/phase6_benchmark/<tag>/   (development / model selection)
locked  Batches 6-10, writes results/v2_locked/<tag>/. Refused unless the config file has
        status "frozen" AND --locked-approval equals its hash (the user approves one specific frozen config)
        AND the source code is committed (no uncommitted changes under src/, scripts/, tests/), so the
        manifest's git commit identifies the code exactly. --out-root is refused for locked runs.

The manifest records: git commit, dirty-tree flag, SHA-256 of the code (src/flyodor/*.py + this script) and
of the raw data files, config hash, seeds, gases, batches, command line and library versions. A file
COMPLETE is written last; a directory without it is an interrupted run.

Every detector sees the SAME split per (held-out gas, seed). Labels are read only after each run, to
evaluate. An existing output directory is never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from flyodor import bench_metrics as BM  # noqa: E402
from flyodor import bench_registry as BR  # noqa: E402
from flyodor import config as C  # noqa: E402
from flyodor.adaptive_runner import DEV_BATCHES, LOCKED_BATCHES, run_batch_causal  # noqa: E402
from flyodor.data import feature_matrix, load_all, load_batch  # noqa: E402
from flyodor.protocol import make_split  # noqa: E402


def split_digest(s) -> str:
    h = hashlib.sha256()
    for a in (s.fit_idx, s.calib_idx, s.test_idx):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


CODE_PATHS = ("src", "scripts", "tests")


def uncommitted_code(root: Path = ROOT) -> list[str]:
    """Tracked-but-modified or untracked .py files under src/, scripts/, tests/ (bytecode caches ignored)."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS],
                                      cwd=root, text=True)
    except Exception:
        return ["<git unavailable>"]
    files = [ln[3:].strip() for ln in out.splitlines()]
    return [f for f in files if f.endswith(".py") and "__pycache__" not in f]


def sha256_files(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda q: str(q)):
        h.update(str(Path(p).relative_to(ROOT)).replace("\\", "/").encode())
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def code_sha256() -> str:
    return sha256_files(list((ROOT / "src" / "flyodor").glob("*.py")) + [Path(__file__).resolve()])


FROZEN = Path("results/v2_dev/phase7/frozen_config.json")
RUN_FILES = ("config.json", "per_batch.csv", "costs.csv", "updates.csv", "splits.csv", "samples.npz",
             "macro.csv", "per_gas.csv", "per_batch_mean.csv", "costs_mean.csv")


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def data_sha256(batches=range(1, C.N_BATCHES + 1)) -> str:
    return sha256_files([C.RAW_DIR / f"batch{b}.dat" for b in batches])


def analysis_sha256() -> str:
    return sha256_files([ROOT / "src/flyodor/benchmark_analysis.py", ROOT / "src/flyodor/stats.py",
                         ROOT / "scripts/analyze_benchmark_v2.py"])


def verify_locked_spec(args, cfg, h):
    if (args.gases != list(C.PRIMARY_HELDOUT_GASES) or args.seeds != C.N_SEEDS
            or args.detectors or getattr(args, "dev_start_batch", None) is not None):
        raise SystemExit("Locked evaluation requires all 23 detectors, five gases, and 20 seeds")
    try:
        committed = json.loads(subprocess.check_output(["git", "show", f"HEAD:{FROZEN.as_posix()}"], cwd=ROOT))
        receipt = subprocess.check_output(["git", "show", f"HEAD:{(FROZEN.parent / 'COMPLETE').as_posix()}"],
                                          cwd=ROOT, text=True).strip()
    except (subprocess.CalledProcessError, OSError, ValueError):
        raise SystemExit("Could not verify the committed Phase 7 configuration and hash") from None
    if cfg != committed or h != receipt or cfg.get("schema_version") != 2:
        raise SystemExit("Locked evaluation requires the Phase 7 configuration and hash committed in this checkout")


def reserve_locked(base, tag, h):
    base.mkdir(parents=True, exist_ok=True)
    if any(p.is_dir() for p in base.iterdir()):
        raise SystemExit("A locked evaluation directory already exists")
    try:
        with (base / "ATTEMPT.json").open("x", encoding="utf-8") as stream:
            json.dump({"tag": tag, "config_hash": h, "git_commit": git_commit()}, stream)
    except FileExistsError:
        raise SystemExit("The locked evaluation attempt was already reserved") from None


def resolve(args):
    if args.config:
        cfg = json.loads(Path(args.config).read_text())
    else:
        cfg = BR.provisional_config()
    h = BR.config_hash(cfg)
    if args.split == "locked":
        if cfg.get("status") != "frozen":
            raise SystemExit("locked evaluation needs a FROZEN configuration file (status: frozen)")
        if args.locked_approval != h:
            raise SystemExit(f"locked evaluation needs --locked-approval {h} (hash of the approved frozen config)")
        if getattr(args, "out_root", None):
            raise SystemExit("--out-root is not allowed for locked runs (output must go to results/v2_locked)")
        return cfg, h, LOCKED_BATCHES, ROOT / "results" / "v2_locked", True
    start = getattr(args, "dev_start_batch", None) or DEV_BATCHES[0]
    return cfg, h, tuple(b for b in DEV_BATCHES if b >= start), ROOT / "results" / "v2_dev" / "phase6_benchmark", False


def run(args) -> Path:
    cfg, h, batches, base, allow_locked = resolve(args)
    dirty = uncommitted_code()
    if allow_locked and dirty:
        raise SystemExit(f"locked evaluation needs committed code; uncommitted: {dirty[:5]}")
    if getattr(args, "out_root", None):                     # dev/tests only (refused for locked in resolve)
        base = Path(args.out_root)
    tag = args.tag or time.strftime("%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", tag) or tag.endswith("."):
        raise SystemExit("The run tag must be a single directory name")
    registry = BR.specs(cfg.get("shared"))
    valid_names = {s.name for s in registry}
    if (not args.gases or set(args.gases) - set(C.PRIMARY_HELDOUT_GASES)
            or len(set(args.gases)) != len(args.gases) or args.seeds < 1):
        raise SystemExit("Use distinct primary gases and at least one seed")
    if args.detectors and (set(args.detectors) - valid_names or len(set(args.detectors)) != len(args.detectors)):
        raise SystemExit("Use distinct names from the benchmark registry")
    if allow_locked:
        verify_locked_spec(args, cfg, h)
        reserve_locked(base, tag, h)
    out = base / tag
    if not allow_locked and out.resolve().is_relative_to(ROOT / "results" / "v2_locked"):
        raise SystemExit("Development output must stay outside the locked result root")
    if out.exists():
        raise SystemExit(f"{out} exists; previous results are never overwritten")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    specs = [s for s in registry if not args.detectors or s.name in args.detectors]
    input_batches = tuple(range(1, C.N_BATCHES + 1)) if allow_locked else (C.TRAIN_BATCH, *DEV_BATCHES)
    df = load_all() if allow_locked else pd.concat([load_batch(b) for b in input_batches], ignore_index=True)
    X = feature_matrix(df)
    gas_all = df["gas_id"].to_numpy()

    per_batch, costs, updates, samples, splits = [], [], [], {}, []
    for g in args.gases:
        for seed in range(args.seeds):
            s = make_split(df, g, seed)                     # ONE split, shared by every detector
            splits.append({"heldout_gas": g, "seed": seed, "split_sha": split_digest(s)})
            for spec in specs:
                factory, policy = BR.configured(spec, cfg, g)
                r = run_batch_causal(spec.name, factory, df, X, s, policy,
                                     batches=batches, allow_locked=allow_locked)
                rows = r.samples["row"].to_numpy()
                novel = (gas_all[rows] == g).astype(int)    # labels: AFTER the run, evaluation only
                per_batch.append(BM.evaluate_run(r, novel, gas_all[rows]).assign(group=spec.group))
                costs.append({**BM.run_costs(r), "group": spec.group})
                for u in r.updates:
                    updates.append({"detector": spec.name, "heldout_gas": g, "seed": seed,
                                    **{k: v for k, v in u.items() if not isinstance(v, (list, dict))}})
                key = f"{spec.name}|{g}|{seed}"
                samples[key + "|row"] = rows.astype(np.int32)
                samples[key + "|score"] = r.samples["score"].to_numpy(np.float64)
                samples[key + "|pred"] = r.samples["pred_novel"].to_numpy(bool)
                samples[key + "|eligible"] = r.samples["eligible"].to_numpy(bool)
                samples[key + "|accepted"] = r.samples["accepted"].to_numpy(bool)
                samples[key + "|trusted"] = r.samples["trusted"].to_numpy(bool)
                samples[key + "|tau"] = r.samples["tau_decision"].to_numpy(np.float64)
            print(f"  gas {C.GAS_NAMES[g]} seed {seed} done ({len(specs)} detectors)", flush=True)

    pb = pd.concat(per_batch, ignore_index=True)
    pb.to_csv(out / "per_batch.csv", index=False)
    pd.DataFrame(costs).to_csv(out / "costs.csv", index=False)
    pd.DataFrame(updates).to_csv(out / "updates.csv", index=False)
    pd.DataFrame(splits).to_csv(out / "splits.csv", index=False)
    np.savez_compressed(out / "samples.npz", **samples)

    mac = BM.macro(pb, by=("detector", "group"))
    mac = pd.concat([mac, mac.apply(lambda r: pd.Series(BM.flags(r)), axis=1)], axis=1)
    mac = mac.merge(BM.flags_by_level(pb), on="detector", how="left")
    mac.to_csv(out / "macro.csv", index=False)
    BM.per_gas(pb).to_csv(out / "per_gas.csv", index=False)
    BM.per_batch_mean(pb).to_csv(out / "per_batch_mean.csv", index=False)
    pd.DataFrame(costs).groupby(["detector", "group"]).mean(numeric_only=True).drop(
        columns=["heldout_gas", "seed"]).to_csv(out / "costs_mean.csv")

    manifest = {"split": args.split, "batches": list(batches), "gases": args.gases, "seeds": args.seeds,
                "detectors": [s.name for s in specs], "config_hash": h, "config_status": cfg.get("status"),
                "seed_list": list(range(args.seeds)), "argv": sys.argv,
                "adaptive_batch_order": "seeded_feature_permutation",
                "git_commit": git_commit(), "uncommitted_code": dirty, "code_sha256": code_sha256(),
                "data_sha256": data_sha256(input_batches), "input_batches": list(input_batches),
                "artifacts_sha256": {name: fingerprint(out / name) for name in RUN_FILES},
                "fit_calibration_batch": C.TRAIN_BATCH, "first_update_batch": batches[0],
                "prior_v1_exposure": allow_locked,
                "python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__,
                "started_tag": tag, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    if allow_locked:
        manifest.update({"analysis_sha256": analysis_sha256(), "approved_config_hash": args.locked_approval})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (out / "COMPLETE").write_text(manifest["finished"] + "\n")
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("dev", "locked"), default="dev")
    p.add_argument("--config")
    p.add_argument("--locked-approval")
    p.add_argument("--gases", type=int, nargs="+", default=list(C.PRIMARY_HELDOUT_GASES))
    p.add_argument("--seeds", type=int, default=C.N_SEEDS)
    p.add_argument("--detectors", nargs="+")
    p.add_argument("--dev-start-batch", type=int, choices=DEV_BATCHES, help="Start a development cold replay")
    p.add_argument("--tag")
    p.add_argument("--out-root", help=argparse.SUPPRESS)
    out = run(p.parse_args(argv))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
