"""Phase 5 diagnostics: adaptation variants A0-A5 on synthetic scenarios and on DEVELOPMENT batches 2-5.

Never touches locked batches 6-10 (the runner refuses them). Writes to results/v2_dev/phase5/:
  synthetic_samples.csv, synthetic_updates.csv      per-sample decisions / per-update memory logs
  real_dev_samples.csv, real_dev_updates.csv        same for real data (labels appended AFTER each run)
  real_dev_metrics.csv                              per variant x gas x seed x batch, incl. contamination
  figures/*.png                                     plots generated from the saved CSVs
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flyodor import config as C  # noqa: E402
from flyodor import synthetic as S  # noqa: E402
from flyodor.adaptation import VARIANTS, make_variant_memory  # noqa: E402
from flyodor.adaptive_runner import DEV_BATCHES, calibrate, evaluate_adaptation, run_batch_causal, run_stream  # noqa: E402
from flyodor.data import feature_matrix, load_all  # noqa: E402
from flyodor.flymodel_v2 import FlyDetectorV2  # noqa: E402
from flyodor.protocol import make_split  # noqa: E402

OUT = C.RESULTS_DIR / "v2_dev" / "phase5"
FIG = OUT / "figures"
NAMES = list(VARIANTS)
SHORT = {n: n.split(" ")[0] for n in NAMES}
COL = {"A0": "#9C958C", "A1": "#2F3D1C", "A2": "#C9A646", "A3": "#8C6B3F", "A4": "#B5532A", "A5": "#4F7A6B"}
SYN_PERIOD = 200                    # synthetic: recovery every 200 samples (time-based)


def flat(entry: dict) -> dict:
    e = dict(entry)
    hist = e.pop("w_hist", None)
    if hist is not None:
        e.update({f"w_bin{i}": v for i, v in enumerate(hist)})
    return e


# ------------------------------------------------------------------ synthetic
def synthetic():
    world = S.make_world(seed=1)
    scen = {
        "gradual": dict(kind="gradual", offset=1.0, novel_frac=0.1, n=2000),
        "abrupt": dict(kind="abrupt", offset=1.0, novel_frac=0.1, n=2000),
        "mixed_no_drift": dict(kind="none", offset=0.0, novel_frac=0.2, n=2000),
    }
    samples, updates = [], []
    for sname, sc in scen.items():
        X, cls, t = S.stream(world, sc["n"], np.random.default_rng(5), novel_frac=sc["novel_frac"],
                             kind=sc["kind"], offset=sc["offset"])
        for name in NAMES:
            rng = np.random.default_rng(0)
            Xtr, _, _ = S.stream(world, 300, rng)
            Xca, _, _ = S.stream(world, 150, rng)
            o = {} if SHORT[name] in ("A0", "A1") else dict(
                recovery_mode="none" if SHORT[name] == "A2" else "periodic", recovery_period=SYN_PERIOD)
            det = FlyDetectorV2(lambda sd: make_variant_memory(name, delta=0.5, seed=sd, **o), seed=0,
                                n_kc=1000, conn=7, active_frac=0.05).fit(Xtr)
            pol = VARIANTS[name][1]
            r = run_stream(det, X, pol, calibrate(det.score(Xca), pol), Z_calib=Xca, recalibrate_every=50)
            smp = r.samples.assign(scenario=sname, variant=SHORT[name], t=t,
                                   novel=(cls == world.n_familiar).astype(int))   # labels after the run
            samples.append(smp)
            for u in r.updates:
                if u["t"] % 25 == 0:
                    updates.append({"scenario": sname, "variant": SHORT[name], **flat(u)})
    pd.concat(samples).to_csv(OUT / "synthetic_samples.csv", index=False)
    pd.DataFrame(updates).to_csv(OUT / "synthetic_updates.csv", index=False)


# ------------------------------------------------------------------ real data, development batches only
def real_dev():
    df = load_all()
    X = feature_matrix(df)
    tuning = json.loads((C.RESULTS_DIR / "tuning.json").read_text())
    b1_tuned = json.loads((C.RESULTS_DIR / "v2" / "tuning_v2.json").read_text())   # Batch-1-only tuning
    samples, updates, metrics = [], [], []
    for g in C.PRIMARY_HELDOUT_GASES:
        enc = dict(tuning[C.GAS_NAMES[g]]["Fly model (full)"]["chosen"])
        enc.pop("beta")
        delta = b1_tuned.get(C.GAS_NAMES[g], {}).get("M1", {}).get("chosen", {}).get("delta", 0.5)
        for seed in range(C.N_SEEDS):
            split = make_split(df, g, seed)
            for name in NAMES:
                factory = (lambda s, name=name: FlyDetectorV2(
                    lambda sd: make_variant_memory(name, delta=delta, seed=sd), seed=s, **enc))
                r = run_batch_causal(SHORT[name], factory, df, X, split, VARIANTS[name][1],
                                     batches=DEV_BATCHES, preserve_input_order=True)
                novel = (df["gas_id"].to_numpy()[r.samples["row"]] == g).astype(int)   # after the run
                ev = evaluate_adaptation(r, novel).assign(variant=SHORT[name], heldout_gas=g, seed=seed)
                metrics.append(ev)
                if seed < 5:
                    samples.append(r.samples.assign(variant=SHORT[name], heldout_gas=g, seed=seed, novel=novel))
                for u in r.updates:
                    updates.append({"variant": SHORT[name], "heldout_gas": g, "seed": seed, **flat(u)})
        print(f"  real dev: held-out {C.GAS_NAMES[g]} done", flush=True)
    pd.concat(metrics).to_csv(OUT / "real_dev_metrics.csv", index=False)
    pd.concat(samples).to_csv(OUT / "real_dev_samples.csv", index=False)
    pd.DataFrame(updates).to_csv(OUT / "real_dev_updates.csv", index=False)


# ------------------------------------------------------------------ plots from saved files
def plots():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    ss = pd.read_csv(OUT / "synthetic_samples.csv")
    su = pd.read_csv(OUT / "synthetic_updates.csv")
    # 1. synthetic: rolling false alarms / detection / acceptance over time
    for scen in ("gradual", "abrupt", "mixed_no_drift"):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3))
        for v, g in ss[ss.scenario == scen].groupby("variant"):
            g = g.sort_values("t")
            fam, nov = g[g.novel == 0], g[g.novel == 1]
            axes[0].plot(fam.t, fam.pred_novel.rolling(100, min_periods=20).mean(), color=COL[v], label=v)
            axes[1].plot(nov.t, nov.pred_novel.rolling(30, min_periods=10).mean(), color=COL[v])
            axes[2].plot(g.t, g.accepted.rolling(100, min_periods=20).mean(), color=COL[v])
        for ax, title in zip(axes, ("familiar flagged novel (FPR)", "novel detected (TPR)", "accepted for adaptation")):
            ax.set_title(f"{scen}: {title}", loc="left")
            ax.set_xlabel("time")
            ax.set_ylim(-0.02, 1.02)
        axes[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / f"synthetic_{scen}_rates.png")
        plt.close(fig)
    # 2. synthetic: saturation and recovery over time
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for v, g in su[su.scenario == "gradual"].groupby("variant"):
        axes[0].plot(g.t, g.frac_silenced, color=COL[v], label=v)
        axes[1].plot(g.t, g.cells_recovered, color=COL[v])
    axes[0].set_title("gradual: fraction of KCs with w < 0.05", loc="left")
    axes[1].set_title("gradual: cells recovered per update", loc="left")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "synthetic_saturation_recovery.png")
    plt.close(fig)

    rm = pd.read_csv(OUT / "real_dev_metrics.csv")
    ru = pd.read_csv(OUT / "real_dev_updates.csv")
    # 3. real dev: per batch FPR, TPR, AUROC, contamination
    agg = rm.groupby(["variant", "batch"])[["auroc", "fpr_familiar", "detection_rate", "contamination",
                                             "familiar_acceptance_rate", "novel_acceptance_rate"]].mean().reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3))
    for v, g in agg.groupby("variant"):
        for ax, col in zip(axes, ("auroc", "fpr_familiar", "detection_rate", "contamination")):
            ax.plot(g.batch, g[col], "-o", ms=3, color=COL[v], label=v)
    for ax, title in zip(axes, ("AUROC", "familiar FPR", "novel detection", "adaptation contamination")):
        ax.set_title(f"dev batches 2-5: {title}", loc="left")
        ax.set_xticks(list(DEV_BATCHES))
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "real_dev_per_batch.png")
    plt.close(fig)
    # 4. real dev: acceptance and thresholds
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for v, g in agg.groupby("variant"):
        axes[0].plot(g.batch, g.familiar_acceptance_rate, "-o", ms=3, color=COL[v], label=v)
        axes[1].plot(g.batch, g.novel_acceptance_rate, "-o", ms=3, color=COL[v])
    th = ru.groupby(["variant", "batch"])["tau_decision"].mean().reset_index()
    for v, g in th.groupby("variant"):
        axes[2].plot(g.batch, g.tau_decision, "-o", ms=3, color=COL[v])
    for ax, title in zip(axes, ("familiar samples accepted", "novel samples accepted (contamination source)",
                                "decision threshold in use")):
        ax.set_title(title, loc="left")
        ax.set_xticks(list(DEV_BATCHES))
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "real_dev_acceptance_thresholds.png")
    plt.close(fig)
    # 5. real dev: weight distribution after the last dev batch
    last = ru[ru.batch == max(DEV_BATCHES)]
    bins = [c for c in last.columns if c.startswith("w_bin")]
    if bins:
        fig, ax = plt.subplots(figsize=(6, 3))
        centers = np.linspace(0.05, 0.95, len(bins))
        for i, (v, g) in enumerate(last.groupby("variant")):
            h = g[bins].mean().to_numpy()
            ax.bar(centers + (i - 2.5) * 0.014, h / h.sum(), width=0.014, color=COL[v], label=v)
        ax.set_title("KC->MBON weight distribution after batch 5 (mean over gases, seeds)", loc="left")
        ax.set_xlabel("weight w")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "real_dev_weight_distribution.png")
        plt.close(fig)
    # 6. real dev: novelty score distribution per batch (A1 vs A4)
    smp = pd.read_csv(OUT / "real_dev_samples.csv")
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.8), sharey=True)
    for ax, b in zip(axes, DEV_BATCHES):
        for v in ("A1", "A4"):
            g = smp[(smp.batch == b) & (smp.variant == v)]
            ax.hist(g.score[g.novel == 0], bins=30, alpha=0.5, density=True, color=COL[v], label=f"{v} familiar")
            ax.hist(g.score[g.novel == 1], bins=30, alpha=0.5, density=True, histtype="step", lw=1.5,
                    color=COL[v], label=f"{v} novel")
        ax.set_title(f"batch {b}: novelty scores", loc="left")
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "real_dev_score_distributions.png")
    plt.close(fig)


def summary():
    rm = pd.read_csv(OUT / "real_dev_metrics.csv")
    per = rm.groupby(["variant", "heldout_gas", "seed"])[["auroc", "fpr_familiar", "detection_rate"]].mean()
    tab = per.groupby("variant").mean()
    tab["contamination"] = rm.groupby("variant").apply(lambda g: g.accepted_novel.sum() / max(g.n_accepted.sum(), 1))
    tab["accepted_per_batch"] = rm.groupby("variant")["n_accepted"].mean()
    print("\n=== DEVELOPMENT batches 2-5 (macro over batches; mean over 5 gases x 20 seeds) ===")
    print(tab.round(3).to_string())
    ss = pd.read_csv(OUT / "synthetic_samples.csv")
    late = ss[ss.t > 0.75]
    syn = late.groupby(["scenario", "variant"]).apply(lambda g: pd.Series({
        "late_FPR": g.pred_novel[g.novel == 0].mean(), "late_TPR": g.pred_novel[g.novel == 1].mean()}))
    cont = ss.groupby(["scenario", "variant"]).apply(
        lambda g: (g.accepted & (g.novel == 1)).sum() / max(g.accepted.sum(), 1)).rename("contamination")
    print("\n=== SYNTHETIC scenarios (last quarter of each stream) ===")
    print(syn.join(cont).round(3).to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("synthetic scenarios...", flush=True)
    synthetic()
    print(f"real data, development batches {DEV_BATCHES}...", flush=True)
    real_dev()
    plots()
    summary()
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
