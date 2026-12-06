"""Phase 4b statistics: paired two-level bootstrap and Holm-corrected tests of the pre-registered hypotheses.

Reads results/v2/scores_v2.npz, writes results/v2/{ci_v2.csv, paired_v2.csv, monitors_summary_v2.csv,
summary_v2.json} and two figures under results/v2/figures/. Same bootstrap as Week 5: 50 replicates per seed
x 20 seeds, test samples resampled within batch and class, identical weights for every detector (paired).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flyodor import config as C  # noqa: E402
from flyodor.data import load_all  # noqa: E402
from flyodor.protocol import make_split  # noqa: E402
from flyodor.stats import bootstrap_p, ci, holm, stratified_weights, weighted_auc  # noqa: E402

OUT = C.RESULTS_DIR / "v2"
R_PER_SEED = 50
GASES, SEEDS = C.PRIMARY_HELDOUT_GASES, list(range(C.N_SEEDS))

PRIMARY = [  # (hypothesis, A, B): difference A - B
    ("H-M1", "M1 graded", "M0 binary"),
    ("H-M2", "M2 recovery", "M1 graded"),
    ("H-M3a", "M3 adaptive", "M2 recovery"),
    ("H-M3b", "M3 adaptive", "Adaptive kNN (Euclidean)"),
    ("H-M3b", "M3 adaptive", "Adaptive kNN (cosine)"),
    ("H-M3b", "M3 adaptive", "Adaptive Mahalanobis"),
    ("H-M3b", "M3 adaptive", "Adaptive One-Class SVM"),
]
SECONDARY = [
    ("gate value", "M3 adaptive", "M3 ungated (diagnostic)"),
    ("vs best v1", "M3 adaptive", "kNN (cosine)"),
    ("adaptation helps?", "Adaptive kNN (Euclidean)", "kNN (Euclidean)"),
    ("adaptation helps?", "Adaptive kNN (cosine)", "kNN (cosine)"),
    ("adaptation helps?", "Adaptive Mahalanobis", "Mahalanobis"),
    ("adaptation helps?", "Adaptive One-Class SVM", "One-Class SVM"),
]


def main() -> None:
    z = np.load(OUT / "scores_v2.npz", allow_pickle=True)
    scores, thr = z["scores"].item(), z["thr"].item()
    dets = sorted({k[0] for k in scores})
    df = load_all()
    test_idx = make_split(df, GASES[0], 0).test_idx
    tb = df["batch"].to_numpy()[test_idx]
    gid = df["gas_id"].to_numpy()[test_idx]
    bidx = {b: np.flatnonzero(tb == b) for b in C.TEST_BATCHES}
    rng = np.random.default_rng(20261127)

    shape = (len(SEEDS), R_PER_SEED)
    auc = {d: {g: np.zeros(shape) for g in GASES} for d in dets}
    fpr = {d: {g: np.zeros(shape) for g in GASES} for d in dets}
    dtr = {d: {g: np.zeros(shape) for g in GASES} for d in dets}
    for g in GASES:
        y = (gid == g).astype(int)
        for si, seed in enumerate(SEEDS):
            groups = [ix[y[ix] == c] for ix in bidx.values() for c in (0, 1)]
            W = stratified_weights(rng, groups, len(tb), R_PER_SEED)
            for d in dets:
                s, t = scores[(d, g, seed)], thr[(d, g, seed)]
                a = f = r = 0.0
                for ix in bidx.values():
                    Wb, yb, sb = W[:, ix], y[ix], s[ix]
                    a = a + weighted_auc(sb, yb, Wb)
                    fam, nov = yb == 0, yb == 1
                    f = f + (Wb[:, fam] * (sb[fam] > t)).sum(1) / Wb[:, fam].sum(1)
                    r = r + (Wb[:, nov] * (sb[nov] > t)).sum(1) / Wb[:, nov].sum(1)
                n = len(bidx)
                auc[d][g][si], fpr[d][g][si], dtr[d][g][si] = a / n, f / n, r / n
        print(f"bootstrapped {C.GAS_NAMES[g]}", flush=True)

    m = pd.read_csv(OUT / "metrics_v2.csv", dtype={"batch": str})
    later = m[m["batch"].isin([str(b) for b in C.TEST_BATCHES])]
    point = later.groupby(["detector", "heldout_gas", "seed"])[["auroc", "fpr_familiar", "detection_rate"]] \
        .mean().groupby("detector").mean()
    pergas = later.groupby(["detector", "heldout_name", "seed"])["auroc"].mean().groupby(
        ["detector", "heldout_name"]).mean().unstack()

    def overall(store, d):
        return np.mean([store[d][g] for g in GASES], axis=0).ravel()

    rows = []
    for d in dets:
        row = {"detector": d, "group": m.loc[m.detector == d, "group"].iloc[0]}
        for key, store, col in (("auroc", auc, "auroc"), ("fpr", fpr, "fpr_familiar"), ("detection", dtr, "detection_rate")):
            lo, hi = ci(overall(store, d))
            row.update({key: point.loc[d, col], f"{key}_lo": lo, f"{key}_hi": hi})
        rows.append(row)
    cis = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    cis.to_csv(OUT / "ci_v2.csv", index=False)

    def family(comps, label):
        out = []
        for hyp, a, b in comps:
            r = {"family": label, "hypothesis": hyp, "A": a, "B": b}
            for key, store, col in (("auroc", auc, "auroc"), ("fpr", fpr, "fpr_familiar"), ("detection", dtr, "detection_rate")):
                diff = overall(store, a) - overall(store, b)
                lo, hi = ci(diff)
                r.update({f"d_{key}": point.loc[a, col] - point.loc[b, col], f"d_{key}_lo": lo,
                          f"d_{key}_hi": hi, f"p_{key}": bootstrap_p(diff)})
            out.append(r)
        for key in ("auroc", "fpr"):
            for r, adj in zip(out, holm([r[f"p_{key}"] for r in out])):
                r[f"p_{key}_holm"] = adj
        return out

    paired = pd.DataFrame(family(PRIMARY, "primary") + family(SECONDARY, "secondary"))
    paired.to_csv(OUT / "paired_v2.csv", index=False)

    mon = pd.read_csv(OUT / "monitors_v2.csv")
    adaptive = mon[mon["detector"].isin(["M3 adaptive", "M3 ungated (diagnostic)", "Adaptive kNN (Euclidean)",
                                         "Adaptive kNN (cosine)", "Adaptive Mahalanobis", "Adaptive One-Class SVM"])]
    cols = [c for c in ("n_gated", "gate_heldout_frac", "frac_silenced", "mean_w") if c in adaptive]
    monsum = adaptive.assign(gated_frac=adaptive["n_gated"] / adaptive["n"]).groupby(
        ["detector", "batch"])[cols + ["gated_frac"]].mean().round(4)
    monsum.to_csv(OUT / "monitors_summary_v2.csv")

    # figures
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    order = ["1 (ref)"] + [str(b) for b in C.TEST_BATCHES]
    show = {"M0 binary": "#9C958C", "M2 recovery": "#7C8F4E", "M3 adaptive": "#B5532A",
            "kNN (cosine)": "#4F7A6B", "Adaptive kNN (cosine)": "#2F3D1C", "Adaptive Mahalanobis": "#C9A646"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for d, c in show.items():
        sub = m[(m.detector == d) & (m.batch != "pooled")]
        for ax, col in zip(axes, ("auroc", "fpr_familiar")):
            v = sub.groupby(["batch", "seed"])[col].mean().groupby("batch").mean().reindex(order)
            ax.plot(range(len(order)), v.values, "-o", ms=3, color=c, lw=2.2 if d == "M3 adaptive" else 1.1, label=d)
    for ax, title, ref in zip(axes, ("AUROC by batch", "Familiar-gas false alarms by batch"), (0.5, C.TARGET_FPR)):
        ax.axhline(ref, ls=":", c="grey", lw=1)
        ax.set_xticks(range(len(order)), ["B1\nref"] + [f"B{b}" for b in C.TEST_BATCHES])
        ax.set_title(title, loc="left")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_v2_by_batch.png")
    plt.close(fig)

    pp = paired[paired.family == "primary"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, r in enumerate(pp.itertuples()):
        sig = r.p_auroc_holm < 0.05
        ax.errorbar(r.d_auroc, i, xerr=[[r.d_auroc - r.d_auroc_lo], [r.d_auroc_hi - r.d_auroc]], fmt="o",
                    capsize=2.5, color="#B5532A" if sig else "#A9AE9C")
    ax.set_yticks(range(len(pp)), [f"{r.hypothesis}: {r.A} − {r.B}" for r in pp.itertuples()], fontsize=7)
    ax.axvline(0, c="k", lw=0.8)
    ax.set_xlabel("Δ macro AUROC, Batches 2-10 (95% CI); colour = Holm p < 0.05")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_v2_hypotheses.png")
    plt.close(fig)

    summary = {"bootstrap_replicates": R_PER_SEED * len(SEEDS),
               "ci": cis.round(4).to_dict(orient="records"),
               "per_gas_auroc": pergas.round(3).to_dict(),
               "paired": paired.round(4).to_dict(orient="records")}
    (OUT / "summary_v2.json").write_text(json.dumps(summary, indent=1, default=float))

    pd.set_option("display.width", 250)
    print("\n=== Overall (Batches 2-10), 95% bootstrap CI ===")
    print(cis[["detector", "auroc", "auroc_lo", "auroc_hi", "fpr", "fpr_lo", "fpr_hi", "detection"]].round(3).to_string(index=False))
    print("\n=== Paired comparisons (A - B) ===")
    print(paired[["family", "hypothesis", "A", "B", "d_auroc", "d_auroc_lo", "d_auroc_hi", "p_auroc_holm",
                  "d_fpr", "d_fpr_lo", "d_fpr_hi", "p_fpr_holm", "d_detection"]].round(3).to_string(index=False))
    print("\n=== Macro AUROC by held-out gas ===")
    print(pergas.round(3).to_string())
    print("\n=== Adaptive monitors (mean over gases & seeds) ===")
    print(monsum.reset_index().groupby("detector")[cols + ["gated_frac"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
