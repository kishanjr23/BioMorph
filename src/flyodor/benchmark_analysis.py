"""Revision-2 paired analysis of completed V2 benchmark predictions."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from . import bench_metrics as BM
from .stats import bootstrap_p, ci, holm, stratified_weights, weighted_auc

ENDPOINTS = ("auroc", "balanced_accuracy")
METRICS = (*ENDPOINTS, "fpr", "tpr")
REPLICATES = 2000
BOOTSTRAP_SEED = 20261208
A0, A1 = "Fly binary (A0)", "Fly graded (A1)"
A2, A3 = "Fly A2 naive, no recovery", "Fly A3 naive + recovery"
A4, A5 = "Fly A4 gated + recovery", "Fly A5 gated + recovery + trusted buffer"
ADAPTIVE = ("aMahalanobis", "akNN-E", "akNN-cos", "aOCSVM", "aKC-NN")
STATIC = ("Mahalanobis", "kNN (Euclidean)", "kNN (cosine)", "One-Class SVM", "Isolation Forest")


@dataclass(frozen=True)
class Contrast:
    family: str
    label: str
    terms: tuple[tuple[str, int], ...]


def contrasts(detectors):
    names = set(detectors)
    out = [Contrast("F1", "C1", ((A4, 1), (f"{n} [gated]", -1))) for n in ADAPTIVE]
    out += [Contrast("F2", "C3", ((A4, 1), (A1, -1)))]
    out += [Contrast("F2", "C4", ((A4, 1), (A3, -1), (f"{n} [gated]", -1), (f"{n} [naive]", 1)))
            for n in ADAPTIVE]
    out += [Contrast("F2", "C5", ((A1, 1), (n, -1))) for n in STATIC]
    exploratory = [(A5, A4), (A2, A3), (A1, "KC-NN"), *((A0, n) for n in STATIC)]
    out += [Contrast("exploratory", "prespecified", ((a, 1), (b, -1))) for a, b in exploratory]
    covered = {frozenset(n for n, _ in c.terms) for c in out if len(c.terms) == 2}
    out += [Contrast("exploratory", "other", ((a, 1), (b, -1))) for a, b in combinations(detectors, 2)
            if frozenset((a, b)) not in covered]
    return [c for c in out if all(n in names for n, _ in c.terms)]


def bootstrap(cells, gases, batches, n_seeds, n_detectors, replicates=REPLICATES, seed=BOOTSTRAP_SEED):
    """Yield paired metric draws using shared test-row weights across models and seeds within a gas.

    Each cell is (gas, batch, novel labels, scores, recorded predictions). Arrays of model outputs have
    shape (seed, detector, row). Seed draws are independent across gases and shared across their batches.
    """
    rng = np.random.default_rng(seed)
    seed_weights = {
        gas: rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=replicates) / n_seeds
        for gas in gases
    }
    draws = np.zeros((n_detectors, len(METRICS), replicates))
    seen = set()
    scale = len(gases) * len(batches)
    for gas, batch, novel, score, pred in cells:
        if (gas, batch) in seen or gas not in seed_weights or batch not in batches:
            raise ValueError("Unexpected or duplicate bootstrap cell")
        seen.add((gas, batch))
        novel = np.asarray(novel, dtype=bool)
        fam = ~novel
        if not np.any(novel) or not np.any(fam):
            raise ValueError("A bootstrap batch needs both familiar and novel rows")
        if score.shape != pred.shape or score.shape != (n_seeds, n_detectors, len(novel)):
            raise ValueError("Invalid bootstrap sample shape")
        W = stratified_weights(rng, [np.flatnonzero(fam), np.flatnonzero(novel)], len(novel), replicates)
        for s in range(n_seeds):
            has_seed = seed_weights[gas][:, s] > 0
            if not np.any(has_seed):
                continue
            w = W[has_seed]
            mass = seed_weights[gas][has_seed, s] / scale
            fp = (w[:, fam] @ pred[s][:, fam].T / fam.sum()).T
            tp = (w[:, novel] @ pred[s][:, novel].T / novel.sum()).T
            draws[:, 1, has_seed] += mass * (tp + 1 - fp) / 2
            draws[:, 2, has_seed] += mass * fp
            draws[:, 3, has_seed] += mass * tp
            for d in range(n_detectors):
                draws[d, 0, has_seed] += mass * weighted_auc(score[s, d], novel, w)
    if seen != {(g, b) for g in gases for b in batches} or not np.isfinite(draws).all():
        raise ValueError("Missing bootstrap cells or undefined results")
    return draws


def passes_flags(point):
    return point is None or not (any(BM.flags(point).values())
                                 or any(v > 0 for k, v in point.items() if k.startswith("n_gases_flag")))


def inference(detectors, points, draws, confirmatory):
    """Assemble paired contrasts. Only the locked archive can support confirmatory claims."""
    indices = {name: i for i, name in enumerate(detectors)}
    rows = []
    for test in contrasts(detectors):
        names = [name for name, _ in test.terms]
        row = {"family": test.family, "contrast": test.label,
               "terms": " + ".join(f"{sign} × {name}" for name, sign in test.terms)}
        for metric_idx, metric in enumerate(METRICS):
            point = sum(sign * points[name][metric] for name, sign in test.terms)
            diff = sum(sign * draws[indices[name], metric_idx] for name, sign in test.terms)
            lo, hi = ci(diff)
            row.update({f"d_{metric}": point, f"lo_{metric}": lo, f"hi_{metric}": hi})
            if metric in ENDPOINTS and test.family != "exploratory":
                row[f"p_{metric}"] = bootstrap_p(diff)
        if test.family != "exploratory":
            joint = max(row[f"p_{m}"] for m in ENDPOINTS)
            forward = all(row[f"d_{m}"] > 0 for m in ENDPOINTS)
            reverse = all(row[f"d_{m}"] < 0 for m in ENDPOINTS)
            row.update({"p_iut": joint if forward else 1.0,
                        "p_joint_either_direction": joint if forward or reverse else 1.0})
        if len(names) == 2:
            row.update({"model_a": names[0], "model_b": names[1],
                        "descriptive_fpr_gain": BM.fpr_gain_counts(points[names[0]], points[names[1]])})
        rows.append(row)
    for family in ("F1", "F2"):
        members = [r for r in rows if r["family"] == family]
        joint = holm([r["p_iut"] for r in members])
        either = holm([r["p_joint_either_direction"] for r in members])
        ba = holm([r["p_balanced_accuracy"] for r in members])
        for r, p_joint, p_either, p_ba in zip(members, joint, either, ba):
            r.update({"p_iut_holm": p_joint, "p_joint_either_direction_holm": p_either,
                      "p_balanced_accuracy_holm": p_ba})
            unflagged = passes_flags(points.get(r.get("model_a")))
            r["supports_joint_advantage"] = bool(
                confirmatory and p_joint <= 0.05 and p_either <= 0.05 and unflagged)
            r["supports_reverse_advantage"] = bool(
                confirmatory and p_either <= 0.05 and all(r[f"d_{m}"] < 0 for m in ENDPOINTS)
                and passes_flags(points.get(r.get("model_b"))))
            r["supports_fpr_gain"] = bool(
                confirmatory and r.get("model_a") == A4 and unflagged and r["d_fpr"] < 0
                and r["hi_fpr"] < 0 and r["lo_tpr"] > -0.05
                and r["d_balanced_accuracy"] > 0 and p_ba <= 0.05)
    primary = [r for r in rows if r["family"] == "F1"]
    summary = {"confirmatory": confirmatory, "primary_comparisons": len(primary),
               "secondary_comparisons": sum(r["family"] == "F2" for r in rows),
               "supports_architectural_advantage": bool(len(primary) == 5 and all(
                   r["supports_joint_advantage"] for r in primary))}
    return pd.DataFrame(rows), summary


def detector_intervals(detectors, points, draws):
    rows = []
    for i, name in enumerate(detectors):
        row = {"detector": name}
        for j, metric in enumerate(METRICS):
            lo, hi = ci(draws[i, j])
            row.update({metric: points[name][metric], f"lo_{metric}": lo, f"hi_{metric}": hi})
        rows.append(row)
    return pd.DataFrame(rows)
