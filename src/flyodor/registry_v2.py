"""v2 comparison set: frozen memories M0-M2, adaptive M3, frozen and adaptive conventional baselines.

Fixed before any v2 result was seen (docs/MEMORY_DESIGN_SPEC.md, Section 6; docs/RESEARCH_LOG.md):

* Encoder settings (n_kc, active_frac, conn) and conventional-baseline settings are the v1 Batch-1
  tuned values (results/tuning.json), so M0 and the frozen baselines reproduce v1 exactly.
* New memory parameters are tuned on Batch 1 only, with the v1 inner leave-one-familiar-gas-out
  procedure (registry.tune):   M1: delta;   M2: delta x eps.
* Online (post-Batch-1) parameters cannot be tuned without future data and are fixed a priori:
  M3 delta_a=0.95, eps_a=0.01, n_cap=5; every adaptive model uses gate quantile q_gate=0.5;
  aKNN max_added=2000; aMahalanobis lam=0.2; aOCSVM window = size of the Batch-1 fit set.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from . import config as C
from .baselines_v2 import AdaptiveKNN, AdaptiveMahalanobis, AdaptiveOCSVM
from .flymodel_v2 import FlyDetectorV2
from .memory_v2 import AdaptiveMemory, BinaryMemory, GradedDepressionMemory, RecoveryMemory
from .registry import FLY_FULL, SPECS as V1_SPECS, Spec, _grid, tune

ONLINE = {"delta_a": 0.95, "eps_a": 0.01, "n_cap": 5}
Q_GATE = 0.5
GRID_M1 = _grid(delta=[0.9, 0.5, 0.8, 0.95, 0.99])
GRID_M2 = _grid(delta=[0.5, 0.0, 0.9], eps=[1e-3, 1e-4, 1e-2, 5e-2])
V1_FROZEN = ["Mahalanobis", "kNN (Euclidean)", "kNN (cosine)", "One-Class SVM", "Isolation Forest",
             "Random (sanity)"]


@dataclass(frozen=True)
class EvalSpec:
    name: str
    group: str               # memory | conventional | adaptive-memory | adaptive-conventional | sanity
    adaptive: bool
    q_gate: float | None     # gate quantile used by the runner (None = ungated diagnostic)
    build: Callable[[int], object]


def v1_params() -> dict:
    t = json.loads((C.RESULTS_DIR / "tuning.json").read_text())
    return {g: {name: t[C.GAS_NAMES[g]][name]["chosen"] for name in t[C.GAS_NAMES[g]]}
            for g in C.PRIMARY_HELDOUT_GASES}


def encoder_params(v1: dict, gas: int) -> dict:
    p = dict(v1[gas][FLY_FULL])
    p.pop("beta")
    return p


def fly(enc: dict, make_memory: Callable[[int], object]) -> Callable[[int], FlyDetectorV2]:
    return lambda seed: FlyDetectorV2(make_memory, seed=seed, **enc)


def memory_tuning_specs(enc: dict) -> dict[str, Spec]:
    """Specs for registry.tune (Batch-1 only); the encoder is held at its v1 setting."""
    return {
        "M1": Spec("memory", lambda s, p: fly(enc, lambda sd: GradedDepressionMemory(**p))(s), GRID_M1),
        "M2": Spec("memory", lambda s, p: fly(enc, lambda sd: RecoveryMemory(seed=sd, **p))(s), GRID_M2),
    }


def tune_memories(df, X, v1: dict) -> dict:
    out = {}
    for g in C.PRIMARY_HELDOUT_GASES:
        specs = memory_tuning_specs(encoder_params(v1, g))
        out[g] = {}
        for name, spec in specs.items():
            best, table = tune(df, X, spec, g)
            out[g][name] = {"chosen": best, "inner_auroc": max(a for _, a in table),
                            "grid": [{"params": p, "inner_auroc": round(a, 4)} for p, a in table]}
    return out


def eval_specs(gas: int, v1: dict, tuned: dict) -> list[EvalSpec]:
    enc = encoder_params(v1, gas)
    p1, p2 = tuned[gas]["M1"]["chosen"], tuned[gas]["M2"]["chosen"]
    b = v1[gas]
    specs = [EvalSpec(n, V1_SPECS[n].group if n != "Random (sanity)" else "sanity", False, None,
                      (lambda n=n: lambda s: V1_SPECS[n].build(s, b[n]))()) for n in V1_FROZEN]
    specs += [
        EvalSpec("M0 binary", "memory", False, None, fly(enc, lambda sd: BinaryMemory())),
        EvalSpec("M1 graded", "memory", False, None, fly(enc, lambda sd: GradedDepressionMemory(**p1))),
        EvalSpec("M2 recovery", "memory", False, None, fly(enc, lambda sd: RecoveryMemory(seed=sd, **p2))),
        EvalSpec("M3 adaptive", "adaptive-memory", True, Q_GATE,
                 fly(enc, lambda sd: AdaptiveMemory(seed=sd, **p2, **ONLINE))),
        EvalSpec("M3 ungated (diagnostic)", "adaptive-memory", True, None,
                 fly(enc, lambda sd: AdaptiveMemory(seed=sd, **p2, **ONLINE))),
        EvalSpec("Adaptive kNN (Euclidean)", "adaptive-conventional", True, Q_GATE,
                 lambda s: AdaptiveKNN(k=b["kNN (Euclidean)"]["k"], metric="euclidean")),
        EvalSpec("Adaptive kNN (cosine)", "adaptive-conventional", True, Q_GATE,
                 lambda s: AdaptiveKNN(k=b["kNN (cosine)"]["k"], metric="cosine")),
        EvalSpec("Adaptive Mahalanobis", "adaptive-conventional", True, Q_GATE,
                 lambda s: AdaptiveMahalanobis(lam=0.2)),
        EvalSpec("Adaptive One-Class SVM", "adaptive-conventional", True, Q_GATE,
                 lambda s: AdaptiveOCSVM(**b["One-Class SVM"])),
    ]
    return specs
