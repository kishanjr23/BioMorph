"""Phase 6 benchmark registry: every compared detector, built from ONE configuration object.

Design and fairness rules: docs/BENCHMARK_PROTOCOL_V2.md, Sections 3-4.

Groups
  static-conventional  Mahalanobis, kNN (Euclidean), kNN (cosine), One-Class SVM, Isolation Forest
  static-fly           Fly binary (A0), Fly graded (A1), KC-NN (same KC code, nearest stored code)
  adaptive-gated       aMahalanobis, akNN-E, akNN-cos, aOCSVM, aKC-NN, Fly A4, Fly A5
  adaptive-naive       the same five conventional models updated on EVERY sample, Fly A2, Fly A3
  sanity               Random

All adaptive models share: the batch-causal test-then-update runner, the same AdaptationPolicy (GATED or
UNGATED: same quantiles of their OWN Batch-1 calibration scores, same recalibration on Batch-1
calibration samples after every update), the same label restrictions (no test labels, ever) and the same
bounded online reference memory (per-detector caps after Phase 7; the fly memory uses KC weights).

The configuration is a dict {gas_name: per-gas settings} + "shared"; `provisional_config()` builds the
Phase-6 version from Batch-1-only tuning that already exists. Phase 7 writes a frozen file with the
same benchmark interface and per-detector settings.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Callable

from . import config as C
from .adaptation import AdaptationPolicy, make_variant_memory
from .baselines import (IsolationForestDetector, KNNDetector, MahalanobisDetector, OCSVMDetector,
                        RandomDetector)
from .baselines_v2 import AdaptiveKNN, AdaptiveMahalanobis, AdaptiveOCSVM
from .flymodel_v2 import FlyDetectorV2
from .kcnn import AdaptiveKCNearestNeighbour, KCNearestNeighbour


SHARED_DEFAULTS = {
    "buffer": 500,                 # bounded online reference memory for every buffer-based adaptive model
    "maha_lambda": 0.2,            # adaptive Mahalanobis EMA rate on self-assigned class means
    "fly_online": {"delta_a": 0.8, "eps_a": 0.01, "n_cap": 5, "buffer_size": 500},
    "policy": {"q_decision": 0.95, "q_accept": 0.8, "q_trust": 0.5, "recalibrate": True},
}


@dataclass(frozen=True)
class BenchSpec:
    name: str
    group: str
    policy: AdaptationPolicy
    build: Callable[[dict, dict, int], object]      # (gas_cfg, shared, seed) -> unfitted detector
    pair: str | None = None                         # gated/naive counterpart, for paired contrasts


def _policy(shared, gated: bool) -> AdaptationPolicy:
    p = shared["policy"]
    return AdaptationPolicy(gated=gated, q_decision=p["q_decision"], q_accept=p["q_accept"],
                            q_trust=p["q_trust"], recalibrate=p["recalibrate"])


def _fly(variant, **extra):
    def build(g, sh, seed):
        f = g["fly"]
        online = {} if variant.startswith(("A0", "A1")) else {**sh["fly_online"], **extra}
        return FlyDetectorV2(lambda sd: make_variant_memory(variant, delta=f["delta"], eps=f.get("eps", 0.0),
                                                            w_min=f.get("w_min", 0.0), seed=sd, **online),
                             seed=seed, **g["encoder"])
    return build


def _static_policy(shared) -> AdaptationPolicy:
    """Static models only use the decision threshold; it follows the SAME shared decision quantile."""
    p = shared["policy"]
    return AdaptationPolicy(gated=True, q_decision=p["q_decision"], q_accept=p["q_accept"], q_trust=p["q_trust"],
                            recalibrate=False)


def specs(shared: dict | None = None) -> list[BenchSpec]:
    sh = {**SHARED_DEFAULTS, **(shared or {})}
    G, N, STATIC = _policy(sh, True), _policy(sh, False), _static_policy(sh)
    out = [
        BenchSpec("Mahalanobis", "static-conventional", STATIC, lambda g, sh, s: MahalanobisDetector()),
        BenchSpec("kNN (Euclidean)", "static-conventional", STATIC,
                  lambda g, sh, s: KNNDetector(metric="euclidean", **g["knn_euclidean"])),
        BenchSpec("kNN (cosine)", "static-conventional", STATIC,
                  lambda g, sh, s: KNNDetector(metric="cosine", **g["knn_cosine"])),
        BenchSpec("One-Class SVM", "static-conventional", STATIC, lambda g, sh, s: OCSVMDetector(**g["ocsvm"])),
        BenchSpec("Isolation Forest", "static-conventional", STATIC,
                  lambda g, sh, s: IsolationForestDetector(seed=s, **g["iforest"])),
        BenchSpec("Fly binary (A0)", "static-fly", STATIC, _fly("A0 frozen binary")),
        BenchSpec("Fly graded (A1)", "static-fly", STATIC, _fly("A1 frozen graded")),
        BenchSpec("KC-NN", "static-fly", STATIC, lambda g, sh, s: KCNearestNeighbour(seed=s, **g["encoder"])),
        BenchSpec("Random (sanity)", "sanity", STATIC, lambda g, sh, s: RandomDetector(seed=s)),
    ]
    conv = {
        "aMahalanobis": lambda g, sh, s: AdaptiveMahalanobis(lam=sh["maha_lambda"]),
        "akNN-E": lambda g, sh, s: AdaptiveKNN(metric="euclidean", max_added=sh["buffer"], **g["knn_euclidean"]),
        "akNN-cos": lambda g, sh, s: AdaptiveKNN(metric="cosine", max_added=sh["buffer"], **g["knn_cosine"]),
        "aOCSVM": lambda g, sh, s: AdaptiveOCSVM(window=sh["buffer"], **g["ocsvm"]),
        "aKC-NN": lambda g, sh, s: AdaptiveKCNearestNeighbour(max_added=sh["buffer"], seed=s, **g["encoder"]),
    }
    for base, b in conv.items():
        out.append(BenchSpec(f"{base} [gated]", "adaptive-gated", G, b, pair=f"{base} [naive]"))
        out.append(BenchSpec(f"{base} [naive]", "adaptive-naive", N, b, pair=f"{base} [gated]"))
    out += [
        BenchSpec("Fly A2 naive, no recovery", "adaptive-naive", N, _fly("A2 online, no recovery (naive)")),
        BenchSpec("Fly A3 naive + recovery", "adaptive-naive", N, _fly("A3 online + recovery"),
                  pair="Fly A4 gated + recovery"),
        BenchSpec("Fly A4 gated + recovery", "adaptive-gated", G, _fly("A4 gated + recovery"),
                  pair="Fly A3 naive + recovery"),
        # A5 = A4 + recovery exemption for cells active in the BOUNDED trusted online buffer (<= buffer codes,
        # score <= tau_trust). The Batch-1 core is NOT trusted here (trusted_core=False): with it, every
        # training-depressed cell was protected and A5 reduced to "A4 without recovery" (Phase 6 audit).
        # No ungated counterpart exists (trust always requires score <= tau_trust), so A5 is an ablation of
        # A4 only and takes no part in gated-vs-naive contrasts.
        BenchSpec("Fly A5 gated + recovery + trusted buffer", "adaptive-gated", G,
                  _fly("A5 gated + recovery + trusted", trusted_core=False)),
    ]
    return out


FLY_ADAPTIVE_KEY = "Fly A4 gated + recovery"


def tuning_key(spec: BenchSpec) -> str:
    """A matched gating pair and the fly ablations share their model settings."""
    if spec.name.startswith(("Fly A2 ", "Fly A3 ", "Fly A5 ")):
        return FLY_ADAPTIVE_KEY
    if spec.pair and spec.group == "adaptive-naive":
        return spec.pair
    return spec.name


def candidate_setting(spec: BenchSpec, setting: dict, shared: dict):
    """Build the detector factory and policy for a tuned candidate."""
    model = setting["model"]
    online = {**shared, **setting.get("online", {})}
    policy = replace(spec.policy, q_accept=setting.get("q_accept", spec.policy.q_accept))
    return lambda seed: spec.build(model, online, seed), policy


def configured(spec: BenchSpec, cfg: dict, heldout_gas: int):
    """Resolve the factory and policy for one outer fold and one detector."""
    gas_cfg = cfg["gases"][C.GAS_NAMES[heldout_gas]]
    shared = {**SHARED_DEFAULTS, **cfg.get("shared", {})}
    if "detectors" in gas_cfg:
        return candidate_setting(spec, gas_cfg["detectors"][tuning_key(spec)], shared)
    return lambda seed: spec.build(gas_cfg, shared, seed), spec.policy


def factory(spec: BenchSpec, cfg: dict, heldout_gas: int):
    """seed -> unfitted detector, using only settings selected inside its outer fold."""
    return configured(spec, cfg, heldout_gas)[0]


# ------------------------------------------------------------------ configuration
def provisional_config() -> dict:
    """Phase-6 configuration from EXISTING Batch-1-only tuning (results/tuning.json: v1 inner
    leave-one-familiar-gas-out on Batch 1; results/v2/tuning_v2.json: M1 delta on Batch 1). Phase 7
    replaces it with a frozen configuration tuned on Batches 1-5."""
    v1 = json.loads((C.RESULTS_DIR / "tuning.json").read_text())
    v2_path = C.RESULTS_DIR / "v2" / "tuning_v2.json"
    v2 = json.loads(v2_path.read_text()) if v2_path.exists() else {}
    gases = {}
    for gid in C.PRIMARY_HELDOUT_GASES:
        name = C.GAS_NAMES[gid]
        t = {k: dict(v["chosen"]) for k, v in v1[name].items()}
        enc = t["Fly model (full)"]
        enc.pop("beta", None)
        gases[name] = {
            "encoder": enc,
            "knn_euclidean": t["kNN (Euclidean)"], "knn_cosine": t["kNN (cosine)"],
            "ocsvm": t["One-Class SVM"], "iforest": t["Isolation Forest"],
            "fly": {"delta": v2.get(name, {}).get("M1", {}).get("chosen", {}).get("delta", 0.5),
                    "eps": 0.0, "w_min": 0.0},
        }
    return {"status": "provisional", "source": "Batch-1-only tuning (v1 tuning.json, v2 tuning_v2.json M1)",
            "shared": SHARED_DEFAULTS, "gases": gases}


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
