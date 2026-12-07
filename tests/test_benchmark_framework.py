"""Phase 6 benchmark framework tests (docs/BENCHMARK_PROTOCOL_V2.md, Section 8).

Every registry entry is checked for: temporal causality, test-label leakage, model state isolation,
consistent splits and reproducibility. Runs use development batches 2-3 only (never 6-10).
Also: metric formulas, aggregation, success/degeneracy rules, fairness of the shared configuration,
cost accounting, the locked-batch guard and an end-to-end driver run into a temporary directory.
"""
import importlib.util
import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flyodor import bench_metrics as BM
from flyodor import bench_registry as BR
from flyodor.adaptive_runner import LOCKED_BATCHES, model_bytes, run_batch_causal, utilization
from flyodor.protocol import make_split

SPECS = {s.name: s for s in BR.specs()}
BATCHES = (2, 3)
GAS, SEED = 4, 0
CFG = BR.provisional_config()
_cache: dict = {}


def _run(spec, df, X, s=None, gas=GAS, batches=BATCHES):
    s = s or make_split(df, gas, SEED)
    return run_batch_causal(spec.name, BR.factory(spec, CFG, gas), df, X, s, spec.policy, batches=batches)


def _baseline(name, df, X):
    if name not in _cache:
        _cache[name] = _run(SPECS[name], df, X)
    return _cache[name]


def _same(a, b, cols=("row", "batch", "score", "pred_novel", "eligible", "accepted", "trusted", "tau_decision")):
    pd.testing.assert_frame_equal(a.samples[list(cols)].reset_index(drop=True),
                                  b.samples[list(cols)].reset_index(drop=True), check_exact=True)


# ------------------------------------------------------------------ registry and fairness
def test_registry_covers_every_required_detector():
    groups = pd.Series({n: s.group for n, s in SPECS.items()})
    assert (groups == "static-conventional").sum() == 5
    assert (groups == "static-fly").sum() == 3
    assert (groups == "adaptive-gated").sum() == 7          # 5 conventional + Fly A4, A5
    assert (groups == "adaptive-naive").sum() == 7          # 5 conventional + Fly A2, A3
    assert len(SPECS) == 23                                 # 22 compared + Random sanity check


def test_gated_and_naive_models_share_one_policy_each():
    gated = {s.policy for s in SPECS.values() if s.group == "adaptive-gated"}
    naive = {s.policy for s in SPECS.values() if s.group == "adaptive-naive"}
    assert len(gated) == 1 and len(naive) == 1
    g, n = gated.pop(), naive.pop()
    assert g.gated and not n.gated
    assert (g.q_decision, g.q_accept, g.recalibrate) == (n.q_decision, n.q_accept, n.recalibrate)
    static = {s.policy.q_decision for s in SPECS.values() if s.group.startswith("static")}
    assert static == {g.q_decision}                          # same 5% target FPR for everybody


def test_buffer_based_adaptive_models_share_the_same_memory_cap(df, X):
    cap = BR.SHARED_DEFAULTS["buffer"]
    g = CFG["gases"]["Acetaldehyde"]
    sh = BR.SHARED_DEFAULTS
    for name in ("akNN-E [gated]", "akNN-cos [gated]", "aKC-NN [gated]"):
        assert SPECS[name].build(g, sh, 0).max_added == cap
    assert SPECS["aOCSVM [gated]"].build(g, sh, 0).window == cap
    assert sh["fly_online"]["buffer_size"] == cap


def test_every_adaptive_model_has_a_paired_counterpart():
    for s in SPECS.values():
        if s.group.startswith("adaptive") and s.pair:
            assert SPECS[s.pair].pair == s.name


# ------------------------------------------------------------------ per-detector guarantees
@pytest.mark.parametrize("name", list(SPECS))
def test_causality_future_batch_cannot_change_earlier_results(df, X, name):
    """Corrupting batch 3 leaves every batch-2 output (score, prediction, acceptance) unchanged."""
    base = _baseline(name, df, X)
    X_bad = X.copy()
    b3 = (df["batch"] == 3).to_numpy()
    X_bad[b3] = X_bad[b3] * 3.0 + 5.0
    r = _run(SPECS[name], df, X_bad)
    a, b = base.samples, r.samples
    pd.testing.assert_frame_equal(a[a.batch == 2].reset_index(drop=True), b[b.batch == 2].reset_index(drop=True))
    assert not np.array_equal(a[a.batch == 3]["score"], b[b.batch == 3]["score"]) or name == "Random (sanity)"


@pytest.mark.parametrize("name", list(SPECS))
def test_test_labels_never_reach_the_detector(df, X, name):
    """Permuting the gas labels of every test sample (batches 2-10) changes nothing in the run."""
    df2 = df.copy()
    rows = df2.index[df2["batch"] >= 2]
    df2.loc[rows, "gas_id"] = np.random.default_rng(1).permutation(df2.loc[rows, "gas_id"].to_numpy())
    _same(_baseline(name, df, X), _run(SPECS[name], df2, X, s=make_split(df, GAS, SEED)))


@pytest.mark.parametrize("name", list(SPECS))
def test_state_isolation_and_reproducibility(df, X, name):
    """Re-running after unrelated runs (another detector, another gas) reproduces the run exactly."""
    _run(SPECS["Fly A4 gated + recovery"], df, X, gas=2)
    _run(SPECS["akNN-E [naive]"], df, X, gas=1)
    r = _run(SPECS[name], df, X)
    _same(_baseline(name, df, X), r)
    np.testing.assert_array_equal(_baseline(name, df, X).calib_scores, r.calib_scores)


@pytest.mark.parametrize("name", [n for n, s in SPECS.items() if s.group.startswith("adaptive")])
def test_factory_instances_share_no_state(df, X, name):
    """Updating one instance never changes another instance built by the same factory."""
    f = BR.factory(SPECS[name], CFG, GAS)
    s = make_split(df, GAS, SEED)
    from flyodor.preprocess import FrozenStandardizer
    sc = FrozenStandardizer().fit(X[s.fit_idx])
    Z, y = sc.transform(X[s.fit_idx]), df["gas_id"].to_numpy()[s.fit_idx]
    a, b = f(SEED).fit(Z, y), f(SEED).fit(Z, y)
    Zt = sc.transform(X[s.test_idx[:300]])
    before = b.score(Zt).copy()
    if hasattr(a, "memory_"):
        a.memory_.update(a.codes(Zt), np.ones(300, bool))
    else:
        a.update(Zt, np.ones(300, bool))
    np.testing.assert_array_equal(b.score(Zt), before)


def test_every_detector_sees_identical_splits_and_rows(df, X):
    rows = {n: _baseline(n, df, X).samples["row"].to_numpy() for n in SPECS}
    ref = next(iter(rows.values()))
    for n, r in rows.items():
        np.testing.assert_array_equal(r, ref, err_msg=n)
    s1, s2 = make_split(df, GAS, SEED), make_split(df, GAS, SEED)
    for a in ("fit_idx", "calib_idx", "test_idx"):
        np.testing.assert_array_equal(getattr(s1, a), getattr(s2, a))


@pytest.mark.parametrize("name", [n for n, s in SPECS.items() if s.group.startswith("static")] + ["Random (sanity)"])
def test_static_models_never_accept_or_change_thresholds(df, X, name):
    r = _baseline(name, df, X)
    assert not r.samples["accepted"].any()
    assert r.samples["tau_decision"].nunique() == 1


def test_locked_batches_refused_for_every_detector(df, X):
    s = make_split(df, GAS, SEED)
    for spec in SPECS.values():
        with pytest.raises(PermissionError):
            run_batch_causal(spec.name, BR.factory(spec, CFG, GAS), df, X, s, spec.policy, batches=(5, 6))


# ------------------------------------------------------------------ costs
def test_cost_log_and_bounded_buffers(df, X):
    r = _baseline("aKC-NN [naive]", df, X)
    u = pd.DataFrame(r.updates)
    assert {"t_fit_s", "t_score_s", "t_update_s", "model_bytes", "util_buffer_n"} <= set(u.columns)
    assert (u["util_buffer_n"] <= BR.SHARED_DEFAULTS["buffer"]).all()
    assert (u["util_buffer_fill"] <= 1.0).all()
    c = BM.run_costs(r)
    assert c["t_score_per_sample_ms"] > 0 and c["model_bytes_final"] >= c["model_bytes_initial"]


def test_model_bytes_ignores_logs_and_unused_trusted_store():
    from flyodor.adaptation import make_variant_memory
    from flyodor.flymodel_v2 import FlyDetectorV2
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(200, 128))
    a4 = FlyDetectorV2(lambda sd: make_variant_memory("A4 gated + recovery", delta=0.5, seed=sd)).fit(Z)
    a5 = FlyDetectorV2(lambda sd: make_variant_memory("A5 gated + recovery + trusted", delta=0.5, seed=sd)).fit(Z)
    n0 = model_bytes(a4)
    for _ in range(5):
        a4.memory_.update(a4.codes(Z), np.ones(200, bool))
    assert model_bytes(a4) == n0                             # logs grew, model state did not
    assert model_bytes(a5) > n0                              # A5 keeps its Batch-1 trusted core
    assert "util_frac_silenced" in utilization(a4)


# ------------------------------------------------------------------ metric formulas
def test_threshold_dependent_formulas():
    novel = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    pred = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0], bool)
    m = BM.threshold_dependent(pred, novel)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 1, 5)
    assert m["tpr"] == pytest.approx(0.75) and m["fnr"] == pytest.approx(0.25)
    assert m["fpr"] == pytest.approx(1 / 6) and m["tnr"] == pytest.approx(5 / 6)
    assert m["balanced_accuracy"] == pytest.approx((0.75 + 5 / 6) / 2)
    assert m["precision"] == pytest.approx(0.75) and m["f1"] == pytest.approx(0.75)
    assert m["pred_novel_rate"] == pytest.approx(0.4)


def test_threshold_independent_formulas():
    novel = np.array([0, 0, 0, 0, 1, 1])
    perfect = BM.threshold_independent(np.array([0, 1, 2, 3, 4, 5.]), novel, ref_auroc=1.0)
    assert perfect["auroc"] == 1.0 and perfect["auprc"] == 1.0 and perfect["auroc_degradation"] == 0.0
    assert perfect["oracle_tpr_at_fpr05"] == 1.0
    inverted = BM.threshold_independent(np.array([5, 4, 3, 2, 1, 0.]), novel, ref_auroc=0.9)
    assert inverted["auroc"] == 0.0 and inverted["auroc_degradation"] == pytest.approx(0.9)
    assert np.isnan(BM.threshold_independent(np.ones(3), np.zeros(3))["auroc"])


def test_threshold_dependent_metrics_use_recorded_predictions(df, X):
    """Batch metrics must come from pred_novel as recorded, not from re-thresholding scores afterwards."""
    r = _baseline("Fly A4 gated + recovery", df, X)
    nov = (df["gas_id"].to_numpy()[r.samples["row"]] == GAS).astype(int)
    ev = BM.evaluate_run(r, nov)
    for b, g in r.samples.assign(nov=nov).groupby("batch"):
        row = ev[ev.batch == str(b)].iloc[0]
        assert row["fpr"] == pytest.approx(g.loc[g.nov == 0, "pred_novel"].mean())
        assert row["tpr"] == pytest.approx(g.loc[g.nov == 1, "pred_novel"].mean())
    assert r.samples.groupby("batch")["tau_decision"].nunique().max() == 1


def test_macro_weights_batches_then_seeds_then_gases_equally():
    pb = pd.DataFrame({"detector": "d", "heldout_gas": [1, 1, 1, 1, 2, 2], "seed": [0, 0, 1, 1, 0, 0],
                       "batch": ["2", "3", "2", "3", "2", "pooled"], "auroc": [0.6, 0.8, 0.7, 0.9, 0.5, 0.0]})
    m = BM.macro(pb, metrics=["auroc"]).iloc[0]
    # gas 1: runs 0.7 and 0.8 -> 0.75 ; gas 2: 0.5 (pooled row ignored) -> macro 0.625
    assert m["auroc"] == pytest.approx(0.625)


def test_fpr_reduction_by_rejecting_novelty_is_not_success():
    ref = {"fpr": 0.40, "tpr": 0.80, "balanced_accuracy": 0.70, "pred_novel_rate": 0.45}
    honest = {"fpr": 0.30, "tpr": 0.78, "balanced_accuracy": 0.74, "pred_novel_rate": 0.38}
    lazy = {"fpr": 0.05, "tpr": 0.20, "balanced_accuracy": 0.575, "pred_novel_rate": 0.08}
    constant = {"fpr": 0.01, "tpr": 0.79, "balanced_accuracy": 0.89, "pred_novel_rate": 0.02}
    assert BM.fpr_gain_counts(honest, ref)
    assert not BM.fpr_gain_counts(lazy, ref)
    assert BM.flags(lazy)["flag_rejects_novelty"]
    assert not BM.fpr_gain_counts(constant, ref) and BM.flags(constant)["flag_constant_prediction"]


# ------------------------------------------------------------------ driver
def _driver():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark_v2.py"
    spec = importlib.util.spec_from_file_location("run_benchmark_v2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_driver_refuses_locked_without_frozen_config_and_matching_approval(tmp_path):
    drv = _driver()
    with pytest.raises(SystemExit, match="FROZEN"):
        drv.resolve(Namespace(split="locked", config=None, locked_approval=None))
    cfg = {**CFG, "status": "frozen"}
    p = tmp_path / "frozen.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="locked-approval"):
        drv.resolve(Namespace(split="locked", config=str(p), locked_approval="wrong"))
    _, h, batches, _, allow = drv.resolve(Namespace(split="locked", config=str(p),
                                                    locked_approval=BR.config_hash(cfg)))
    assert batches == LOCKED_BATCHES and allow and h == BR.config_hash(cfg)
    _, _, dev_batches, _, allow_dev = drv.resolve(Namespace(split="dev", config=None, locked_approval=None))
    assert dev_batches == (2, 3, 4, 5) and not allow_dev


def test_driver_end_to_end_on_dev_and_never_overwrites(tmp_path):
    drv = _driver()
    argv = ["--split", "dev", "--gases", "4", "--seeds", "1", "--detectors", "Mahalanobis",
            "Fly A4 gated + recovery", "--tag", "t", "--out-root", str(tmp_path)]
    drv.main(argv)
    out = tmp_path / "t"
    for f in ("per_batch.csv", "macro.csv", "per_gas.csv", "per_batch_mean.csv", "costs.csv", "updates.csv",
              "samples.npz", "config.json", "manifest.json", "splits.csv"):
        assert (out / f).exists(), f
    man = json.loads((out / "manifest.json").read_text())
    assert man["batches"] == [2, 3, 4, 5] and man["config_status"] == "provisional"
    pb = pd.read_csv(out / "per_batch.csv")
    assert set(pb["batch"].astype(str)) == {"2", "3", "4", "5", "pooled"}
    with pytest.raises(SystemExit, match="never overwritten"):
        drv.main(argv)


# ================================================================== added after the Phase 6 audit
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import pickle  # noqa: E402

from flyodor.adaptive_runner import _score  # noqa: E402
from flyodor.preprocess import FrozenStandardizer  # noqa: E402

A5 = "Fly A5 gated + recovery + trusted buffer"


def _state_hash(o) -> str:
    h, seen = hashlib.sha256(), set()

    def walk(x):
        if id(x) in seen:
            return
        seen.add(id(x))
        if isinstance(x, np.ndarray):
            h.update(x.tobytes())
            h.update(str(x.shape).encode())
        elif x is None or isinstance(x, (int, float, bool, str, np.generic)):
            h.update(repr(x).encode())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif hasattr(x, "__dict__") and not callable(x):
            for k in sorted(vars(x)):
                walk(vars(x)[k])
        else:
            try:
                h.update(pickle.dumps(x))
            except Exception:
                pass
    walk(o)
    return h.hexdigest()


def _fitted(name, df, X):
    s = make_split(df, GAS, SEED)
    sc = FrozenStandardizer().fit(X[s.fit_idx])
    det = BR.factory(SPECS[name], CFG, GAS)(SEED).fit(sc.transform(X[s.fit_idx]),
                                                      df["gas_id"].to_numpy()[s.fit_idx])
    b2 = s.test_idx[df["batch"].to_numpy()[s.test_idx] == 2]
    return det, sc.transform(X[b2])


@pytest.mark.parametrize("name", list(SPECS))
def test_scoring_never_changes_detector_state(df, X, name):
    det, Z = _fitted(name, df, X)
    h0 = _state_hash(det)
    a, _ = _score(det, Z)
    assert _state_hash(det) == h0
    np.testing.assert_array_equal(a, _score(det, Z)[0])


@pytest.mark.parametrize("name", list(SPECS))
def test_samples_in_one_batch_do_not_influence_each_other(df, X, name):
    """Batch-level prediction before updating: perturbing one sample leaves every other score unchanged."""
    det, Z = _fitted(name, df, X)
    a, _ = _score(det, Z)
    Zp = Z.copy()
    Zp[0] = Zp[0] * 5.0 + 3.0
    np.testing.assert_array_equal(a[1:], _score(det, Zp)[0][1:])


@pytest.mark.parametrize("name", ["akNN-E [naive]", "akNN-cos [naive]", "aKC-NN [naive]", "aOCSVM [naive]", A5])
@pytest.mark.parametrize("cap", [0, 3])
def test_bounded_memory_is_independent_of_batch_row_order(df, X, name, cap):
    # Force an overflow for positive capacities, including for A5's trusted admissions.
    shared = {**CFG["shared"], "buffer": cap, "fly_online": {**CFG["shared"]["fly_online"], "buffer_size": cap}}
    cfg = {**CFG, "shared": shared}
    spec = next(spec for spec in BR.specs(shared) if spec.name == name)
    policy = replace(spec.policy, gated=False, q_trust=1.0)
    split = make_split(df, GAS, SEED)

    def run(test_idx):
        factory = BR.factory(spec, cfg, GAS)
        detector = factory(SEED)
        trial = run_batch_causal(name, lambda seed: detector, df, X, replace(split, test_idx=test_idx),
                                 policy, batches=BATCHES, track_costs=False)
        buffer = detector.memory_.buffer_ if name == A5 else detector.added_
        return trial, buffer

    first, first_buffer = run(split.test_idx)
    shuffled, shuffled_buffer = run(np.random.default_rng(8).permutation(split.test_idx))
    assert first.updates[0]["n_trusted" if name == A5 else "n_accepted"] > cap
    assert len(first_buffer) == cap
    np.testing.assert_array_equal(first_buffer, shuffled_buffer)
    pd.testing.assert_frame_equal(first.samples.sort_values("row").reset_index(drop=True),
                                  shuffled.samples.sort_values("row").reset_index(drop=True), check_exact=True)


@pytest.mark.parametrize("name", list(SPECS))
def test_costs_are_logged_for_every_detector(df, X, name):
    r = _baseline(name, df, X)
    c = BM.run_costs(r)
    for k in ("t_fit_s", "t_score_per_sample_ms", "t_update_per_batch_s", "model_bytes_initial",
              "model_bytes_final", "util_buffer_n_final"):
        assert k in c and np.isfinite(c[k]), k
    assert r.adaptive == SPECS[name].group.startswith("adaptive")


def test_runner_enforces_chronological_order_and_rejects_empty_batches(df, X):
    spec, s = SPECS["Mahalanobis"], make_split(df, GAS, SEED)
    for bad in ((3, 2), (2, 2)):
        with pytest.raises(ValueError, match="ascending"):
            run_batch_causal(spec.name, BR.factory(spec, CFG, GAS), df, X, s, spec.policy, batches=bad)
    with pytest.raises(ValueError, match="no test samples"):
        run_batch_causal(spec.name, BR.factory(spec, CFG, GAS), df, X, s, spec.policy, batches=(11,))


def test_contamination_is_undefined_without_acceptance_and_for_static_models(df, X):
    m = BM.adaptation_metrics(np.zeros(5, bool), np.array([1, 0, 0, 1, 0]))
    assert np.isnan(m["contamination"]) and m["n_accepted"] == 0
    r = _baseline("Mahalanobis", df, X)
    ev = BM.evaluate_run(r, (df["gas_id"].to_numpy()[r.samples["row"]] == GAS).astype(int))
    assert ev[list(BM.ADAPTATION)].isna().all().all()
    pb = pd.DataFrame({"detector": "d", "heldout_gas": 1, "seed": 0, "batch": ["2", "3"],
                       "contamination": [np.nan, 0.2]})
    assert BM.macro(pb, metrics=["contamination"]).iloc[0]["contamination"] == pytest.approx(0.2)


def test_undefined_rates_are_flagged_and_per_gas_flags_block_success():
    f = BM.flags({"pred_novel_rate": np.nan, "tpr": np.nan})
    assert f["flag_constant_prediction"] and f["flag_rejects_novelty"]
    assert BM.flags({"pred_novel_rate": 0.05, "tpr": 0.5}) == {"flag_constant_prediction": False,
                                                              "flag_rejects_novelty": False}
    ref = {"fpr": 0.40, "tpr": 0.80, "balanced_accuracy": 0.70}
    good = {"fpr": 0.30, "tpr": 0.78, "balanced_accuracy": 0.74, "pred_novel_rate": 0.38}
    assert BM.fpr_gain_counts(good, ref)
    assert not BM.fpr_gain_counts({**good, "n_gases_flag_rejects_novelty": 1}, ref)
    assert not BM.fpr_gain_counts({**good, "tpr": 0.749}, ref)              # 5.1-point drop
    assert not BM.fpr_gain_counts({**good, "balanced_accuracy": 0.70}, ref)  # not strictly better


def test_flags_by_level_counts_flagged_gases():
    pb = pd.DataFrame({"detector": "d", "heldout_gas": [1, 1, 2, 2], "seed": 0, "batch": ["2", "3", "2", "3"],
                       "pred_novel_rate": [0.4, 0.4, 0.01, 0.02], "tpr": [0.9, 0.9, 0.3, 0.2]})
    r = BM.flags_by_level(pb).iloc[0]
    assert r["n_gases_flag_constant_prediction"] == 1 and r["n_gases_flag_rejects_novelty"] == 1


def test_per_gas_and_per_batch_mean_aggregation():
    pb = pd.DataFrame({"detector": "d", "heldout_gas": [1, 1, 1, 1, 2, 2], "seed": [0, 0, 1, 1, 0, 0],
                       "batch": ["2", "3", "2", "3", "2", "3"], "auroc": [0.6, 0.8, 0.7, 0.9, 0.5, 0.3]})
    g = BM.per_gas(pb, metrics=["auroc"]).set_index("heldout_gas")["auroc"]
    assert g[1] == pytest.approx(0.75) and g[2] == pytest.approx(0.4)
    b = BM.per_batch_mean(pb, metrics=["auroc"]).set_index("batch")["auroc"]
    assert b["2"] == pytest.approx((0.65 + 0.5) / 2) and b["3"] == pytest.approx((0.85 + 0.3) / 2)


def test_macro_equals_the_v1_aggregation_method_on_dev_batches():
    """v1 (run_week4.py): mean over batches per (detector, gas, seed), then mean over runs. Checked on the
    stored v1 per-batch file restricted to development batches 2-5 (rows of batches 6-10 dropped on load)."""
    from flyodor import config as Cfg
    bm = pd.read_csv(Cfg.RESULTS_DIR / "benchmark_metrics.csv", dtype={"batch": str})
    bm = bm[bm["batch"].isin(["2", "3", "4", "5"])]
    v1 = bm.groupby(["detector", "heldout_name", "seed"])["auroc"].mean().groupby("detector").mean()
    ours = BM.macro(bm, metrics=["auroc"]).set_index("detector")["auroc"]
    pd.testing.assert_series_equal(v1.sort_index(), ours.sort_index(), check_names=False, rtol=0, atol=1e-12)


def test_static_kc_nn_is_identical_to_v1_kc_nn(df, X):
    from flyodor.flymodel import FlyFamiliarityDetector
    from flyodor.kcnn import KCNearestNeighbour
    det, Z = _fitted("KC-NN", df, X)
    s = make_split(df, GAS, SEED)
    sc = FrozenStandardizer().fit(X[s.fit_idx])
    enc = CFG["gases"]["Acetaldehyde"]["encoder"]
    v1 = FlyFamiliarityDetector(seed=SEED, variant="kc_nn", **enc).fit(sc.transform(X[s.fit_idx]))
    assert isinstance(det, KCNearestNeighbour)
    np.testing.assert_array_equal(det.score(Z), v1.score(Z))


def test_config_hash_is_key_order_invariant_and_value_sensitive():
    h = BR.config_hash(CFG)
    reordered = json.loads(json.dumps(CFG))
    reordered["gases"] = dict(reversed(list(reordered["gases"].items())))
    assert BR.config_hash(reordered) == h
    changed = json.loads(json.dumps(CFG))
    changed["shared"]["buffer"] = 501
    assert BR.config_hash(changed) != h


def test_provisional_config_matches_batch1_tuning_files():
    from flyodor import config as Cfg
    v1 = json.loads((Cfg.RESULTS_DIR / "tuning.json").read_text())
    v2 = json.loads((Cfg.RESULTS_DIR / "v2" / "tuning_v2.json").read_text())
    assert CFG["status"] == "provisional"
    for name, g in CFG["gases"].items():
        enc = dict(v1[name]["Fly model (full)"]["chosen"])
        enc.pop("beta")
        assert g["encoder"] == enc
        assert g["knn_euclidean"] == v1[name]["kNN (Euclidean)"]["chosen"]
        assert g["knn_cosine"] == v1[name]["kNN (cosine)"]["chosen"]
        assert g["ocsvm"] == v1[name]["One-Class SVM"]["chosen"]
        assert g["iforest"] == v1[name]["Isolation Forest"]["chosen"]
        assert g["fly"]["delta"] == v2.get(name, {}).get("M1", {}).get("chosen", {}).get("delta", 0.5)


def test_static_policy_follows_shared_decision_quantile():
    sh = {"policy": {"q_decision": 0.9, "q_accept": 0.8, "q_trust": 0.5, "recalibrate": True}}
    assert {s.policy.q_decision for s in BR.specs(sh)} == {0.9}


def test_pairing_is_explicit():
    for base in ("aMahalanobis", "akNN-E", "akNN-cos", "aOCSVM", "aKC-NN"):
        g, n = SPECS[f"{base} [gated]"], SPECS[f"{base} [naive]"]
        assert g.pair == n.name and n.pair == g.name and g.build is n.build
        assert dataclasses.replace(g.policy, gated=False) == n.policy       # gating is the ONLY difference
    assert SPECS["Fly A4 gated + recovery"].pair == "Fly A3 naive + recovery"
    assert SPECS["Fly A3 naive + recovery"].pair == "Fly A4 gated + recovery"
    assert dataclasses.replace(SPECS["Fly A4 gated + recovery"].policy, gated=False) == \
        SPECS["Fly A3 naive + recovery"].policy
    assert SPECS["Fly A2 naive, no recovery"].pair is None
    assert SPECS[A5].pair is None


def test_fly_a3_and_a4_memories_are_identical_except_for_the_gate(df, X):
    a3, _ = _fitted("Fly A3 naive + recovery", df, X)
    a4, _ = _fitted("Fly A4 gated + recovery", df, X)
    pub = lambda m: {k: v for k, v in vars(m).items() if not k.endswith("_")}  # noqa: E731
    assert pub(a3.memory_) == pub(a4.memory_)
    np.testing.assert_array_equal(a3.memory_.w_, a4.memory_.w_)


def test_benchmark_a5_protects_only_cells_of_its_bounded_trusted_buffer(df, X):
    det, Z = _fitted(A5, df, X)
    mem = det.memory_
    assert mem.use_trusted and not mem.trusted_core and mem.buffer_size == BR.SHARED_DEFAULTS["buffer"]
    assert not mem.trusted_support().any()                     # nothing protected before trusted samples
    a4, _ = _fitted("Fly A4 gated + recovery", df, X)
    assert model_bytes(det) == model_bytes(a4)                 # Batch-1 core is not model state here
    codes = det.codes(Z)
    mem.update(codes, np.ones(len(Z), bool), trust=np.r_[np.ones(3, bool), np.zeros(len(Z) - 3, bool)])
    np.testing.assert_array_equal(mem.trusted_support(), codes[:3].any(axis=0))
    assert model_bytes(det) > model_bytes(a4)


def test_model_bytes_counts_a_shared_base_buffer_once():
    class Box:
        pass
    arr = np.zeros(1000)
    b = Box()
    b.a, b.v = arr, arr[:500]
    assert model_bytes(b) == 8000
    c = Box()
    c.v1, c.v2 = arr[:10], arr[10:20]
    assert model_bytes(c) == 8000                              # two views keep one 8,000-byte buffer alive


def test_driver_refuses_out_root_and_uncommitted_code_for_locked(tmp_path, monkeypatch):
    drv = _driver()
    cfg = {**CFG, "status": "frozen"}
    p = tmp_path / "frozen.json"
    p.write_text(json.dumps(cfg))
    h = BR.config_hash(cfg)
    with pytest.raises(SystemExit, match="out-root"):
        drv.resolve(Namespace(split="locked", config=str(p), locked_approval=h, out_root=str(tmp_path)))
    monkeypatch.setattr(drv, "uncommitted_code", lambda root=None: ["src/flyodor/x.py"])
    with pytest.raises(SystemExit, match="committed code"):
        drv.run(Namespace(split="locked", config=str(p), locked_approval=h, out_root=None, tag="never",
                          gases=[GAS], seeds=1, detectors=["Mahalanobis"]))
    assert not (drv.ROOT / "results" / "v2_locked" / "never").exists()


def test_legacy_v2_script_is_disabled():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_v2.py"
    spec = importlib.util.spec_from_file_location("run_v2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit, match="SUPERSEDED"):
        mod.main()


def test_saved_run_reproduces_exactly_and_records_provenance(tmp_path):
    drv = _driver()
    base = ["--split", "dev", "--gases", "4", "--seeds", "1", "--detectors", "aKC-NN [gated]", A5,
            "--out-root", str(tmp_path)]
    drv.main(base + ["--tag", "a"])
    drv.main(base + ["--tag", "b"])
    a, b = np.load(tmp_path / "a" / "samples.npz"), np.load(tmp_path / "b" / "samples.npz")
    assert a.files == b.files and any(k.endswith("|trusted") for k in a.files)
    for k in a.files:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "a" / "per_batch.csv"),
                                  pd.read_csv(tmp_path / "b" / "per_batch.csv"))
    man = json.loads((tmp_path / "a" / "manifest.json").read_text())
    for k in ("code_sha256", "data_sha256", "uncommitted_code", "seed_list", "argv", "config_hash", "git_commit"):
        assert k in man, k
    assert man["seed_list"] == [0] and len(man["code_sha256"]) == 64
    assert man["adaptive_batch_order"] == "seeded_feature_permutation"
    assert (tmp_path / "a" / "COMPLETE").exists()
    mac = pd.read_csv(tmp_path / "a" / "macro.csv")
    assert {"n_gases_flag_constant_prediction", "n_gases_flag_rejects_novelty"} <= set(mac.columns)
