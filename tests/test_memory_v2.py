"""Tests for the revised familiarity memories M0-M3 (docs/MEMORY_DESIGN_SPEC.md, Section 4).

Written before the implementation. Each test pins one equation or guarantee in the spec.
"""
import json

import numpy as np
import pandas as pd
import pytest

from flyodor import config as C
from flyodor.flymodel import FlyFamiliarityDetector
from flyodor.flymodel_v2 import FlyDetectorV2
from flyodor.memory import FamiliarityMemory
from flyodor.memory_v2 import (AdaptiveMemory, BinaryMemory, GradedDepressionMemory, MEMORIES,
                               RecoveryMemory)
from flyodor.metrics import evaluate
from flyodor.preprocess import FrozenStandardizer
from flyodor.protocol import make_split, run_detector


def random_codes(n, m=200, k=10, seed=0):
    rng = np.random.default_rng(seed)
    c = np.zeros((n, m), bool)
    for i in range(n):
        c[i, rng.choice(m, k, replace=False)] = True
    return c


ALL = [lambda: BinaryMemory(), lambda: GradedDepressionMemory(delta=0.7),
       lambda: RecoveryMemory(delta=0.5, eps=0.01, seed=0),
       lambda: AdaptiveMemory(delta=0.5, eps=0.01, delta_a=0.95, eps_a=0.01, n_cap=5, seed=0)]


# ------------------------------------------------------------------ shared interface
@pytest.mark.parametrize("make", ALL)
def test_interface_score_range_and_shape(make):
    train, probe = random_codes(80, seed=1), random_codes(30, seed=2)
    mem = make().fit(train)
    s = mem.score(probe)
    assert s.shape == (30,) and np.all((s >= 0) & (s <= 1))
    assert np.all((mem.w_ >= 0) & (mem.w_ <= 1))
    summary = mem.state_summary()
    assert {"frac_silenced", "mean_w", "frac_untouched"} <= set(summary)


@pytest.mark.parametrize("make", ALL)
def test_scoring_requires_fit(make):
    with pytest.raises(RuntimeError):
        make().score(random_codes(2))


def test_empty_code_is_maximally_novel():
    mem = BinaryMemory().fit(random_codes(10))
    assert mem.score(np.zeros((1, 200), bool))[0] == 1.0


def test_registry_lists_the_four_variants():
    assert list(MEMORIES) == ["M0", "M1", "M2", "M3"]


# ------------------------------------------------------------------ M0
def test_m0_is_binary_and_equals_v1_beta_zero():
    train, probe = random_codes(60, seed=3), random_codes(40, seed=4)
    m0 = BinaryMemory().fit(train)
    v1 = FamiliarityMemory(beta=0.0).fit(train)
    assert set(np.unique(m0.w_)) <= {0.0, 1.0}
    np.testing.assert_array_equal(m0.w_, v1.w_)
    np.testing.assert_array_equal(m0.score(probe), v1.score(probe))


# ------------------------------------------------------------------ M1
def test_m1_weights_follow_delta_power_n_and_match_v1():
    train = random_codes(50, seed=5)
    m1 = GradedDepressionMemory(delta=0.8).fit(train)
    np.testing.assert_allclose(m1.w_, 0.8 ** train.sum(axis=0))
    np.testing.assert_allclose(m1.w_, FamiliarityMemory(beta=0.8).fit(train).w_)


def test_m1_is_independent_of_presentation_order():
    train = random_codes(50, seed=6)
    a = GradedDepressionMemory(delta=0.6).fit(train)
    b = GradedDepressionMemory(delta=0.6).fit(train[::-1])
    np.testing.assert_array_equal(a.w_, b.w_)


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_m1_rejects_invalid_delta(bad):
    with pytest.raises(ValueError):
        GradedDepressionMemory(delta=bad)


# ------------------------------------------------------------------ M2
def test_m2_with_zero_recovery_equals_m1():
    train = random_codes(70, seed=7)
    np.testing.assert_allclose(RecoveryMemory(delta=0.6, eps=0.0, seed=1).fit(train).w_,
                               GradedDepressionMemory(delta=0.6).fit(train).w_)


def test_m2_recovery_is_bounded_by_w_max():
    train = random_codes(500, seed=8)
    mem = RecoveryMemory(delta=0.9, eps=0.2, seed=0).fit(train)
    assert mem.w_.max() <= 1.0
    assert (mem.w_ == 1.0).any()                     # rarely used cells reach the cap


def test_m2_single_step_matches_equation_2():
    """One presentation: active cells x delta, inactive cells + eps (Dasgupta et al. 2018, Eq. 2)."""
    code = np.zeros((1, 6), bool)
    code[0, [0, 1]] = True
    mem = RecoveryMemory(delta=0.5, eps=0.1, seed=0)
    mem.w_ = np.array([1.0, 0.4, 0.2, 0.95, 1.0, 0.0])
    mem._present(code[0])
    np.testing.assert_allclose(mem.w_, [0.5, 0.2, 0.3, 1.0, 1.0, 0.1])


def test_m2_is_deterministic_for_a_seed():
    train = random_codes(120, seed=9)
    a = RecoveryMemory(delta=0.5, eps=0.05, seed=4).fit(train).w_
    b = RecoveryMemory(delta=0.5, eps=0.05, seed=4).fit(train).w_
    c = RecoveryMemory(delta=0.5, eps=0.05, seed=5).fit(train).w_
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)                  # order matters once eps > 0


def test_m2_matches_mean_field_fixed_point():
    """Cells active with probability p settle at w* = (1-p) eps / (p (1-delta)) (spec, Section 4, M2)."""
    rng = np.random.default_rng(0)
    p, delta, eps = 0.2, 0.5, 0.02
    codes = rng.random((20000, 400)) < p
    mem = RecoveryMemory(delta=delta, eps=eps, seed=0)
    mem.w_ = np.ones(400)
    trace = []
    for t, row in enumerate(codes):
        mem._present(row)
        if t >= 5000:
            trace.append(mem.w_.mean())
    predicted = (1 - p) * eps / (p * (1 - delta))           # 0.16
    assert np.mean(trace) == pytest.approx(predicted, rel=0.15)


# ------------------------------------------------------------------ M3
def test_m3_is_adaptive_and_m0_to_m2_are_not():
    assert AdaptiveMemory().adaptive
    assert not BinaryMemory().adaptive and not GradedDepressionMemory().adaptive
    assert not RecoveryMemory().adaptive
    mem = BinaryMemory().fit(random_codes(10))
    with pytest.raises(RuntimeError):
        mem.update(random_codes(5), np.ones(5, bool))


def test_m3_training_equals_m2():
    train = random_codes(90, seed=10)
    np.testing.assert_array_equal(
        AdaptiveMemory(delta=0.5, eps=0.03, seed=2).fit(train).w_,
        RecoveryMemory(delta=0.5, eps=0.03, seed=2).fit(train).w_)


def test_m3_update_depresses_gated_cells_and_recovers_the_rest():
    mem = AdaptiveMemory(delta_a=0.9, eps_a=0.1, n_cap=2)
    mem.w_ = np.array([1.0, 0.5, 0.5, 0.2])
    batch = np.zeros((4, 4), bool)
    batch[0, 0] = batch[1, 0] = batch[2, 0] = True       # cell 0: 3 gated hits, capped at 2
    batch[1, 1] = True                                   # cell 1: 1 gated hit
    batch[3, 2] = True                                   # cell 2: only in a NON-gated sample
    gate = np.array([True, True, True, False])
    mem.update(batch, gate)
    np.testing.assert_allclose(mem.w_, [1.0 * 0.9 ** 2, 0.5 * 0.9,
                                        0.5 + 0.1 * 0.5, 0.2 + 0.1 * 0.8])


def test_m3_non_gated_samples_never_depress():
    mem = AdaptiveMemory(delta_a=0.5, eps_a=0.0).fit(random_codes(40, seed=11))
    before = mem.w_.copy()
    mem.update(random_codes(30, seed=12), np.zeros(30, bool))
    np.testing.assert_array_equal(mem.w_, before)        # no gate, no recovery -> unchanged


def test_m3_update_is_order_free_within_a_batch():
    train, batch = random_codes(40, seed=13), random_codes(50, seed=14)
    gate = np.random.default_rng(0).random(50) < 0.5
    a = AdaptiveMemory(delta_a=0.9, eps_a=0.02, n_cap=3, seed=0).fit(train)
    b = AdaptiveMemory(delta_a=0.9, eps_a=0.02, n_cap=3, seed=0).fit(train)
    a.update(batch, gate)
    perm = np.random.default_rng(1).permutation(50)
    b.update(batch[perm], gate[perm])
    np.testing.assert_array_equal(a.w_, b.w_)


def test_m3_identity_settings_leave_memory_unchanged():
    mem = AdaptiveMemory(delta_a=1.0, eps_a=0.0).fit(random_codes(40, seed=15))
    before = mem.w_.copy()
    mem.update(random_codes(20, seed=16), np.ones(20, bool))
    np.testing.assert_array_equal(mem.w_, before)


@pytest.mark.parametrize("kw", [dict(delta_a=0.0), dict(delta_a=1.1), dict(eps_a=-0.1),
                                dict(eps_a=1.5), dict(n_cap=0)])
def test_m3_rejects_invalid_online_parameters(kw):
    with pytest.raises(ValueError):
        AdaptiveMemory(**kw)


# ------------------------------------------------------------------ detector and v1 regression
def test_v2_detector_with_m0_reproduces_v1_detector_scores(df, X):
    s = make_split(df, 4, 0)
    sc = FrozenStandardizer().fit(X[s.fit_idx])
    Ztr, Zte = sc.transform(X[s.fit_idx]), sc.transform(X[s.test_idx])
    v1 = FlyFamiliarityDetector(seed=0, beta=0.0).fit(Ztr)
    v2 = FlyDetectorV2(lambda seed: BinaryMemory(), seed=0).fit(Ztr)
    np.testing.assert_array_equal(v1.score(Zte), v2.score(Zte))


@pytest.mark.parametrize("gas, seed", [(1, 0), (3, 7), (5, 19)])
def test_m0_reproduces_stored_v1_benchmark_exactly(df, X, gas, seed):
    """M0 through the new detector and the unchanged protocol must give the stored v1 per-batch AUROCs."""
    params = json.loads((C.RESULTS_DIR / "tuning.json").read_text())[C.GAS_NAMES[gas]]["Fly model (full)"]["chosen"]
    assert params["beta"] == 0.0
    kw = {k: v for k, v in params.items() if k != "beta"}
    factory = lambda s: FlyDetectorV2(lambda sd: BinaryMemory(), seed=s, **kw)  # noqa: E731
    mine = evaluate(run_detector("M0", factory, df, X, make_split(df, gas, seed)))
    ref = pd.read_csv(C.RESULTS_DIR / "benchmark_metrics.csv", dtype={"batch": str})
    ref = ref[(ref.detector == "Fly model (full)") & (ref.heldout_gas == gas) & (ref.seed == seed)]
    merged = mine.merge(ref, on="batch", suffixes=("", "_v1"))
    assert len(merged) == 11                                # 9 test batches + pooled + B1 reference
    np.testing.assert_allclose(merged["auroc"], merged["auroc_v1"], atol=1e-12)
    np.testing.assert_allclose(merged["fpr_familiar"], merged["fpr_familiar_v1"], atol=1e-12)


def test_v2_detector_update_only_for_adaptive_memories(df, X):
    s = make_split(df, 2, 0)
    sc = FrozenStandardizer().fit(X[s.fit_idx])
    Z = sc.transform(X[s.fit_idx])
    frozen = FlyDetectorV2(lambda sd: RecoveryMemory(delta=0.5, eps=0.01, seed=sd), seed=0).fit(Z)
    with pytest.raises(RuntimeError):
        frozen.update(Z[:5], np.ones(5, bool))
    adaptive = FlyDetectorV2(lambda sd: AdaptiveMemory(seed=sd), seed=0).fit(Z)
    before = adaptive.memory_.w_.copy()
    adaptive.update(Z[:20], np.ones(20, bool))
    assert not np.array_equal(before, adaptive.memory_.w_)
