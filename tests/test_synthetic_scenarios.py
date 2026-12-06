"""Phase 5 synthetic scenarios (true time order, per-sample test-then-update).

Worlds and streams are fixed by seed. Assertions carry margins around behaviour observed during design
exploration (docs/PHASE5_ADAPTATION_DESIGN.md, Section 5); they encode the safeguards, not a performance claim
on real data.
"""
import numpy as np
import pytest

from flyodor import synthetic as S
from flyodor.adaptation import VARIANTS, make_variant_memory
from flyodor.adaptive_runner import calibrate, run_stream
from flyodor.flymodel_v2 import FlyDetectorV2

A1, A2, A3, A4, A5 = (list(VARIANTS)[i] for i in (1, 2, 3, 4, 5))
WORLD = S.make_world(seed=1)


def build(name, period=200, **over):
    rng = np.random.default_rng(0)
    Xtr, _, _ = S.stream(WORLD, 300, rng)
    Xca, _, _ = S.stream(WORLD, 150, rng)
    o = {} if name in (list(VARIANTS)[0], A1) else dict(
        recovery_mode=("none" if name == A2 else "periodic"), recovery_period=period, **over)
    det = FlyDetectorV2(lambda sd: make_variant_memory(name, delta=0.5, seed=sd, **o), seed=0,
                        n_kc=1000, conn=7, active_frac=0.05).fit(Xtr)
    pol = VARIANTS[name][1]
    return det, pol, calibrate(det.score(Xca), pol), Xca


def run(name, X, **over):
    det, pol, th, Xca = build(name, **over)
    return det, run_stream(det, X, pol, th, Z_calib=Xca, recalibrate_every=50).samples


def drift_stream(kind, offset=1.0, n=1600, novel_frac=0.1, seed=5):
    X, cls, t = S.stream(WORLD, n, np.random.default_rng(seed), novel_frac=novel_frac, kind=kind, offset=offset)
    return X, cls == WORLD.n_familiar, t


# 1. gradual drift --------------------------------------------------------------------------
def test_gradual_drift_gated_adaptation_tracks_familiar_without_contamination():
    X, nov, t = drift_stream("gradual")
    late = t > 0.75
    _, frozen = run(A1, X)
    _, gated = run(A4, X)
    assert frozen.pred_novel[late & ~nov].mean() > 0.9           # frozen memory loses familiar gases
    assert gated.pred_novel[late & ~nov].mean() < 0.6            # gated adaptation keeps many familiar
    assert gated.pred_novel[late & nov].mean() > 0.95            # ...while still detecting the novel class
    assert (gated.accepted & nov).sum() == 0                     # and never learning it


# 2. abrupt drift ---------------------------------------------------------------------------
def test_abrupt_drift_is_refused_not_absorbed():
    X, nov, t = drift_stream("abrupt")
    _, gated = run(A4, X)
    _, naive = run(A2, X)
    before, after = t < 0.45, t > 0.55
    assert gated.accepted[before].mean() > 0.4
    assert gated.accepted[after].mean() < 0.1                    # a step change looks novel -> no learning
    assert (gated.accepted & nov).sum() == 0
    assert naive.accepted.all()                                  # negative control learns everything


# 3. repeated familiar observations ---------------------------------------------------------
def test_repeated_familiar_observation_stays_familiar_and_respects_floor():
    det, pol, th, Xca = build(A4, w_min=0.05)
    # a typical familiar observation (the class prototype) presented 40 times. Note (design log): a floor
    # w_min > 0 lifts all scores to >= w_min, compressing the familiar/novel score range.
    x = WORLD.prototypes[:1].repeat(40, axis=0)
    r = run_stream(det, x, pol, th, Z_calib=Xca, recalibrate_every=10**6).samples
    assert not r.pred_novel.any()
    assert np.all(np.diff(r.score.to_numpy()) <= 1e-12)          # never becomes less familiar
    assert det.memory_.w_.min() >= 0.05 - 1e-12


# 4. a genuinely novel observation ----------------------------------------------------------
def test_single_novel_observation_is_flagged_and_not_learned():
    det, pol, th, Xca = build(A4, period=10**6)
    x = S.sample(WORLD, np.array([WORLD.n_familiar]), np.zeros(1), np.random.default_rng(4))
    w_before = det.memory_.w_.copy()
    r = run_stream(det, x, pol, th, Z_calib=Xca, recalibrate_every=10**6).samples
    assert r.pred_novel.iloc[0] and not r.accepted.iloc[0]
    np.testing.assert_array_equal(det.memory_.w_, w_before)


# 5. repeated novel observations ------------------------------------------------------------
def test_repeated_novel_observations_never_become_familiar_when_gated():
    x = S.sample(WORLD, np.full(150, WORLD.n_familiar), np.zeros(150), np.random.default_rng(6))
    _, gated = run(A4, x)
    _, naive = run(A2, x)
    assert gated.pred_novel.all() and not gated.accepted.any()
    first, last = naive.pred_novel.iloc[:20].mean(), naive.pred_novel.iloc[-20:].mean()
    assert first > 0.9 and last < first - 0.5                    # naive control habituates to it


# 6. catastrophic forgetting ----------------------------------------------------------------
def test_absent_familiar_class_is_still_familiar_on_return():
    rng = np.random.default_rng(7)
    Xa, _, _ = S.stream(WORLD, 1200, rng, familiar=(0, 1), novel_frac=0.1)
    Xb, _, _ = S.stream(WORLD, 200, rng, familiar=(2,))
    X = np.vstack([Xa, Xb])
    for name in (A4, A5):
        _, r = run(name, X, eps_a=0.05, period=20)               # deliberately fast recovery
        assert r.pred_novel.iloc[1200:].mean() < 0.2, name


# 7. memory saturation ----------------------------------------------------------------------
def test_gating_prevents_saturation_growth_that_naive_updating_causes():
    X, _, _ = drift_stream("none", novel_frac=0.2, seed=9)
    det_g, _ = run(A4, X)
    det_n, _ = run(A2, X)
    start = build(A4)[0].memory_.state_summary()["frac_silenced"]
    assert det_g.memory_.state_summary()["frac_silenced"] <= start + 0.03
    assert det_n.memory_.state_summary()["frac_silenced"] >= start + 0.05


# 8. novelty contamination ------------------------------------------------------------------
@pytest.mark.parametrize("name, max_cont", [(A4, 0.01), (A5, 0.01)])
def test_gated_contamination_is_negligible(name, max_cont):
    X, nov, _ = drift_stream("none", novel_frac=0.2, seed=9)
    _, r = run(name, X)
    acc = r.accepted.to_numpy()
    assert (acc & nov).sum() / max(acc.sum(), 1) <= max_cont
    assert r.pred_novel[nov].mean() > 0.95


def test_naive_contamination_equals_novel_share():
    X, nov, _ = drift_stream("none", novel_frac=0.2, seed=9)
    _, r = run(A3, X)
    acc = r.accepted.to_numpy()
    assert (acc & nov).sum() / acc.sum() == pytest.approx(nov.mean(), abs=1e-12)


# 9. recovery after inactivity --------------------------------------------------------------
def test_unused_cells_recover_during_inactivity():
    det, pol, th, _ = build(A4, period=1, eps_a=0.1)
    mem = det.memory_
    used = mem.w_ < 0.5
    before = mem.w_[used].mean()
    nothing = np.zeros((10, mem.w_.size), bool)
    for _ in range(10):
        mem.update(nothing[:1], np.zeros(1, bool))
    assert mem.w_[used].mean() > before + 0.2
    assert sum(e["cells_recovered"] for e in mem.log_) > 0
