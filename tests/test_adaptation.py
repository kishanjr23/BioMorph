"""Phase 5 unit tests: controlled adaptive memory, decision logic, batch-causal runner safeguards."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from flyodor.adaptation import (GATED, UNGATED, VARIANTS, AdaptationPolicy, ControlledAdaptiveMemory,
                                make_variant_memory)
from flyodor.adaptive_runner import (LOCKED_BATCHES, Thresholds, calibrate, decide, evaluate_adaptation,
                                     run_batch_causal)
from flyodor.flymodel_v2 import FlyDetectorV2
from flyodor.protocol import make_split


def codes(n, m=100, k=5, seed=0):
    rng = np.random.default_rng(seed)
    c = np.zeros((n, m), bool)
    for i in range(n):
        c[i, rng.choice(m, k, replace=False)] = True
    return c


def trained(**kw):
    return ControlledAdaptiveMemory(**kw).fit(codes(60, seed=1))


# ------------------------------------------------------------------ memory mechanics
def test_scoring_never_changes_state():
    mem = trained(delta=0.5)
    w, step = mem.w_.copy(), mem.step_
    for _ in range(3):
        mem.score(codes(20, seed=2))
    np.testing.assert_array_equal(mem.w_, w)
    assert mem.step_ == step and mem.log_ == []


def test_training_respects_w_min_floor():
    mem = ControlledAdaptiveMemory(delta=0.1, w_min=0.05).fit(codes(200, seed=3))
    assert mem.w_.min() >= 0.05 - 1e-12


def test_frozen_memory_refuses_updates():
    mem = trained(online=False)
    assert not mem.adaptive
    with pytest.raises(RuntimeError):
        mem.update(codes(5), np.ones(5, bool))


def test_update_depresses_only_accepted_cells_with_cap_and_floor():
    mem = trained(delta=0.5, delta_a=0.5, n_cap=2, w_min=0.1, recovery_mode="none")
    mem.w_ = np.ones(100)
    c = np.zeros((4, 100), bool)
    c[:3, 0] = True                                   # 3 accepted hits on cell 0 -> capped at 2
    c[3, 1] = True                                    # cell 1 only in a REJECTED sample
    mem.update(c, np.array([True, True, True, False]))
    assert mem.w_[0] == pytest.approx(0.25) and mem.w_[1] == 1.0
    mem.w_[0] = 0.12
    mem.update(c, np.array([True, True, True, False]))
    assert mem.w_[0] == pytest.approx(0.1)            # floor


@pytest.mark.parametrize("mode, step_recovers", [("none", [False, False, False]),
                                                 ("every_update", [True, True, True]),
                                                 ("periodic", [False, True, False])])
def test_recovery_timing_modes(mode, step_recovers):
    mem = trained(delta=0.5, eps_a=0.5, recovery_mode=mode, recovery_period=2)
    mem.w_ = np.full(100, 0.2)
    nothing = np.zeros((1, 100), bool)
    for expect in step_recovers:
        before = mem.w_.copy()
        mem.update(nothing, np.zeros(1, bool))
        assert (mem.w_ > before).any() == expect


def test_recovery_after_inactivity_only_for_idle_cells():
    mem = trained(delta=0.5, delta_a=1.0, eps_a=0.5, recovery_mode="inactivity", idle_updates=2)
    mem.w_ = np.full(100, 0.2)
    busy = np.zeros((1, 100), bool)
    busy[0, :10] = True                               # cells 0-9 active every update
    for _ in range(3):
        mem.update(busy, np.ones(1, bool))
    assert np.allclose(mem.w_[:10], 0.2)              # never idle -> never recovered
    assert (mem.w_[10:] > 0.2).all()                  # idle for >= 2 updates -> recovered
    entry = mem.log_[-1]
    assert entry["cells_recovered"] == 90 and entry["recovery_gain"] > 0


def test_recovery_is_bounded_by_one():
    mem = trained(delta=0.5, eps_a=1.0, recovery_mode="every_update")
    for _ in range(5):
        mem.update(np.zeros((1, 100), bool), np.zeros(1, bool))
    assert mem.w_.max() <= 1.0


def test_trusted_support_is_exempt_from_recovery_and_buffer_is_bounded():
    mem = ControlledAdaptiveMemory(delta=0.5, eps_a=0.5, use_trusted=True, buffer_size=3,
                                   recovery_mode="every_update").fit(codes(10, seed=4))
    support = mem.trusted_support()
    w_support = mem.w_[support].copy()
    new = codes(5, seed=5)
    mem.update(new, np.ones(5, bool), trust=np.ones(5, bool))
    assert len(mem.buffer_) == 3                      # FIFO cap
    assert (mem.w_[support] <= w_support + 1e-12).all()   # protected cells never recovered


def test_untrusted_samples_never_enter_the_buffer():
    mem = ControlledAdaptiveMemory(delta=0.5, use_trusted=True).fit(codes(10, seed=4))
    mem.update(codes(5, seed=6), np.zeros(5, bool), trust=np.ones(5, bool))   # trust needs accept
    assert len(mem.buffer_) == 0


def test_log_records_accepted_rejected_and_weight_histogram():
    mem = trained(delta=0.5)
    entry = mem.update(codes(10, seed=7), np.r_[np.ones(4, bool), np.zeros(6, bool)])
    assert (entry["n_accepted"], entry["n_rejected"]) == (4, 6)
    assert sum(entry["w_hist"]) == 100
    assert {"frac_silenced", "mean_w", "cells_depressed", "cells_recovered"} <= set(entry)


@pytest.mark.parametrize("kw", [dict(delta=1.0), dict(w_min=1.0), dict(delta_a=0.0), dict(eps_a=2.0),
                                dict(recovery_mode="sometimes"), dict(n_cap=0), dict(idle_updates=0)])
def test_invalid_parameters_rejected(kw):
    with pytest.raises(ValueError):
        ControlledAdaptiveMemory(**kw)


# ------------------------------------------------------------------ decisions
def test_decide_separates_prediction_eligibility_and_trust():
    th = Thresholds(decision=0.5, accept=0.2, trust=0.1)
    s = np.array([0.05, 0.15, 0.3, 0.7])
    elig, acc, trust = decide(s, GATED, th)
    np.testing.assert_array_equal(elig, [True, True, False, False])
    np.testing.assert_array_equal(trust, [True, False, False, False])
    elig_u, acc_u, _ = decide(s, UNGATED, th)
    assert acc_u.all()                                # naive control accepts everything


def test_decide_budget_keeps_most_familiar():
    pol = dataclasses.replace(GATED, max_accept_frac=0.25)
    s = np.array([0.1, 0.0, 0.05, 0.15, 0.9, 0.9, 0.9, 0.9])
    _, acc, _ = decide(s, pol, Thresholds(0.5, 0.2, 0.0))
    np.testing.assert_array_equal(np.flatnonzero(acc), [1, 2])


def test_calibrate_uses_requested_quantiles():
    cal = np.linspace(0, 1, 101)
    th = calibrate(cal, AdaptationPolicy(q_decision=0.95, q_accept=0.8, q_trust=0.5))
    assert (th.decision, th.accept, th.trust) == pytest.approx((0.95, 0.8, 0.5))


def test_variant_table_and_a0_is_binary():
    assert list(VARIANTS) == ["A0 frozen binary", "A1 frozen graded", "A2 online, no recovery (naive)",
                              "A3 online + recovery", "A4 gated + recovery", "A5 gated + recovery + trusted"]
    m = make_variant_memory("A0 frozen binary", delta=0.7, eps=0.1, w_min=0.2).fit(codes(30))
    assert set(np.unique(m.w_)) <= {0.0, 1.0} and not m.adaptive
    assert not VARIANTS["A2 online, no recovery (naive)"][1].gated


# ------------------------------------------------------------------ batch-causal runner on real data
A4 = lambda s: FlyDetectorV2(lambda sd: make_variant_memory("A4 gated + recovery", delta=0.5, seed=sd), seed=s)  # noqa: E731


def test_runner_refuses_locked_batches(df, X):
    s = make_split(df, 1, 0)
    with pytest.raises(PermissionError):
        run_batch_causal("A4", A4, df, X, s, GATED, batches=(2, 3, 6))
    assert LOCKED_BATCHES == (6, 7, 8, 9, 10)


def test_batch_causality_on_dev_batches(df, X):
    s = make_split(df, 2, 0)
    X_bad = X.copy()
    b5 = (df["batch"] == 5).to_numpy()
    X_bad[b5] = X_bad[b5] * 2.0 + 3.0
    r1 = run_batch_causal("A4", A4, df, X, s, GATED)
    r2 = run_batch_causal("A4", A4, df, X_bad, s, GATED)
    early = r1.samples["batch"] < 5
    np.testing.assert_array_equal(r1.samples.loc[early, "score"], r2.samples.loc[early, "score"])


def test_test_labels_never_influence_runs(df, X):
    s = make_split(df, 3, 1)
    df2 = df.copy()
    rows = df2.index[df2["batch"] >= 2]
    df2.loc[rows, "gas_id"] = np.random.default_rng(0).permutation(df2.loc[rows, "gas_id"].to_numpy())
    r1 = run_batch_causal("A4", A4, df, X, s, GATED)
    r2 = run_batch_causal("A4", A4, df2, X, s, GATED)
    pd.testing.assert_frame_equal(r1.samples, r2.samples)


def test_runs_are_isolated_and_reproducible(df, X):
    s = make_split(df, 4, 2)
    a = run_batch_causal("A4", A4, df, X, s, GATED)
    run_batch_causal("A4", A4, df, X, make_split(df, 1, 5), GATED)      # an unrelated run in between
    b = run_batch_causal("A4", A4, df, X, s, GATED)
    pd.testing.assert_frame_equal(a.samples, b.samples)


def test_batch_2_is_identical_for_frozen_and_adaptive_variants(df, X):
    """Batch 2 is scored before any update, so A1 and A4 must agree on it exactly (regression test for
    an evaluation bug that applied the final recalibrated threshold to every batch)."""
    s = make_split(df, 5, 0)
    a1 = lambda sd: FlyDetectorV2(lambda x: make_variant_memory("A1 frozen graded", delta=0.5, seed=x), seed=sd)  # noqa: E731
    r1 = run_batch_causal("A1", a1, df, X, s, GATED)
    r4 = run_batch_causal("A4", A4, df, X, s, GATED)
    novel = (df["gas_id"].to_numpy()[r1.samples["row"]] == 5).astype(int)
    e1, e4 = evaluate_adaptation(r1, novel), evaluate_adaptation(r4, novel)
    b2 = r1.samples["batch"] == 2
    np.testing.assert_array_equal(r1.samples.loc[b2, "pred_novel"], r4.samples.loc[b2, "pred_novel"])
    assert e1.iloc[0]["fpr_familiar"] == e4.iloc[0]["fpr_familiar"]
    assert e1.iloc[0]["detection_rate"] == e4.iloc[0]["detection_rate"]
    assert r4.thresholds.decision == r1.thresholds.decision          # initial thresholds identical
    assert r4.final_thresholds.decision != r4.thresholds.decision    # recalibration moved them later


def test_evaluation_uses_recorded_predictions(df, X):
    s = make_split(df, 1, 3)
    r = run_batch_causal("A4", A4, df, X, s, GATED)
    novel = (df["gas_id"].to_numpy()[r.samples["row"]] == 1).astype(int)
    ev = evaluate_adaptation(r, novel).set_index("batch")
    for b, g in r.samples.groupby("batch"):
        fam = novel[r.samples["batch"].to_numpy() == b] == 0
        assert ev.loc[b, "fpr_familiar"] == pytest.approx(g["pred_novel"].to_numpy()[fam].mean())
        assert (g["pred_novel"] == (g["score"] > g["tau_decision"])).all()


def test_contamination_is_computed_after_the_run(df, X):
    s = make_split(df, 5, 0)
    r = run_batch_causal("A4", A4, df, X, s, GATED)
    novel = (df["gas_id"].to_numpy()[r.samples["row"]] == 5).astype(int)
    ev = evaluate_adaptation(r, novel)
    assert list(ev["batch"]) == [2, 3, 4, 5]
    for row in ev.itertuples():
        g = r.samples[r.samples["batch"] == row.batch]
        acc = g["accepted"].to_numpy()
        nov = novel[r.samples["batch"].to_numpy() == row.batch] == 1
        assert row.accepted_novel == int((acc & nov).sum())


def test_trusted_core_flag_limits_protection_to_the_online_buffer():
    base = codes(10, seed=4)
    with_core = ControlledAdaptiveMemory(delta=0.5, use_trusted=True).fit(base)
    buffer_only = ControlledAdaptiveMemory(delta=0.5, use_trusted=True, trusted_core=False).fit(base)
    np.testing.assert_array_equal(with_core.trusted_support(), base.any(axis=0))   # Phase-5 default unchanged
    assert not buffer_only.trusted_support().any()
    new = codes(4, seed=8)
    buffer_only.update(new, np.ones(4, bool), trust=np.array([True, True, False, False]))
    np.testing.assert_array_equal(buffer_only.trusted_support(), new[:2].any(axis=0))
