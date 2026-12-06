"""Prequential runner and adaptive baselines: causality, label independence, gate, frozen equivalence."""
import numpy as np
import pytest

from flyodor.baselines import KNNDetector, MahalanobisDetector
from flyodor.baselines_v2 import AdaptiveKNN, AdaptiveMahalanobis, AdaptiveOCSVM
from flyodor.flymodel_v2 import FlyDetectorV2
from flyodor.memory_v2 import AdaptiveMemory, BinaryMemory
from flyodor.protocol import make_split, run_detector
from flyodor.protocol_v2 import run_prequential

M3 = lambda s: FlyDetectorV2(lambda sd: AdaptiveMemory(delta=0.5, eps=0.01, seed=sd), seed=s)  # noqa: E731
ADAPTIVE = {
    "M3": M3,
    "aKNN": lambda s: AdaptiveKNN(k=1),
    "aKNNcos": lambda s: AdaptiveKNN(k=1, metric="cosine"),
    "aMahal": lambda s: AdaptiveMahalanobis(lam=0.2),
    "aOCSVM": lambda s: AdaptiveOCSVM(nu=0.05, gamma_mult=1.0),
}


@pytest.mark.parametrize("factory", [lambda s: MahalanobisDetector(),
                                     lambda s: FlyDetectorV2(lambda sd: BinaryMemory(), seed=s)])
def test_frozen_detector_gives_identical_results_to_v1_runner(df, X, factory):
    s = make_split(df, 2, 3)
    a = run_detector("x", factory, df, X, s)      # v1 historical runner (scores 2-10 internally, by design)
    b = run_prequential("x", factory, df, X, s)  # guarded: development batches 2-5 only
    dev = np.isin(a.test_batch, (2, 3, 4, 5))
    np.testing.assert_array_equal(a.test_batch[dev], b.test_batch)
    np.testing.assert_array_equal(a.test_scores[dev], b.test_scores)
    assert a.threshold == b.threshold
    np.testing.assert_array_equal(a.b1_novel_scores, b.b1_novel_scores)


@pytest.mark.parametrize("name", list(ADAPTIVE))
def test_prequential_causality_future_batches_cannot_change_past_scores(df, X, name):
    """Corrupting batch 4 changes scores of batches >= 4 at most; batches 2-3 stay identical (dev batches)."""
    s = make_split(df, 5, 0)
    X_bad = X.copy()
    b4 = (df["batch"] == 4).to_numpy()
    X_bad[b4] = X_bad[b4] * 3.0 + 5.0
    r1 = run_prequential(name, ADAPTIVE[name], df, X, s)
    r2 = run_prequential(name, ADAPTIVE[name], df, X_bad, s)
    early = r1.test_batch < 4
    np.testing.assert_array_equal(r1.test_scores[early], r2.test_scores[early])
    assert not np.array_equal(r1.test_scores[r1.test_batch == 4], r2.test_scores[r2.test_batch == 4])


@pytest.mark.parametrize("name", list(ADAPTIVE))
def test_test_labels_never_influence_scores_or_updates(df, X, name):
    """Shuffling the gas labels of every test sample leaves all scores unchanged (dev batches)."""
    s = make_split(df, 3, 1)
    df2 = df.copy()
    test_rows = df2.index[df2["batch"] >= 2]
    df2.loc[test_rows, "gas_id"] = np.random.default_rng(0).permutation(df2.loc[test_rows, "gas_id"].to_numpy())
    r1 = run_prequential(name, ADAPTIVE[name], df, X, s)
    r2 = run_prequential(name, ADAPTIVE[name], df2, X, s)
    np.testing.assert_array_equal(r1.test_scores, r2.test_scores)


def test_gate_is_the_models_own_decision(df, X):
    s = make_split(df, 1, 2)
    r = run_prequential("M3", M3, df, X, s, q_gate=0.5)
    assert r.gate_threshold == pytest.approx(np.quantile(r.calib_scores, 0.5))
    for row in r.monitors:
        pos = r.test_batch == row["batch"]
        assert row["n_gated"] == int((r.test_scores[pos] <= r.gate_threshold).sum())
        assert 0.0 <= row["gate_heldout_frac"] <= 1.0


def test_adaptation_actually_changes_later_scores(df, X):
    s = make_split(df, 1, 0)
    frozen = run_prequential("M2", lambda sd: FlyDetectorV2(
        lambda x: AdaptiveMemory(delta=0.5, eps=0.01, delta_a=1.0, eps_a=0.0, seed=x), seed=sd), df, X, s)
    adapt = run_prequential("M3", M3, df, X, s)
    b2 = frozen.test_batch == 2
    np.testing.assert_array_equal(frozen.test_scores[b2], adapt.test_scores[b2])   # same until first update
    assert not np.array_equal(frozen.test_scores[~b2], adapt.test_scores[~b2])


# ------------------------------------------------------------------ adaptive baselines
@pytest.mark.parametrize("name", ["aKNN", "aKNNcos", "aMahal", "aOCSVM"])
def test_empty_gate_leaves_baseline_unchanged(name):
    rng = np.random.default_rng(0)
    Xtr, y = rng.normal(size=(120, 10)), np.repeat([1, 2, 3], 40)
    probe = rng.normal(size=(30, 10))
    det = ADAPTIVE[name](0).fit(Xtr, y)
    before = det.score(probe)
    det.update(rng.normal(size=(50, 10)), np.zeros(50, bool))
    np.testing.assert_array_equal(before, det.score(probe))


@pytest.mark.parametrize("name", ["aKNN", "aKNNcos", "aMahal", "aOCSVM"])
def test_gated_samples_become_more_familiar(name):
    rng = np.random.default_rng(1)
    Xtr, y = rng.normal(size=(120, 10)), np.repeat([1, 2, 3], 40)
    shifted = rng.normal(loc=1.5, size=(60, 10))          # "drifted" familiar data
    det = ADAPTIVE[name](0).fit(Xtr, y)
    before = det.score(shifted).mean()
    det.update(shifted, np.ones(60, bool))
    assert det.score(shifted).mean() < before


def test_adaptive_knn_starts_identical_to_frozen_knn_and_caps_memory():
    rng = np.random.default_rng(2)
    Xtr, probe = rng.normal(size=(100, 8)), rng.normal(size=(20, 8))
    a, f = AdaptiveKNN(k=3, max_added=25).fit(Xtr), KNNDetector(k=3).fit(Xtr)
    np.testing.assert_array_equal(a.score(probe), f.score(probe))
    a.update(rng.normal(size=(40, 8)), np.ones(40, bool))
    assert len(a.added_) == 25 and len(a.base_) == 100


def test_adaptive_mahalanobis_starts_identical_to_frozen():
    rng = np.random.default_rng(3)
    Xtr, y, probe = rng.normal(size=(90, 6)), np.repeat([1, 2, 3], 30), rng.normal(size=(15, 6))
    np.testing.assert_array_equal(AdaptiveMahalanobis().fit(Xtr, y).score(probe),
                                  MahalanobisDetector().fit(Xtr, y).score(probe))


def test_legacy_runner_refuses_locked_batches_and_bad_order(df, X):
    s = make_split(df, 1, 0)
    with pytest.raises(PermissionError):
        run_prequential("x", lambda sd: MahalanobisDetector(), df, X, s, batches=(2, 6))
    with pytest.raises(ValueError):
        run_prequential("x", lambda sd: MahalanobisDetector(), df, X, s, batches=(3, 2))
    r = run_prequential("x", lambda sd: MahalanobisDetector(), df, X, s)
    assert set(np.unique(r.test_batch)) == {2, 3, 4, 5}
