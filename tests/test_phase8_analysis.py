"""Phase 8 tests for paired inference and the one-attempt locked benchmark guard."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flyodor import bench_registry as BR
from flyodor import benchmark_analysis as BA
from flyodor.stats import stratified_weights, weighted_auc


def test_shared_bootstrap_matches_explicit_two_level_reference():
    novel = np.array([0, 0, 1, 1], dtype=bool)
    scores = np.array([[0, 0.5, 0.5, 1], [0, 1, 1, 0]], dtype=float)
    predictions = scores > 0.5
    paired_scores = np.repeat(scores[:, None, :], 2, axis=1)
    paired_pred = np.repeat(predictions[:, None, :], 2, axis=1)
    actual = BA.bootstrap([(1, 4, novel, paired_scores, paired_pred)], (1,), (4,), 2, 2,
                          replicates=50, seed=3)
    rng = np.random.default_rng(3)
    seeds = rng.multinomial(2, [0.5, 0.5], size=50) / 2
    weights = stratified_weights(rng, [np.flatnonzero(~novel), np.flatnonzero(novel)], 4, 50)
    fpr = weights[:, :2] @ predictions[:, :2].T / 2
    tpr = weights[:, 2:] @ predictions[:, 2:].T / 2
    auc = np.column_stack([weighted_auc(candidate, novel, weights) for candidate in scores])
    expected = np.stack([(m * seeds).sum(axis=1) for m in (auc, (tpr + 1 - fpr) / 2, fpr, tpr)])
    np.testing.assert_allclose(actual[0], expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(actual[0], actual[1])


def test_inference_covers_families_and_requires_both_endpoints_and_no_flags():
    names = [s.name for s in BR.specs()]
    points = {name: {"auroc": 0.6, "balanced_accuracy": 0.55, "fpr": 0.35, "tpr": 0.45,
                     "pred_novel_rate": 0.4} for name in names}
    points[BA.A4].update({"auroc": 0.8, "balanced_accuracy": 0.7, "fpr": 0.2, "tpr": 0.6})
    draws = np.repeat(np.array([[points[n][m] for m in BA.METRICS] for n in names])[:, :, None],
                      BA.REPLICATES, axis=2)
    table, summary = BA.inference(names, points, draws, confirmatory=True)
    assert summary["primary_comparisons"] == 5 and summary["secondary_comparisons"] == 11
    assert summary["supports_architectural_advantage"]
    c1 = table[table["family"] == "F1"]
    assert c1["supports_fpr_gain"].all() and c1["supports_joint_advantage"].all()
    points[BA.A4]["n_gases_flag_rejects_novelty"] = 1
    table, summary = BA.inference(names, points, draws, confirmatory=True)
    assert not summary["supports_architectural_advantage"]
    assert not table[table["family"] == "F1"]["supports_fpr_gain"].any()
    dev, summary = BA.inference(names, points, draws, confirmatory=False)
    assert not summary["supports_architectural_advantage"]
    assert not dev.loc[dev["family"] == "F1", "supports_joint_advantage"].any()


def test_no_joint_claim_when_endpoints_disagree():
    names = (BA.A4, "aKC-NN [gated]")
    points = {names[0]: {"auroc": 0.8, "balanced_accuracy": 0.55, "fpr": 0.5, "tpr": 0.6,
                         "pred_novel_rate": 0.5},
              names[1]: {"auroc": 0.6, "balanced_accuracy": 0.6, "fpr": 0.4, "tpr": 0.6,
                         "pred_novel_rate": 0.5}}
    draws = np.repeat(np.array([[points[n][m] for m in BA.METRICS] for n in names])[:, :, None],
                      BA.REPLICATES, axis=2)
    row = BA.inference(names, points, draws, confirmatory=True)[0].iloc[0]
    assert row["p_iut_holm"] == 1 and not row["supports_joint_advantage"] and not row["supports_reverse_advantage"]


def load_driver(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import run_benchmark_v2
    return run_benchmark_v2


def test_locked_reservation_is_exclusive_even_after_interruption(tmp_path, monkeypatch):
    drv = load_driver(monkeypatch)
    monkeypatch.setattr(drv, "git_commit", lambda: "commit")
    drv.reserve_locked(tmp_path, "first", "frozen")
    assert (tmp_path / "ATTEMPT.json").exists()
    with pytest.raises(SystemExit, match="already reserved"):
        drv.reserve_locked(tmp_path, "second", "frozen")


@pytest.mark.parametrize("overrides", [{"seeds": 2}, {"gases": [1, 2]}, {"detectors": ["KC-NN"]},
                                       {"dev_start_batch": 4}])
def test_locked_grid_rejects_partial_or_development_override(monkeypatch, overrides):
    drv = load_driver(monkeypatch)
    args = SimpleNamespace(**({"seeds": 20, "gases": list(range(1, 6)), "detectors": None,
                              "dev_start_batch": None} | overrides))
    with pytest.raises(SystemExit, match="all 23 detectors"):
        drv.verify_locked_spec(args, {}, "hash")
