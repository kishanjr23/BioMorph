"""Safeguards for Phase 7 nested selection and the frozen settings interface."""
from dataclasses import replace

import pandas as pd
import pytest

from flyodor import bench_registry as BR
from flyodor import config as C
from flyodor import phase7 as P
from flyodor.adaptive_runner import DEV_BATCHES
from flyodor.data import load_batch


@pytest.fixture(scope="module")
def development():
    return pd.concat([load_batch(b) for b in (C.TRAIN_BATCH, *DEV_BATCHES)], ignore_index=True)


@pytest.mark.parametrize("outer", C.PRIMARY_HELDOUT_GASES)
def test_nested_folds_exclude_outer_gas_and_locked_batches(development, outer):
    data, _, folds = P.outer_data(development, outer)
    assert outer not in set(data["gas_id"])
    assert {s.heldout_gas for s in folds} == set(C.PRIMARY_HELDOUT_GASES) - {outer}
    for split in folds:
        fit, calib, validation = (data.iloc[rows] for rows in (split.fit_idx, split.calib_idx, split.test_idx))
        assert set(fit["batch"]) == set(calib["batch"]) == {C.TRAIN_BATCH}
        assert not set(fit.index) & set(calib.index)
        assert split.heldout_gas not in set(fit["gas_id"]) | set(calib["gas_id"])
        assert set(validation["batch"]) == set(DEV_BATCHES)
        for _, batch in validation.groupby("batch"):
            assert set(batch["gas_id"].eq(split.heldout_gas)) == {False, True}

    contaminated = development.copy()
    contaminated.loc[0, "batch"] = 6
    with pytest.raises(ValueError, match="batches 1-5"):
        P.outer_data(contaminated, outer)


def test_exhaustive_grids_and_pair_setting_resolution():
    by_name = {s.name: s for s in BR.specs()}
    grids = P.fixed_grids()
    assert set(grids) | {P.FLY_KEY} == {BR.tuning_key(s) for s in by_name.values()}
    assert len(grids["aOCSVM [gated]"]) == len(grids["aKC-NN [gated]"]) == P.BUDGET
    assert {c["online"]["buffer"] for c in grids["aKC-NN [gated]"]} == {100, 250, 500, 1000}
    cfg = {"gases": {"Ethanol": {"detectors": {
        "KC-NN": grids["KC-NN"][-1],
        "aKC-NN [gated]": grids["aKC-NN [gated]"][3],
        P.FLY_KEY: P.fly_setting(P.ENCODERS[-1], {"delta": 0.95, "w_min": 0.05}, q_accept=0.5),
    }}}}
    kc, _ = BR.configured(by_name["KC-NN"], cfg, 1)
    gated, gp = BR.configured(by_name["aKC-NN [gated]"], cfg, 1)
    naive, np = BR.configured(by_name["aKC-NN [naive]"], cfg, 1)
    assert kc(0).det.active_frac != gated(0).det.active_frac
    assert vars(gated(0).det) == vars(naive(0).det) and gated(0).max_added == naive(0).max_added == 100
    assert gp.gated and replace(gp, gated=False) == np and gp.q_accept == 0.5
    for name in [n for n in by_name if n.startswith(("Fly A2 ", "Fly A3 ", "Fly A4 ", "Fly A5 "))]:
        build, policy = BR.configured(by_name[name], cfg, 1)
        assert build(0).active_frac == P.ENCODERS[-1]["active_frac"] and policy.q_accept == 0.5


def test_ranking_and_staged_budget(monkeypatch):
    def predetermined(members, params, *_):
        scores = {spec.name: [] for spec in members}
        return scores, {"auroc": 0.6, "balanced_accuracy": 0.5}

    monkeypatch.setattr(P, "score_candidate", predetermined)
    members = [s for s in BR.specs() if BR.tuning_key(s) == P.FLY_KEY]
    record = P.tune_group(P.FLY_KEY, members, None, None, None)
    assert record["selected_id"] == 0
    assert len(record["candidates"]) == P.BUDGET
    assert {r["stage"] for r in record["candidates"]} == {
        "encoder", "training_memory", "online_gate", "depression_cap", "mixed"}
    assert sorted(record["counts"].values()) == [1, 1, P.BUDGET, P.BUDGET]
    selected = P.best([{"id": 0, "objective": {"auroc": 0.7, "balanced_accuracy": 0.5}},
                       {"id": 1, "objective": {"auroc": 0.7, "balanced_accuracy": 0.6}},
                       {"id": 2, "objective": {"auroc": 0.6, "balanced_accuracy": 0.9}},
                       {"id": 3, "objective": None}])
    assert selected["id"] == 1

