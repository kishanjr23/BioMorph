"""Phase 1-3 audit tests: data loading, labels, indexing, splits, preprocessing, encoder.

Each test pins one guarantee the later phases rely on. Facts marked "UCI" are taken from the
dataset page https://archive.ics.uci.edu/dataset/224 (DOI 10.24432/C5RP6W).
"""
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from flyodor import config as C
from flyodor.data import _parse_line
from flyodor.encoder import SparseKCEncoder
from flyodor.preprocess import FrozenStandardizer
from flyodor.protocol import check_no_leakage, make_split

SRC = Path(__file__).resolve().parents[1] / "src"


# ------------------------------------------------------------------ Phase 1: data
def test_gas_label_mapping_matches_uci():
    # UCI: "1: Ethanol; 2: Ethylene; 3: Ammonia; 4: Acetaldehyde; 5: Acetone; 6: Toluene"
    assert C.GAS_NAMES == {1: "Ethanol", 2: "Ethylene", 3: "Ammonia", 4: "Acetaldehyde",
                           5: "Acetone", 6: "Toluene"}


def test_feature_layout_is_sensor_major_in_uci_order():
    # UCI: dR_1, |dR|_1, EMAi0.001_1, EMAi0.01_1, EMAi0.1_1, EMAd0.001_1, EMAd0.01_1, EMAd0.1_1, dR_2, ...
    assert C.FEATURE_KINDS == ["dR", "dR_norm", "EMAi_0.001", "EMAi_0.01", "EMAi_0.1",
                               "EMAd_0.001", "EMAd_0.01", "EMAd_0.1"]
    assert C.FEATURE_NAMES[0] == "S01_dR" and C.FEATURE_NAMES[8] == "S02_dR"
    assert C.FEATURE_NAMES[127] == "S16_EMAd_0.1" and len(set(C.FEATURE_NAMES)) == 128


def test_batch_months_match_uci():
    # UCI: batch 2 = months 3, 4, 8, 9, 10; batch 9 = months 24 and 30 (not contiguous ranges)
    assert C.BATCH_MONTHS[2] == "3-4, 8-10" and C.BATCH_MONTHS[9] == "24, 30"
    assert C.BATCH_MONTHS[1] == "1-2" and C.BATCH_MONTHS[10] == "36"


def test_loader_matches_independent_raw_parse(df):
    """Re-read every raw line with a separate minimal parser and compare value for value."""
    X = df[C.FEATURE_NAMES].to_numpy()
    labels, rows, batches = [], [], []
    for b in range(1, C.N_BATCHES + 1):
        for line in (C.RAW_DIR / f"batch{b}.dat").read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            assert [int(t.split(":")[0]) for t in parts[1:]] == list(range(1, 129))
            labels.append(int(parts[0]))
            rows.append([float(t.split(":")[1]) for t in parts[1:]])
            batches.append(b)
    assert len(rows) == C.EXPECTED_TOTAL_SAMPLES == len(df)
    np.testing.assert_array_equal(np.array(rows), X)
    np.testing.assert_array_equal(np.array(labels), df["gas_id"].to_numpy())
    np.testing.assert_array_equal(np.array(batches), df["batch"].to_numpy())
    # row_in_batch is a 0-based position inside each batch file
    for b in range(1, C.N_BATCHES + 1):
        r = df.loc[df["batch"] == b, "row_in_batch"].to_numpy()
        np.testing.assert_array_equal(r, np.arange(len(r)))


def test_feature_order_is_confirmed_by_the_data(df):
    """Rising-phase EMA features are positive, decaying-phase ones negative, and their magnitude
    grows with alpha. A column shift would break this pattern."""
    med = {}
    for kind in C.FEATURE_KINDS:
        v = df[[f"S{s:02d}_{kind}" for s in range(1, 17)]].to_numpy()
        med[kind] = np.median(v)
        if kind.startswith("EMAi"):
            assert (v > 0).mean() > 0.99, kind
        if kind.startswith("EMAd"):
            assert (v < 0).mean() > 0.99, kind
    assert med["EMAi_0.001"] < med["EMAi_0.01"] < med["EMAi_0.1"]
    assert med["EMAd_0.001"] > med["EMAd_0.01"] > med["EMAd_0.1"]


def test_toluene_gap_identifies_label_6(df):
    # UCI-documented sampling gap: toluene (label 6) is absent from batches 3-5 only
    ct = df[df["gas_id"] == 6].groupby("batch").size().reindex(range(1, 11), fill_value=0)
    assert list(ct[ct == 0].index) == [3, 4, 5]


VALID = "1 " + " ".join(f"{i}:{i}.5" for i in range(1, 129))


def test_parser_accepts_a_valid_line():
    label, conc, x = _parse_line(VALID)
    assert label == 1 and np.isnan(conc) and x[0] == 1.5 and x[127] == 128.5


@pytest.mark.parametrize("bad, msg", [
    (VALID.replace("1:1.5", "0:1.5"), "outside"),              # index 0 would hit x[-1]
    (VALID.replace("128:128.5", "129:128.5"), "outside"),
    (VALID.replace("2:2.5", "1:2.5"), "duplicate"),
    (VALID.replace(" 128:128.5", ""), "expected 128"),
    ("9" + VALID[1:], "unknown gas"),
])
def test_parser_rejects_malformed_lines(bad, msg):
    with pytest.raises(ValueError, match=msg):
        _parse_line(bad)


# ------------------------------------------------------------------ Phase 1: chronological split
@pytest.mark.parametrize("gas", C.PRIMARY_HELDOUT_GASES)
def test_every_split_used_in_the_benchmark_is_leak_free(df, gas):
    batch, gid = df["batch"].to_numpy(), df["gas_id"].to_numpy()
    b1_familiar = np.flatnonzero((batch == 1) & (gid != gas))
    for seed in range(C.N_SEEDS):
        s = make_split(df, gas, seed)
        check_no_leakage(df, s)
        np.testing.assert_array_equal(np.sort(np.r_[s.fit_idx, s.calib_idx]), b1_familiar)
        np.testing.assert_array_equal(s.test_idx, np.flatnonzero(batch >= 2))
        assert not np.isin(np.flatnonzero((batch == 1) & (gid == gas)), np.r_[s.fit_idx, s.calib_idx]).any()


# ------------------------------------------------------------------ Phase 2: preprocessing / PNs
def test_standardizer_statistics_come_only_from_fit_rows(df, X):
    s = make_split(df, 4, 0)
    sc = FrozenStandardizer().fit(X[s.fit_idx])
    np.testing.assert_allclose(sc.mean_, X[s.fit_idx].mean(axis=0))
    np.testing.assert_allclose(sc.std_, X[s.fit_idx].std(axis=0))
    X2 = X.copy()
    X2[s.test_idx] *= 50.0                                     # change every future value
    sc2 = FrozenStandardizer().fit(X2[s.fit_idx])
    np.testing.assert_array_equal(sc.mean_, sc2.mean_)
    before = X.copy()
    sc.transform(X)
    np.testing.assert_array_equal(X, before)                   # transform does not mutate input


def test_standardizer_refuses_to_transform_before_fit():
    with pytest.raises(RuntimeError):
        FrozenStandardizer().transform(np.zeros((2, 3)))


# ------------------------------------------------------------------ Phase 3: KC encoder
def _w_digest(seed: int) -> str:
    return hashlib.sha256(SparseKCEncoder(128, seed=seed).W.tobytes()).hexdigest()


def test_projection_is_reproducible_across_fresh_processes():
    """Same seed -> byte-identical wiring in a new interpreter (no hidden global RNG state)."""
    code = (f"import sys, hashlib; sys.path.insert(0, r'{SRC}'); "
            "from flyodor.encoder import SparseKCEncoder; "
            "print(hashlib.sha256(SparseKCEncoder(128, seed=3).W.tobytes()).hexdigest())")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == _w_digest(3)
    assert _w_digest(3) != _w_digest(4)


@pytest.mark.parametrize("n_kc, frac, k", [(2000, 0.02, 40), (2000, 0.05, 100), (2000, 0.10, 200),
                                           (128, 0.05, 6), (500, 0.01, 5)])
def test_number_of_active_cells_matches_requested_sparsity(n_kc, frac, k):
    enc = SparseKCEncoder(128, n_kc=n_kc, active_frac=frac, seed=0)
    assert enc.k == k
    codes = enc.encode(np.random.default_rng(1).normal(size=(50, 128)))
    np.testing.assert_array_equal(codes.sum(axis=1), k)


def test_real_data_codes_are_exactly_k_sparse(df, X):
    b1 = (df["batch"] == 1).to_numpy()
    Z = FrozenStandardizer().fit(X[b1]).transform(X)
    codes = SparseKCEncoder(128, seed=0).encode(Z)
    np.testing.assert_array_equal(codes.sum(axis=1), 100)       # every one of 13,910 samples
    assert codes.mean() == pytest.approx(0.05)


def test_code_is_invariant_to_positive_scaling_of_the_input():
    """Top-k on W z ranks drives, so multiplying z by c > 0 selects the same cells. The report's
    interpretation (fly model behaves like cosine similarity) rests on this property."""
    enc = SparseKCEncoder(128, seed=2)
    Z = np.random.default_rng(3).normal(size=(40, 128))
    for c in (0.01, 0.5, 3.0, 250.0):
        np.testing.assert_array_equal(enc.encode(Z), enc.encode(c * Z))


def test_wiring_inputs_are_distinct_per_cell():
    W = SparseKCEncoder(128, conn_per_kc=7, seed=5).W
    assert set(np.unique(W)) == {0.0, 1.0}
    np.testing.assert_array_equal((W > 0).sum(axis=1), 7)       # 7 distinct inputs, none repeated
