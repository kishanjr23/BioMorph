# Technical audit: Phases 1–3, before restarting Phase 4

**Verdict:** the Phase 1–3 pipeline (data loading, chronological splitting, preprocessing, the projection-neuron
representation, the sparse Kenyon-cell projection, winner-take-all activation and the encoder diagnostics) is
**computationally correct and leak-free**. The audit found one documentation error (batch months) and one
robustness weakness (a permissive parser); both are fixed and covered by tests. No computed result changes.
Several repository-hygiene problems were found and are **documented, not changed**, because fixing them
safely needs a team decision.

| | |
|---|---|
| Audit date | 2026-11-27 |
| Audited commit | `4f240bb8` "Initial Commit" (`master`, pushed to `origin/master`) |
| Checkpoint | annotated tag `checkpoint/pre-phase4-restart` on `4f240bb8` (local, not pushed) |
| Development branch | `experiment/adaptive-mushroom-body-v2` (created from the checkpoint) |
| Tests | 53 → **81 passing** (28 new audit tests in `tests/test_phase123_audit.py`) |

---

## 1. Repository state

```
BIO-EL/
├── src/flyodor/   config, data, preprocess, protocol, encoder        (Phases 1–3)
│                  baselines, metrics, memory, flymodel, registry,    (Phases 2, 4–5)
│                  stats
├── scripts/       validate_data, encoder_diagnostics                 (Phases 1, 3)
│                  run_baselines (superseded), run_week4, run_week5   (Phases 2, 4, 5)
├── tests/         test_protocol, test_encoder, test_flymodel, test_stats, test_phase123_audit
├── app/           Streamlit dashboard (9 pages)
├── report/        Word report generator + BT232TD_EL_Report.docx/.pdf
├── results/       metrics, tuning, bootstrap outputs, figures (v1 experiment)
├── data/raw/      UCI dataset (zip + 10 extracted batch files)
└── .venv/         Python environment  ← tracked in git (see R1)
```

Git: a single commit on `master`, already pushed to `github.com/kishanjr23/BioMorph`. No `.gitignore`.
23,277 tracked files, of which ~23,190 are inside `.venv/`; the packed history is **355.9 MiB**.

---

## 2. Verified components

| Component | Files | Verdict | Evidence |
|---|---|---|---|
| Dataset loading | `data.py` | Correct; **hardened** (D2) | Independent re-parse of all 13,910 lines: every line has indices 1..128 in order; loader values equal raw text exactly (max diff 0.0); labels and batch order identical |
| Gas labels | `config.GAS_NAMES` | Correct | Matches UCI ("1: Ethanol; 2: Ethylene; 3: Ammonia; 4: Acetaldehyde; 5: Acetone; 6: Toluene"); cross-checked by the UCI toluene gap (label 6 absent from batches 3–5 only) |
| Feature indexing and order | `config.FEATURE_NAMES` | Correct | 1-based indices mapped to 0-based columns; sensor-major layout per UCI; confirmed from the data: EMAi columns 100% positive, EMAd 100% negative, magnitudes rising with α (medians 3.5 → 6.5 → 9.8) |
| Batch months | `config.BATCH_MONTHS` | **Fixed** (D1) | UCI: batch 2 = months 3, 4, 8, 9, 10; batch 9 = months 24, 30 |
| Integrity validation | `data.validate`, `scripts/validate_data.py` | Correct | 9/9 checks pass (counts, batches, 128 features, no NaN/inf, 6 labels, no duplicates, toluene gap, primary gases in every batch) |
| Chronological split | `protocol.make_split`, `check_no_leakage` | Correct | All 100 splits used in the benchmark (5 gases × 20 seeds) tested: fit ∪ calib = Batch-1 familiar samples exactly; test = all of Batches 2–10; withheld gas's Batch-1 samples never in fit/calib |
| Preprocessing / PN representation | `preprocess.FrozenStandardizer` | Correct | Statistics equal those of the fit rows; unchanged when every future value is altered; `transform` never mutates its input; refuses to transform before `fit` |
| Sparse random projection | `encoder.SparseKCEncoder` | Correct | Binary W with exactly `conn_per_kc` distinct inputs per KC; seeded generator only; **byte-identical wiring in a fresh process** (SHA-256 compared) |
| Winner-take-all | `SparseKCEncoder.encode` | Correct | Exactly k active for every one of the 13,910 real samples; winners are the k largest drives; code unchanged under positive scaling of the input |
| Sparsity calculation | `k = round(active_frac · n_kc)` | Correct | k = 40 / 100 / 200 for 2 / 5 / 10% of 2,000 and k = 6 for the 128-cell ablation; real-data activity exactly 5.0% |
| Encoder diagnostics | `scripts/encoder_diagnostics.py` | Correct, with caveat C1 | Recomputed quantities agree with their definitions; outputs in `results/encoder_*` |

### Leakage checklist

| Risk | Status | How verified |
|---|---|---|
| Data leakage from future batches | **None** | Leak-free split test over all 100 splits; corrupting every Batch 2–10 value leaves thresholds and tuning unchanged (existing tests) |
| Normalisation fitted on future batches | **None in any evaluation path** | Call-site audit below |
| Incorrect dataset indexing | **None** | Raw re-parse equality; `row_in_batch` = file position |
| Incorrect gas labels | **None** | UCI mapping + toluene-gap cross-check |
| Non-reproducible random projections | **None** | Cross-process SHA-256 test; Week-5 re-scoring reproduced Week-4 AUROC with difference 0.0 |
| Incorrect sparsity calculations | **None** | Exact-k tests on synthetic and all real samples |
| Invalid training/test separation | **None** | Split tests above |
| Hidden use of test labels | **None** | Labels enter only through (a) class means of *training* rows in the Mahalanobis baseline, (b) stratification of the Batch-1 split, (c) evaluation; detectors' `score()` never receives labels |

**Every place a standardiser is fitted:**

| Call site | Fitted on | Used for | OK? |
|---|---|---|---|
| `protocol.run_detector` | `split.fit_idx` (70% of Batch-1 familiar) | all benchmark scores | Yes |
| `registry.inner_auroc` | 70% of Batch-1 familiar, minus the pseudo-novel gas | hyperparameter tuning | Yes |
| dashboard `fit_fly_demo` | `split.fit_idx` | Familiarity demo | Yes |
| dashboard `get_standardized` | all of Batch 1 (all gases) | Drift, Samples, Encoder pages (display only) | Yes; never used for scores |
| `encoder_diagnostics.py` | all of Batch 1 | descriptive diagnostics | Yes, see C1 |

**Caveat C1 (descriptive only).** The encoder diagnostics standardise with all of Batch 1, so the Batch-1
leave-one-out nearest-neighbour value includes each left-out sample in the scaling statistics. This slightly
flatters the Batch-1 number only; no benchmark or statistical result uses it.

---

## 3. Problems found

### Fixed in this branch (uncommitted)

| ID | Problem | Impact | Fix | Tests |
|---|---|---|---|---|
| D1 | `BATCH_MONTHS` showed batch 2 as "3-10" and batch 9 as "24-30"; UCI lists months 3, 4, 8, 9, 10 and 24, 30 | Wrong labels in dashboard and report (no computation uses them) | `config.py`; report table corrected and report rebuilt | `test_batch_months_match_uci` |
| D2 | `_parse_line` was permissive: index 0 silently wrote the **last** feature (`x[-1]`), a duplicate index overwrote, an unknown label failed later | None on the current files (verified), but a corrupted file would load silently | Strict parser: exactly 128 features, indices 1..128 once each, known label; errors name file and line | `test_parser_rejects_malformed_lines` (5 cases), `test_parser_accepts_a_valid_line` |

### Documented, not changed (need a decision)

| ID | Problem | Risk | Recommendation |
|---|---|---|---|
| R1 | `.venv/` (~23,190 files) is tracked; history is 355.9 MiB | Slow clones; Windows-only binaries in the repo | Add `.venv/` to `.gitignore` and untrack **on `master` with the team's agreement**. Warning: if it is untracked only on this branch, `git switch` from `master` to the branch will **delete the local `.venv`**. Removing it from history needs a history rewrite (`git filter-repo`), which is destructive and was not done |
| R2 | `__pycache__/*.pyc` tracked (11 files) | Noise in diffs | Untrack and ignore (safe: regenerated automatically) |
| R3 | `results/benchmark_scores.npz` is 63 MB | Above GitHub's 50 MB warning; regenerable in ~14 min | Do not track large score caches for v2 (ignore or Git LFS) |
| R4 | Dataset tracked twice (zip and extracted files, ~33 MB) | Size only | Keep one form (CC BY 4.0 permits redistribution) |
| R5 | A root-level `.docx` export duplicates the report | Confusion | Move to `report/` or remove after confirming it is not needed |
| R6 | The shared online report still shows the old batch months | Inconsistent with Word report | Correct, or retire the online copy |
| R7 | UCI does not state that rows *within* a batch are in time order | Matters for any online/adaptive Phase 4 | Adapt at **batch granularity**, never row order, unless row order is verified |

---

## 4. Files to retain, modify or replace for Phase 4 v2

| File | Phase | Action | Reason |
|---|---|---|---|
| `src/flyodor/config.py`, `data.py`, `preprocess.py`, `encoder.py` | 1–3 | **Retain** | Verified; v2 builds on them |
| `src/flyodor/protocol.py` (`make_split`, `check_no_leakage`, `run_detector`) | 1, 2 | **Retain**; *extend* | Frozen protocol stays as the reference; add a separate adaptive (prequential) runner rather than editing `run_detector` |
| `src/flyodor/metrics.py`, `stats.py` | 2, 5 | **Retain** | Generic and tested |
| `src/flyodor/baselines.py` | 2 | **Retain**; *extend* | Add adaptive counterparts for a fair comparison |
| `scripts/validate_data.py`, `encoder_diagnostics.py` | 1, 3 | **Retain** | Verified |
| `tests/test_protocol.py`, `test_encoder.py`, `test_stats.py`, `test_phase123_audit.py` | 1–5 | **Retain** | Guard the foundation |
| `src/flyodor/memory.py` | 4 | **Replace** (keep v1 as a named reference class) | The component being redesigned |
| `src/flyodor/flymodel.py` | 4 | **Modify**: make the memory pluggable | Encoder + ablation variants stay; memory is hard-wired to `FamiliarityMemory` |
| `src/flyodor/registry.py` | 4 | **Modify** | `FLY_FULL` and ablation specs bound to the v1 detector and its β grid |
| `scripts/run_week4.py`, `run_week5.py` | 4–5 | **Modify** | Hard-code `FLY_FULL` and `memory_.w_`; must write to a new output folder |
| `scripts/run_baselines.py` | 2 | **Retire** | Superseded by `run_week4.py` |
| `tests/test_flymodel.py` | 4 | **Split** | Keep ablation-fairness and leakage tests; move v1 memory tests to a v1 file |
| `app/streamlit_app.py` | 4–6 | **Modify later** | Familiarity, Benchmark, Ablations, Statistics pages read v1 memory and v1 results |
| `report/build_report.py`, report files | 6 | **Modify last** | Numbers are v1 results |
| `results/*` (v1) | 2–5 | **Retain read-only** | v1 reference; v2 must write to `results/v2/` and never overwrite these |

---

## 5. Implementation roadmap for `experiment/adaptive-mushroom-body-v2`

1. **Hygiene decision (R1–R3)** before new outputs accumulate; add a `.gitignore`.
2. **Pluggable memory.** Define one memory interface (`fit(codes)`, `score(codes)`, optional `update(codes)`); move
   the current rule to `DepressionMemoryV1`. Add a **regression test**: v1 through the new interface reproduces
   `results/benchmark_metrics.csv` fly-model rows exactly.
3. **Specify the adaptive protocol before writing the memory.** Prequential, batch by batch: score batch *b* with the
   state learned from Batch 1 and batches < *b*, then update **without labels**, using only the model's own
   decisions. Threshold policy stated in advance. Batch granularity only (R7).
4. **Fair adaptive baselines** under the identical update policy (e.g. kNN that appends confidently familiar
   samples; running-mean Mahalanobis), with v1 frozen results kept as a reference.
5. **New memory model** (the Phase 4 work itself), tuned only on Batch 1 by the existing registry procedure.
6. **Ablations redefined** for the adaptive model; "no adaptation" equals v1.
7. **Evaluation** with `stats.py` (paired bootstrap, Holm) into `results/v2/`.
8. **Dashboard and report** last.

## 6. Recommended tests

Added in this audit (`tests/test_phase123_audit.py`, 28 tests): UCI label mapping, feature layout, batch months,
raw-vs-loader equality, feature order from data, toluene gap, strict parser (accept + 5 rejections), all 100
splits leak-free, standardiser uses fit rows only, transform purity, cross-process projection reproducibility,
exact-k sparsity (5 settings + all real samples), scale invariance, distinct wiring inputs.

Needed for Phase 4 v2 (write **before** the new memory):

| Test | Guards against |
|---|---|
| Memory interface contract (shapes, score range, determinism) | Silent API drift between memories |
| v1 regression through the new interface | Accidental change to the reference results |
| Prequential causality: altering batch *b+1* leaves scores of batches ≤ *b* unchanged | Future data leaking through online updates |
| Label independence: shuffling test labels leaves every score and update unchanged | Hidden use of test labels during adaptation |
| Updates only from samples the model itself classified familiar | Supervised updates disguised as unsupervised |
| Same seed → identical scores across runs and processes | Non-determinism from online state |
| Saturation monitor (fraction of depressed cells after each batch) | Memory collapse under continual updating |
| Adaptive-baseline parity (same update schedule and budget) | Unfair comparisons |
| v2 outputs written only under `results/v2/` | Overwriting v1 results |

## 7. Reproduce this audit

```powershell
git switch experiment/adaptive-mushroom-body-v2
.\.venv\Scripts\python.exe scripts\validate_data.py
.\.venv\Scripts\python.exe -m pytest -q tests
```
