# BioMorph research log

Newest first. Each entry records what was done, what was found, and what was decided, with evidence.

---

## 2026-12-09 · Phase 10 reporting and package completed

- Published the four-page V2 report in Word and PDF, the V2 README, and the default V2 dashboard.
  The report describes the Batch 1 fit and calibration and Batch 6 cold start of the completed
  locked experiment. It presents the unsupported A4 advantage, uncertain comparisons, operating
  threshold failures, and the development storage tradeoff.
- Built the reporting snapshot from the exact locked manifest, frozen configuration, split receipts
  and summary tables. Validated their SHA-256 digests and recomputed the five primary effect
  estimates from the published macro table. Verified the headline values and intervals against
  the saved Phase 8 and Phase 9 tables.
- Reverified all 11,500 locked detector-batch records. Inspected all four rendered PDF pages.
  Exercised the dashboard's default results, endpoint switch, buffer selector, downloads and V1
  overview. The reporting ZIP contains the report, evidence tables, provenance and the pinned
  environment specification. The full prediction archive is stored in the local checkout.
- [V2 report](../report/BioMorph_V2_Research_Report.pdf) · [Frozen settings](../results/v2_report/config.json)
  · [Locked manifest](../results/v2_report/manifest.json) · [README](../README.md)

---

## 2026-12-08 · Phase 9 inference and development sensitivity completed

- Ran the prespecified 2,000-replicate paired analysis on the verified Phase 8 archive. The single
  locked benchmark remained untouched. Independently checked all 258 contrast estimates, the F1/F2
  Holm corrections, the claim flags and the source artifact hashes. All 403 regression tests passed.
- None of the five primary comparisons supported A4 superiority and no formal false-alarm claim
  passed. Against gated Mahalanobis, A4’s AUROC difference was −0.0482 (95% CI −0.0611 to −0.0354)
  and balanced accuracy was 4.47 percentage points lower (95% CI 3.11 to 5.93 points lower).
  The joint adjusted p-value for either direction was 0.0025. Mahalanobis had low-detection flags
  for two outer gases, which blocked a formal reverse-superiority claim.
- A4 versus A1 was inconclusive on both endpoints. The gated Euclidean kNN interaction favored
  Euclidean kNN over A4 (joint Holm p = 0.0055). The matched A5 versus A4 difference was near zero.
  Ammonia remained an operating-threshold failure for A4, with 34.2% detection.
- The development audit verified 3,360 detector-batch records, six buffer capacities for nine
  variants, common capped and equal-count admissions, logical storage and 640 weight histograms.
  Equal 10% update quotas did not improve A4. Its mean compact logical footprint on development
  data was 29.6 kB, with 1.06 MB of measured implementation state after the final batch.
- V1 previously examined the locked batches. The development sensitivities used two seeds and
  batches 2–5, as used for Phase 7 selection. Phase 10 can now use the frozen outputs for reporting.
- Evidence: [analysis and methods](PHASE9_ANALYSIS.md),
  [locked pairwise results](../results/v2_analysis/phase9_primary/contrasts.csv),
  [diagnostics](../results/v2_analysis/phase9_review/a4_by_gas_and_batch.csv)
  and [development sensitivity](../results/v2_dev/phase9_sensitivity/macro.csv).

---

## 2026-12-08 · Phase 8 locked benchmark completed and verified

- The user delegated review and authorized the local run in this chat. The preflight confirmed that the
  frozen configuration matched `0bed28c343b65f88` and its committed Phase 7 settings. The user’s local
  indentation change had no effect on the settings or hash. The benchmark and analysis sources were
  committed at `c1f304a3` before execution.
- The single locked attempt used Batch 1 fit and calibration and began scoring and adapting at Batch 6.
  It evaluated batches 6–10 across all five gases, 20 seeds and 23 detectors, for 2,300 detector runs
  and 11,500 detector-batch cells. V1 previously examined these same batches.
- The archive verifier passed. It reproduced the split hashes and metrics from the recorded sample
  rows, predictions and thresholds, and checked the configuration, code, data and artifact hashes,
  the attempt receipt and the `COMPLETE` marker. Each detector run contained 10,277 scored rows.
- A4 recorded macro AUROC 0.547, balanced accuracy 50.9%, false-positive rate 65.6% and novel detection
  rate 67.4%. Its macro ammonia detection rate was 34.2% across the locked batches and seeds. Gated
  Mahalanobis led the five gated conventional baselines descriptively on both AUROC (0.595) and
  balanced accuracy (55.4%). The Phase 9 paired analysis will test these descriptive differences.
- [Locked manifest](../results/v2_locked/primary/manifest.json) SHA-256 `5856897944d73b3ffbf5ace191fb11ebf3810051f9cab8048e5c189a5bf3de2a`.
  The [macro table](../results/v2_locked/primary/macro.csv) and the 193 MB sample archive remain local.

---

## 2026-12-08 · Phase 8 pre-lock analysis and audit completed

- Implemented the revision-2 paired bootstrap, the five primary and eleven secondary contrasts, and
  development-only comparison of continuous adaptation with a cold replay. The verifier reconstructs
  the shared splits, reads recorded predictions and thresholds, recomputes metrics, and checks the
  provenance hashes, payload inventory and completion marker.
- All 403 tests passed. The verifier rejected a missing completion marker, a changed payload, a split hash
  edited and rehashed in the manifest, and a metric edited and rehashed without a matching prediction
  change. Synthetic tests compared the bootstrap with a reference calculation and exercised the joint
  and false-alarm decision rules.
- Verified the development paths for 23 detectors, five gases and seeds 0 and 1 using 2,000 bootstrap
  draws for the continuous archive. The audit covers 920 detector-batch cells in the continuous run
  and 460 in the cold replay. F1 and F2 rows are present and all confirmatory claim flags are false.
- On shared development batches 4–5, the A4 continuous path reduced macro FPR by 13.52 percentage
  points, reduced novel detection by 19.58 points, and reduced balanced accuracy by 3.03 points
  relative to the cold replay. For Ammonia, average TPR shifted from 97.5% to 0%. These batches were
  used for Phase 7 and this comparison uses two seeds, so it is exploratory. The distinction between
  score ranking and the operational threshold is visible in Ammonia's continuous AUROC of 0.799.
- The primary plan remains Batch 1 fit/calibration and Batch 6 cold start, with 20 seeds. The V1 study
  previously examined batches 6–10. The one-attempt locked benchmark is pending explicit approval of
  `0bed28c343b65f88`. No locked evaluation was performed in this audit.
- Evidence: [Phase 8 plan](PHASE8_EVALUATION.md), [development analysis summary](../results/v2_dev/phase8_development/analysis/summary.json),
  and [paired replay results](../results/v2_dev/phase8_development/analysis/continuous_vs_cold_by_gas.csv).

---

## 2026-12-08 · Phase 7 development tuning completed

- Selected settings entirely on Batches 1–5 using five outer gases and four inner pseudo-novel
  gases per outer gas. Each fold used the common seed 0, Batch 1 fit and calibration, and
  batch-macro scoring on Batches 2–5. The outer gas was removed before making the inner splits.
- Recorded 1,860 group candidates, 3,310 detector-candidate entries and 52,960 batch scores.
  No candidate failed. The largest searches reached the predeclared ceiling of 72 distinct
  configurations per outer gas. The frozen file stores each detector's actual count.
- Tuned the adaptive conventional pairs and A3/A4 jointly. A2 and A5 each used one matched
  setting per outer gas. The independently selected encoders differ in the A4 vs aKC-NN comparison
  for Ethanol, Ethylene and Acetaldehyde, and in the A1 vs KC-NN comparison for Ethanol and Acetone.
  Those comparisons measure complete detector performance.
- Froze and independently checked every recorded objective, selected candidate and split identity.
  All 395 tests passed. The benchmark driver accepted the configuration and completed a 23-detector
  development smoke run.
  The frozen configuration hash is `0bed28c343b65f88`. The [configuration](../results/v2_dev/phase7/frozen_config.json)
  and [tuning manifest](../results/v2_dev/phase7/manifest.json) link the selections to the experiment records.
- The locked V2 evaluation remains pending. The exact frozen hash needs explicit approval before it is run.

---

## 2026-12-07 · Phase 6 audit closed locally

- Fixed the benchmark's dependence on file-row order. Each adaptive batch is sorted by its feature rows and
  then permuted using the run seed and batch number. FIFO buffers still prefer newer batches. Within a batch
  the seeded order determines which admitted observations fit. Predictions are recorded before the update
  and saved against their original row IDs. Phase 5 diagnostics replay their historical input order.
- Fixed kNN and One-Class SVM at capacity zero. They retain their Batch-1 fit sets and keep the online buffer
  empty. KC-NN and A5 also keep an empty online buffer at zero capacity.
- Verified the original 378 tests and the updated 388 tests. Ten new regression cases exercise five
  buffered detectors at capacities zero and three. On the original code nine of those cases failed.
  Local verification used Python 3.14.0, NumPy 2.4.1, pandas 3.0.0, SciPy 1.17.1, scikit-learn 1.8.0
  and pytest 9.2.0. The checked-in virtual environment points to another machine. Verification used a
  separate local environment with the installed numerical stack and the bundled pure-Python test packages.
- Ran `python -B scripts/run_benchmark_v2.py --split dev --gases 4 --seeds 1 --tag smoke-audit-closure-acetaldehyde-seed0`.
  The new directory under `results/v2_dev/phase6_benchmark/` contains 23 detectors, 3,188 shared evaluation
  rows per detector, 92 detector-batch update records and a `COMPLETE` marker. The config, source and data
  hashes matched, and the recorded predictions matched the recorded thresholds. The manifest identifies
  the parent commit and the working-tree changes because the smoke run preceded the audit checkpoint.
- The approved work ends at this smoke run. Phase 7 tuning and the V2 locked evaluation are pending.
  The protocol records the current cold-start locked procedure and its distinction from continuous
  adaptation. Existing V1, Phase 5 and historical smoke artifacts were preserved.

---

## 2026-11-28 · Phase 6 audit and corrections (protocol revision 2; benchmark still NOT run)

**Independent audit** of the Phase 6 code, recommending approval after minor corrections. All 23 detectors were
confirmed to:

- score without changing state;
- keep samples independent within a batch;
- ignore test labels;
- stay isolated between runs.

KC-NN and A0 equal the v1 detectors, and the new aggregation reproduces the v1 macro values exactly.

**Findings and corrections:**

- **A5 mislabelled.** The Batch-1 trusted core protected 100% of training-depressed cells, so A5 amounted to
  "A4 without recovery".
  - Added `trusted_core` to `ControlledAdaptiveMemory` (default True keeps Phase 5 reproducible).
  - The benchmark A5 now uses the bounded online buffer only. On dev batches 2–5 (2 gases × 2 seeds) it
    protects 0% of cells, then about 21%, against 74% with the core.
  - A5 is excluded from gating contrasts: no ungated counterpart can exist.
- **Statistical plan underspecified.** Rewritten:
  - F1 (C1, 5 contrasts) and F2 (C3 + C4 + C5, 11 contrasts), Holm within each family;
  - two-sided tests;
  - both primary endpoints required (intersection–union);
  - duplicate C2 removed; C5 = A1 vs static; the A0 v1 replication made exploratory;
  - claims tied to inference.
- **False guard claim.** `protocol_v2.run_prequential` (superseded) evaluated batches 2–10 unguarded. It is now
  guarded (defaults to batches 2–5), `scripts/run_v2.py` is disabled, and its tests moved to development
  batches. Remaining v1 test-suite paths that score 6–10 are disclosed in the protocol (§1).
- **Reproducibility.** The manifest now records:
  - SHA-256 of the code and of the raw data;
  - the list of uncommitted code files, seeds and command line.

  Locked runs now require committed code and refuse `--out-root`. A `COMPLETE` marker is written last, and
  eligibility and trust flags are saved.
- **Metrics:**
  - contamination is NaN when nothing was accepted, and every adaptation metric is NaN for static models;
  - undefined values are flagged;
  - flags are evaluated per gas, and any flagged gas blocks the descriptive success rule.
- **Runner:** batches must be ascending; an empty batch raises an error.
- **Configuration:** static models now follow the shared decision quantile (it was hard-coded at 0.95).
- **Memory:** a view's base buffer is counted once. Figures are defined as implementation footprint, not
  logical storage; no memory-efficiency claims.
- **Phase 7 binding rule:** equal evaluation budget B per detector; online parameters tuned for every adaptive
  model; KC-NN gets its own encoder tuning.

**Tests:** 88 added (86 benchmark, 1 adaptation, 1 legacy runner). Full suite: 378 passed. No v1 file changed.

**Not changed:**

- The smoke run from before the revision (kept as a record; superseded, see protocol §11).
- Phase-5 code paths: `evaluate_adaptation` still reports contamination 0.0 when nothing was accepted, as in
  the Phase-5 results.

**Next:** awaiting approval of protocol revision 2, then Phase 7.

## 2026-11-28 · Phase 6: benchmark framework (built, NOT run)

**Built** (new files; v1 untouched): `kcnn.py` (static and adaptive KC nearest-neighbour detectors that use the
fly encoder), `bench_metrics.py`, `bench_registry.py` (23 detectors), `scripts/run_benchmark_v2.py`, and
cost/memory accounting in `adaptive_runner.py`. Protocol: `docs/BENCHMARK_PROTOCOL_V2.md`.

**Design:**

- Every adaptive model shares one runner, one policy (GATED or UNGATED), the same recalibration on Batch-1
  calibration samples and a 500-sample buffer cap.
- Gated and naive twins form a 2 × 2 (memory × gating) design.
- Threshold-independent and threshold-dependent metrics are kept apart.
- FPR gains count only if TPR drops ≤ 5 points, balanced accuracy improves and the model is not degenerate.
- Locked runs need a frozen config and an approval matching its hash.

**Disclosed:** batches 6–10 were examined in v1.

**Tests:** 107 new (causality, label leakage, state isolation, splits and reproducibility, for every detector;
metrics, fairness, costs, guard, driver). Full suite: 290 passed.

**Smoke run** (development batches, 1 gas × 1 seed, framework check only): all outputs produced in 28 s; the
full development run is estimated at about 47 minutes.

**Next:** awaiting protocol approval, then Phase 7.

## 2026-11-27 · Phase 5: controlled online adaptation (A0–A5)

**Phase 4b run stopped.** The new Phase 7 plan locks Batches 6–10, and the 4b run evaluated Batches 2–10. It was
stopped after Batch-1 tuning only: no evaluation was produced or viewed. `results/v2/tuning_v2.json` (Batch-1
only) is kept. Batch-1 tuning chose M1 δ = 0.5 and M2 δ = 0 (three of four gases recorded).

**Ordering check.** Within-batch row order is *not* time: rows are sorted into single-gas blocks (batch 1 has 9
label runs vs 366 expected at random), and batch 10 alternates every row. Real-data adaptation is therefore
batch-causal only; per-sample streams are used only for synthetic data.

**Built:**

- `adaptation.py` (`ControlledAdaptiveMemory`, policy, variants A0–A5);
- `adaptive_runner.py` (batch-causal and stream runners, label-free decisions, evaluation-only contamination,
  locked-batch guard);
- `synthetic.py` (drift worlds);
- `scripts/phase5_diagnostics.py`.

**Tests:** 41 new (30 unit/runner + 11 synthetic-scenario tests covering all 9 required scenarios). Full suite: 183
passed.

**Design iterations from synthetic exploration** (details in `PHASE5_ADAPTATION_DESIGN.md` §5):

- δ_a raised from 0.95 to 0.8;
- recovery made time-based;
- gate lock-out fixed by recalibration on Batch-1 calibration samples;
- A5 found not justified as a primary candidate;
- w_min compresses the score range.

**Bug found and fixed:** the evaluation applied the final recalibrated threshold to all batches. Caught because
batch 2 (scored before any update) differed between A1 and A4. Fixed, regression-tested, and diagnostics rerun;
the invalid outputs are archived in `results/v2_dev/phase5_superseded_eval_bug/`.

**Results.** Synthetic: A4 tracks gradual drift (late FPR 0.31 vs 0.99 frozen, TPR 1.00, 0% contamination), but
not abrupt drift; the naive controls learn the novel class. Development Batches 2–5: A4 vs A1 FPR 0.660 vs 0.689,
detection 0.781 vs 0.796, AUROC 0.601 vs 0.597, contamination 8.0%. A small effect; no statistical claims.

**Next:** Phase 6 (benchmark framework design), awaiting approval.

## 2026-11-27 · Phase 4b: pre-registration (recorded BEFORE the v2 run)

**Comparison set** (15 detectors, `src/flyodor/registry_v2.py`):

- frozen v1 baselines: Mahalanobis, kNN Euclidean and cosine, One-Class SVM, Isolation Forest, Random;
- frozen memories: M0, M1, M2;
- adaptive: M3, M3 ungated (diagnostic), and adaptive kNN (Euclidean and cosine), Mahalanobis and One-Class SVM.

**Tuning on Batch 1 only:** M1 δ ∈ {0.9, 0.5, 0.8, 0.95, 0.99}; M2 δ ∈ {0.5, 0, 0.9} × ε ∈ {10⁻³, 10⁻⁴, 10⁻², 5·10⁻²}.
Encoder and conventional settings are the v1 tuned values.

**Online settings fixed a priori** (not tunable without future data):

- M3: δ_a = 0.95, ε_a = 0.01, n_cap = 5;
- every adaptive model: gate quantile q_g = 0.5 of its own Batch-1 calibration scores;
- adaptive kNN: max 2,000 added samples (FIFO);
- adaptive Mahalanobis: λ = 0.2 EMA on self-assigned class means, covariance frozen;
- adaptive One-Class SVM: window = Batch-1 fit-set size, γ frozen.

**Primary outcomes:** macro AUROC and familiar-gas FPR on Batches 2–10. Paired two-level bootstrap with Holm
correction over the hypothesis family H-M1, H-M2, H-M3a, H-M3b (spec Section 8).

**Runner guarantees** (`tests/test_protocol_v2.py`, 24 tests): frozen detectors are identical to the v1 runner;
corrupting batch 7 leaves scores of batches 2–6 unchanged for every adaptive model; shuffling all test labels
leaves every score unchanged; the gate equals the model's own score ≤ τ_g.

## 2026-11-27 · Phase 4a: M0–M3 memories implemented (design approved)

**Built** (new files only; v1 code untouched):

- `src/flyodor/memory_v2.py`: shared interface plus M0 `BinaryMemory`, M1 `GradedDepressionMemory`,
  M2 `RecoveryMemory` and M3 `AdaptiveMemory`.
- `src/flyodor/flymodel_v2.py`: `FlyDetectorV2`, which subclasses the v1 detector and injects the memory.

**Tests written first** (`tests/test_memory_v2.py`, 37 tests): interface and score range; M0 = v1 with β = 0;
M1 = δ^n and order independence; M2 single-step = Dasgupta Eq. 2, cap, seeded determinism, ε = 0 ⇒ M1,
mean-field fixed point (1−p)ε/(p(1−δ)) within 15%; M3 update arithmetic, cap, gate (non-gated samples never
depress), order-free within a batch, identity settings, parameter validation.

**Regression:** M0 through `FlyDetectorV2` and the unchanged protocol reproduces the stored v1 per-batch AUROC
and FPR to 1e-12 for (ethanol, seed 0), (ammonia, seed 7) and (acetone, seed 19).

**Full suite:** 118 passed (81 existing + 37 new). v1 sources and v1 result files unchanged.

**Sanity check** (mechanism only, not evaluation; acetone held out, seed 0, real Batch-1 codes). Fraction of KCs
with w < 0.05 after training:

| Memory | Silenced |
|---|---|
| M0 | 61.9% (consistent with v1's 63.6% for acetone) |
| M1 (δ = 0.9) | 18.3% |
| M2 (δ = 0.5, ε = 0.001) | 33.2% |
| M2 (δ = 0.5, ε = 0.01) | 6.6% |

Recovery reduces saturation as predicted; whether that helps detection is still untested.

**Not yet done (next phase, needs approval):** prequential runner for M3, adaptive baselines, Batch-1 tuning of
δ and ε, full 5 × 20 evaluation into `results/v2/`.

## 2026-11-27 · Phase 4 restart: workspace inspection and memory design

**Workspace inspected (read-only).** Branch `experiment/adaptive-mushroom-body-v2` at `3ce9ca43` (audit commit,
amended three times by the repository owner). Uncommitted: `results/counts_by_batch.csv` and
`results/validation_report.csv` regenerated by `scripts/validate_data.py` after the batch-month fix (values
unchanged; months and formatting only), plus tracked `.pyc` files. Dataset present locally in `data/raw/`
(10 batch files, 32 MB). 81 tests collected.

**Historical results verified** against `results/week5_ci.csv` and `results/benchmark_metrics.csv`: fly 0.568,
cosine kNN 0.600, Mahalanobis 0.595, One-Class SVM 0.572, Euclidean kNN 0.570, Isolation Forest 0.548; fly FPR
74.86%. All match.

**Finding:** the reported fly model is the *binary* memory. v1 supports graded depression, but Batch-1 tuning
chose β = 0 for all gases (`results/tuning.json`).

**Literature.** No papers or bibliography in the workspace. With approval, retrieved:

- Dasgupta 2018, Shen 2020 and Hattori 2017: full text from PubMed Central. PubMed and PNAS blocked
  automated access; Europe PMC supplied metadata and abstracts; the PMC pages were then read in the
  built-in browser.
- Modi 2020: metadata and abstract only (not in PMC).
- The DOI supplied for Modi 2020 (`…080317-0621333`) is **correct**; an earlier suspicion of a typo was wrong.

**Design produced:** `docs/MEMORY_DESIGN_SPEC.md` (M0–M3, published vs engineering mechanisms, protocol,
hypotheses, refutation criteria). **Awaiting approval; no source code changed.**

## 2026-11-27 · Phase 1–3 audit

See `docs/AUDIT_PHASE1-3.md`. Checkpoint tag `checkpoint/pre-phase4-restart`. Two defects fixed (batch-month
labels; permissive parser), 28 audit tests added (81 passing), no result changed.
