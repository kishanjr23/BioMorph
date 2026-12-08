# Phase 6: Benchmark protocol (V2)

**Revision 2 (2026-11-28), with Phase 6 audit closure (2026-12-07).** Section 13 records the changes.

**Status:** framework verified and Phase 7 model selection uses the [development tuning plan](PHASE7_TUNING.md). The locked benchmark is pending. Running it on the locked
batches requires:

1. approval of this protocol;
2. a frozen Phase 7 configuration;
3. explicit approval of that configuration's hash;
4. committed source code.

**Question:** does the fruit-fly mushroom-body architecture give a real advantage over conventional novelty
detectors under sensor drift? The comparison is adaptive against adaptive, with the same information and the
same constraints. Where the constraints are *not* equal, this document says so (Section 3.3).

Code:

- `src/flyodor/bench_registry.py`: detectors and configuration;
- `src/flyodor/bench_metrics.py`: metrics, aggregation, flags and the descriptive success rule;
- `src/flyodor/kcnn.py`: KC nearest-neighbour detectors;
- `src/flyodor/adaptive_runner.py`: batch-causal runner, cost and memory accounting;
- `src/flyodor/adaptation.py`: the fly adaptive memory;
- `scripts/run_benchmark_v2.py`: driver;
- `tests/test_benchmark_framework.py`: 203 tests.

---

## 1. Data, splits and batches

| Role | Batches | Used for |
|---|---|---|
| Training and calibration | 1 | Fit on 70% of each familiar gas, calibrate on 30% (`make_split`, unchanged from v1) |
| Development | 2–5 | Phase 7 model selection; development runs of this framework |
| Locked V2 evaluation | 6–10 | Phase 8 only, once, with the frozen configuration |

**Disclosure:** batches 6–10 were already examined in the v1 study (Weeks 4–5). The V2 locked evaluation is a
re-evaluation of previously seen data, not a pristine hold-out.

**Which code can touch batches 6–10:**

- **V2 runners are guarded.** `adaptive_runner.run_batch_causal` and the superseded
  `protocol_v2.run_prequential` refuse batches 6–10 unless `allow_locked=True`. The legacy runner defaults to
  batches 2–5. The superseded Phase-4b script `scripts/run_v2.py` is disabled.
- **The driver** passes `allow_locked=True` only under the locked-run conditions of Section 10.
- **v1 historical code is not guarded and is not used by V2:** `protocol.run_detector`, `run_week4.py` and
  `run_week5.py` score batches 2–10 by design.
- **Test-suite exceptions.** These tests call v1 code that scores batches 2–10 internally. They assert
  equality or behaviour only, print no metrics, and inform no V2 decision:
  - `test_protocol.py` and `test_flymodel.py` (v1 tests of `run_detector`);
  - `test_memory_v2.py::test_v2_detector_with_m0_reproduces_v1_detector_scores` (M0 equals the stored v1
    per-batch results, to 1e-12);
  - `test_protocol_v2.py::test_frozen_detector_gives_identical_results_to_v1_runner`, which compares on
    batches 2–5 only.

**Protocol:**

- Leave-one-gas-out over the 5 primary gases; toluene is always familiar because it is absent from batches
  3–5.
- 20 seeds per gas. The seed controls the fit/calibration split, the KC wiring, the memory training order and
  Isolation Forest.
- **One split per (gas, seed), shared by every detector.** Its SHA-256 is saved in `splits.csv`.
- Real-data adaptation is **batch-causal**, because row order within a batch is not time (Phase 5, §1).
  - Batches must be distinct and ascending; the runner raises an error otherwise.
  - A batch with no test samples raises an error.
  - Each batch is scored as a whole with the current model and its predictions are recorded; the model is
    updated afterwards.
  - The benchmark sorts feature rows into a canonical order, then permutes them using the run seed and batch
    number. All adaptive detectors see the same permutation. Bounded buffers prefer newer batches and take a
    seed-controlled subset of admitted rows when only part of a batch fits. Scores, predictions and update
    masks are saved against the original input rows. Selection uses feature values and the detector's own
    gate. Capacity zero disables the online buffer. Phase 5 diagnostics replay the historical input order.

The primary locked run is a cold start after a gap: models fit and calibrate on Batch 1 and begin their
test-then-update sequence at Batch 6. Continuous adaptation through intermediate batches is a separate
scenario. Any change to the primary scenario must be fixed before Phase 7 model selection.

## 2. Detectors (23 = 22 compared + Random)

The parameter values in this table describe the Phase 6 provisional configuration. See the frozen Phase 7 configuration for selected values.

| Group | Detector | What adapts | Online memory | KC encoder | Labels |
|---|---|---|---|---|---|
| Static, conventional | Mahalanobis (Ledoit–Wolf, class means) | — | — | no | **Batch-1 familiar-gas labels** |
| | kNN (Euclidean), kNN (cosine) | — | — | no | none |
| | One-Class SVM (RBF) | — | — | no | none |
| | Isolation Forest | — | — | no | none |
| Static, fly | Fly binary (A0), identical to v1 (tested) | — | — | yes | none |
| | Fly graded (A1) | — | — | yes | none |
| | KC-NN (nearest stored code), identical to v1 `kc_nn` (tested) | — | — | yes | none |
| Adaptive, gated | aMahalanobis | Running average (λ = 0.2) of self-assigned class means; covariance frozen | class means only | no | Batch-1 labels for the initial means |
| | akNN-E, akNN-cos | Accepted samples appended | Batch-1 fit set + ≤ 500 (first-in-first-out) | no | none |
| | aOCSVM | Refit on Batch 1 plus a window of accepted samples; γ frozen | Batch-1 fit set + ≤ 500 window | no | none |
| | aKC-NN | Accepted samples' KC codes appended | Batch-1 codes + ≤ 500 (first-in-first-out) | yes | none |
| | **Fly A4** gated + recovery | KC→MBON weight depression plus bounded recovery | fixed 2,000 weights | yes | none |
| | Fly A5 gated + recovery + trusted buffer | As A4; cells active in the **bounded trusted buffer** are exempt from recovery | weights + ≤ 500 trusted codes | yes | none |
| Adaptive, naive (every sample) | the same five conventional models | As above, ungated | as above | as above | as above |
| | Fly A2 (no recovery), Fly A3 (+ recovery) | As A4, ungated | fixed 2,000 weights | yes | none |
| Sanity check | Random | — | — | no | none |

KC-NN and aKC-NN use **the fly model's KC encoder design**. Their Phase 6 provisional settings share the fly
encoder size, sparsity and fan-in. Phase 7 selects their encoders independently. A1 vs KC-NN and A4 vs aKC-NN
compare complete detectors wherever the selected encoder settings differ.

Isolation Forest has no adaptive version; none was requested, and it has no natural incremental form.

### 2.1 What each fly contrast isolates (traced in code and tested)

| Contrast | Only difference | Valid for |
|---|---|---|
| A3 vs A4 | `policy.gated` (`test_pairing_is_explicit`, `test_fly_a3_and_a4_memories_are_identical_except_for_the_gate`) | **The effect of confidence gating** in the fly memory |
| A2 vs A3 | `recovery_mode` (none vs once per batch); both ungated | The effect of recovery |
| A2 vs A4 | Gating **and** recovery | Nothing in isolation; descriptive only |
| A5 vs A4 | `use_trusted` (bounded trusted-buffer protection); both gated | An ablation of trusted retention |
| A5, gated vs naive | **No counterpart exists.** Trust always requires score ≤ τ_trust, so no ungated A5 is possible | A5 takes no part in gating contrasts |
| Conventional [gated] vs [naive] | `policy.gated` only: same builder and parameters (tested) | The effect of gating in each conventional model |

**A5 correction (audit finding).** In Phase 5, A5 counted the whole Batch-1 core (all fit codes, never evicted)
as trusted. That protected **100%** of training-depressed cells (measured: 65.2% of KCs covered, the same
65.2% that training depressed), so A5 behaved as "A4 without recovery". The benchmark A5 now uses
`trusted_core=False`: only cells active in the bounded online trusted buffer are protected.

Measured on development batches 2–5 (2 gases × 2 seeds):

| A5 version | Protected KCs |
|---|---|
| Batch-1 core trusted (Phase 5) | 74% from the first batch onwards |
| Buffer only (benchmark) | 0% at the first update, then about 21%; buffer ≤ 100 codes |

The Phase-5 behaviour is still the default of `ControlledAdaptiveMemory`, so the Phase-5 results stay
reproducible.

## 3. Fair-comparison rules

### 3.1 Shared by every adaptive model

| Resource | Rule |
|---|---|
| Incoming observations | The whole current batch, after its predictions are recorded |
| Historical information | The Batch-1 fit set and Batch-1 calibration set; earlier test batches only through the model's own state |
| Adaptation schedule | Once per batch, after scoring (same runner) |
| Labels | Batch-1 labels of familiar gases (training); **never a test label**. Gates, updates and recalibration use the model's own scores only (tested for all 23 by permuting the labels) |
| Calibration | Quantiles of the model's own Batch-1 calibration scores: decision q = 0.95 throughout, trust q = 0.5, and accept q = 0.8 provisionally or selected in Phase 7. **Static models use the same shared decision quantile** (tested). After each update, every adaptive model is recalibrated the same way |
| Reference memory | Provisional cap of 500 online samples. Phase 7 selects a cap for each adaptive buffer baseline. A5's trusted cap remains 500 |
| Hyperparameters | One configuration object, per held-out gas, chosen without that gas's labels |

### 3.2 The common confidence gate

The same `AdaptationPolicy` (GATED: update only on samples with score ≤ the model's own accept threshold)
applies to every gated model. Each one has a NAIVE twin that updates on every sample. This gives a 2 × 2
design, memory type × gating.

- **What "same gate" means:** the same algorithm applied to each model's own calibration scores. Phase 7
  may choose different acceptance quantiles across detector families. Matched gating pairs share settings
  and change only whether the gate is applied. Acceptance volume is reported.
- **What the 2 × 2 can show:** the "biological vs conventional" factor bundles different forgetting
  mechanisms (recovery vs first-in-first-out eviction vs running averages vs refitting). It can show that the
  *biological memory as a whole* behaves differently; it cannot attribute that to one mechanism.

### 3.3 Known asymmetries (not equalised)

| Asymmetry | Direction | Handling |
|---|---|---|
| Mahalanobis (static and adaptive) uses Batch-1 familiar-gas labels; all others pool familiar gases | Favours that baseline | Disclosed; conservative for the fly model |
| The fly memory stores **no samples** (fixed weights); buffer models keep the whole Batch-1 fit set (about 290–400 samples) plus ≤ 500 | Different resource types | Claims are never phrased as "at equal memory"; resource sensitivity analysis in Phase 9 |
| Provisional configuration: fly online parameters iterated in Phase 5; conventional online parameters set a priori; KC-NN reuses the binary fly's encoder settings | Unequal tuning effort | Not acceptable for the locked run. **Removed by the binding rule in 3.4** |
| Gate volume differs between models | Consequence of the gate | Accepted counts reported; matched acceptance budget is a Phase 9 sensitivity check |
| Timing comes from plain Python and scikit-learn on one machine | — | Indicative only |

### 3.4 Binding tuning-effort rule for Phase 7

1. **Same data and criterion for every detector.**
   - Selection uses Batches 1–5 only, with nested leave-one-familiar-gas-out; outer held-out gas labels are
     never used.
   - The criterion is inner batch-macro AUROC, with inner balanced accuracy as the tie-break.
2. **Equal evaluation budget.** Every detector gets the same number B of evaluated configurations. B is fixed
   in the Phase 7 plan before tuning starts. A detector whose full grid has ≤ B points has its full grid
   evaluated; a larger grid (such as the fly grid) is searched in stages within B. Every evaluated
   configuration is saved.
3. **Every adaptive model has its online parameters tuned**, not only the fly:
   - buffer or window ∈ {100, 250, 500, 1000} for akNN-E, akNN-cos, aOCSVM and aKC-NN;
   - λ ∈ {0.05, 0.1, 0.2, 0.5} for aMahalanobis;
   - accept quantile ∈ {0.5, 0.8} for every gated model, the fly included.
4. **KC-NN and aKC-NN get their own encoder tuning** over the same encoder grid as the fly model.
5. **The frozen configuration records the chosen values and the budget used** for each detector.

## 4. Configuration

`provisional_config()` (Phase 6) uses only tuning that already exists, all of it on Batch 1:

- the v1 inner leave-one-familiar-gas-out choices (`results/tuning.json`) for kNN k, One-Class SVM ν and γ,
  Isolation Forest features, and the KC encoder;
- the M1 depression δ (`results/v2/tuning_v2.json`, default 0.5);
- the Phase-5 online defaults (δ_a = 0.8, ε_a = 0.01, n_cap = 5).

That this matches the tuning files is tested. The provisional configuration is **for development runs only**.
Phase 7 writes a version-2 configuration with `"status": "frozen"`, a setting for each detector or matched
group within each outer gas, and the actual evaluation counts. The driver also accepts the provisional schema.
The complete grid, objective and folds are specified in [the Phase 7 plan](PHASE7_TUNING.md).

The configuration hash is the first 16 hex characters of SHA-256 over sorted-key JSON. It does not depend on key
order, it changes when any value changes (tested), and it covers the configuration only; code and data are
recorded separately (Section 10).

## 5. Metrics (labels are read only after a run)

| Family | Metric | Definition |
|---|---|---|
| **Threshold-independent** | AUROC, AUPRC | Per batch, from scores; NaN when a class is missing |
| | AUROC degradation | Batch-1 reference AUROC minus batch AUROC. The reference is Batch-1 calibration samples vs the Batch-1 held-out gas under the initial model |
| | Oracle TPR at FPR 5% / 10% | Uses test labels to place the threshold. A ranking diagnostic, **never an operational result** |
| **Threshold-dependent** (from the predictions recorded at the time) | FPR (familiar gases), TPR (novel detection rate at the operational threshold), FNR, TNR | Confusion counts per batch |
| | Balanced accuracy, precision, F1 | Precision is NaN with no positive predictions; F1 = 2TP / (2TP + FP + FN) |
| | Predicted-novel rate | Used for the flags |
| | FPR per familiar gas | `fpr_gas<k>` columns |
| **Adaptation** (adaptive runs only; **NaN for static models**) | Contamination | Accepted novel / all accepted. **Undefined (NaN) when nothing was accepted**; batch means skip undefined batches |
| | Acceptance rates, accepted count | Per batch |
| **Cost** | Fit time; scoring time per sample; update and recalibration time per batch | |
| | Implementation bytes (`model_bytes`) | See below |
| | Utilisation | Fly: share of KCs with w < 0.05 and mean w. Buffer models: buffer size and fill. **Definitions differ by family and are not comparable across families** |

**Memory figures are implementation footprints, not logical storage.**

- Arrays are counted by their buffer; a view counts its base buffer once (tested). Opaque compiled objects are
  counted by pickled size. Logs and factories are excluded, as is any trusted store a model does not use.
- **Redundant copies are counted.** For example, akNN keeps its base set, its added set and the stacked
  copy inside the neighbour index.
- **Representation choices are counted as implemented.** The KC encoder is a dense float32 matrix (1.02 MB)
  rather than about 28 KB of connection indices, and binary codes take one byte per bit.
- **These figures support no memory-efficiency claim.** A logical-storage measure is required first
  (Phase 9).

## 6. Flags and the descriptive success rule (fixed before any locked run)

- **Primary endpoints:**
  - threshold-independent: batch-macro AUROC;
  - threshold-dependent: batch-macro balanced accuracy at the operational threshold.
- **Flags.** Evaluated on the macro row **and on every held-out gas's row**; an undefined value counts as
  flagged.
  - `flag_rejects_novelty`: TPR < 0.50, i.e. fewer than half of the novel samples detected.
  - `flag_constant_prediction`: the predicted-novel rate is < 0.05 or > 0.95.
  - `macro.csv` reports both macro flags and `n_gases_flag_*`.
- **Descriptive point-estimate rule** (`fpr_gain_counts`, on macro rows). An FPR reduction of a candidate
  against a comparator counts only if all of these hold:
  - TPR drops by at most 0.05 (five percentage points, absolute);
  - balanced accuracy is strictly higher;
  - the candidate is flagged neither at the macro level nor in any gas;
  - no input is undefined.
- **The rule is descriptive.** Claims require the inferential criteria of Section 8.
- **Flagged models** are reported but cannot be declared better on threshold-dependent metrics.
- **Known limitation:** the 0.05 lower bound on the predicted-novel rate is permissive against a novel
  prevalence of about 0.17–0.29. Low-detection models are caught by the TPR flag instead.

## 7. Aggregation and outputs

- **Per run** (gas × seed) and per batch: `per_batch.csv`, which also has a `pooled` row per run.
- **Macro:** mean over batches within a run (equal weights), then over seeds (SD reported), then over the 5
  gases. **This equals the v1 method** (tested against v1's per-batch file on batches 2–5; the full v1 macro
  values were also reproduced in the audit). Saved in `macro.csv` with the flags.
- **Breakdowns:**
  - per gas: `per_gas.csv`;
  - per batch: `per_batch_mean.csv`;
  - per seed: `per_batch.csv`.
- **Costs and logs:** `costs.csv` and `costs_mean.csv`; per-batch runner logs in `updates.csv` (list-valued
  diagnostics such as weight histograms are not saved).
- **Per-sample record:** row, score, recorded prediction, eligibility, acceptance, trust and threshold, in
  `samples.npz`.
- **Run metadata:** `config.json`, `manifest.json` and `splits.csv`. The manifest records:
  - config hash and status;
  - seeds, command line and adaptive batch ordering;
  - git commit, the list of uncommitted code files, and SHA-256 of the code and of the raw data;
  - library versions.
- **Completion marker:** `COMPLETE` is written last; a folder without it is an interrupted run.
- **Directories:**
  - development: `results/v2_dev/phase6_benchmark/<tag>/`;
  - locked: `results/v2_locked/<tag>/`;
  - an existing directory is never overwritten.

## 8. Statistical analysis plan (pre-specified)

### 8.1 Estimand and inference

- **Paired difference:** Δ = metric(A) − metric(B), on identical splits, batch-macro within each run, then
  averaged over seeds and gases as in Section 7.
- **Two-level paired bootstrap** (`stats.py`):
  - seeds are resampled within each gas, and test samples within batch × class;
  - R = 2,000 replicates;
  - recorded scores and predictions stay fixed, and thresholds are not re-estimated inside replicates;
  - 95% percentile confidence intervals;
  - two-sided p-value `stats.bootstrap_p` for H₀: Δ = 0.
- **Endpoints:**
  - E1: batch-macro AUROC;
  - E2: batch-macro balanced accuracy at the operational threshold.

### 8.2 Handling the two primary endpoints together

A comparison "A better than B" is **positive** only if **both** E1 and E2 show Δ > 0. Its p-value is
p_IUT = max(p_E1, p_E2) (intersection–union test). If either Δ ≤ 0, the comparison is not positive and
p_IUT = 1.

Because both endpoints must succeed, no extra adjustment across the two endpoints is needed. Holm is applied
to the p_IUT values within each family.

### 8.3 Families

| Family | Contrasts | Number | Correction |
|---|---|---|---|
| **F1, primary (confirmatory)** | **C1:** Fly A4 vs each gated conventional adaptive model: aMahalanobis, akNN-E, akNN-cos, aOCSVM, aKC-NN | 5 | Holm over 5 p_IUT, FWER α = 0.05 |
| **F2, secondary** | **C3:** Fly A4 vs Fly A1 (benefit of controlled adaptation) | 1 | Holm over all 11 p_IUT in F2, α = 0.05 |
| | **C4:** gating interaction, (A4 − A3) − (gated − naive) for each conventional model | 5 | (same family) |
| | **C5:** Fly A1 vs each static conventional model | 5 | (same family) |
| Exploratory (no claims; CIs only) | A5 vs A4 (trusted retention), A2 vs A3 (recovery), Fly A1 vs KC-NN (static memory rule), **A0 vs static models (v1 replication: v1's fly model was binary)**, all other pairs | — | none |

- **C2 is covered by C1.** Its aKC-NN comparison addresses performance against KC nearest-neighbour storage.
  This comparison isolates the memory rule only where the selected encoders match.
- **For C4**, "positive" means the gating benefit is larger for the fly memory than for that conventional
  model.
- **Direction:** the tests are two-sided. A positive result needs Δ > 0 for both endpoints in the stated
  direction. The Phase 8 analysis also uses a family-wise joint check for either concordant direction.
  See [the Phase 8 plan](PHASE8_EVALUATION.md) for the pre-lock decision rules.

### 8.4 Claims

| Claim | Requirement |
|---|---|
| **"Architectural advantage under adaptation"** | All 5 C1 comparisons positive after Holm. Partial results are reported per comparator ("A4 is better than X and Y") without the general claim |
| **"A4 reduces false alarms compared with X"** | (i) FPR Δ < 0 with the 95% CI excluding 0; (ii) TPR non-inferiority: lower 95% CI bound of TPR(A4) − TPR(X) > −0.05; (iii) the E2 comparison positive in its family; (iv) A4 not flagged at the macro level or in any gas |
| Static claims (C5) and the gating interaction (C4) | Positive in F2 after Holm |

The descriptive rule of Section 6 is reported next to these results; **inference governs every claim**.

### 8.5 Size and limitations

- **Number of tests:** F1 has 5 comparisons × 2 endpoints = 10 bootstrap tests; F2 has 11 × 2 = 22.
- **Untested adaptation-path variability.** The bootstrap treats each adaptive trajectory as fixed given its
  batches. It captures seed and test-sample variability, but not how the adaptation path would vary with a
  different sample of the same batch.
- The [Phase 8 analysis](PHASE8_EVALUATION.md) implements these methods and verifies benchmark artifacts
  before inference. Its separate development analysis uses only batches 1–5.

## 9. Automated safeguards

`tests/test_benchmark_framework.py` has 203 tests. Related tests sit in `test_adaptation.py`,
`test_protocol_v2.py` and `test_memory_v2.py`.

| Requirement | Tests |
|---|---|
| Detector construction | Registry composition; static KC-NN identical to v1 `kc_nn`; A0 binary (`test_variant_table_and_a0_is_binary`); provisional configuration matches the tuning files |
| Scoring leaves state unchanged | `test_scoring_never_changes_detector_state` (state hash, all 23) |
| Causal order | `test_causality_future_batch_cannot_change_earlier_results` (23); `test_runner_enforces_chronological_order_and_rejects_empty_batches` |
| No influence within a batch | `test_samples_in_one_batch_do_not_influence_each_other` (23) |
| File-row order and zero capacity | Permuting development rows preserves retained state, recorded predictions and later-batch scores for kNN, KC-NN, SVM and A5. A zero cap retains no online rows (10 cases). |
| Label leakage | `test_test_labels_never_reach_the_detector` (23) |
| State isolation | `test_state_isolation_and_reproducibility` (23); `test_factory_instances_share_no_state` (14) |
| Matched contrasts | `test_pairing_is_explicit`; `test_fly_a3_and_a4_memories_are_identical_except_for_the_gate`; `test_benchmark_a5_protects_only_cells_of_its_bounded_trusted_buffer`; `test_trusted_core_flag_limits_protection_to_the_online_buffer` |
| Fairness | Provisional policies and shared cap; common decision quantile; Phase 7 tuned policy and matched pair settings |
| Metrics | Hand-computed confusion metrics; AUROC and AUPRC edge cases; recorded predictions used; macro, per-gas and per-batch aggregation; v1 aggregation method; undefined contamination; NaN flags; per-gas flags block success; 5-point and strictly-better boundaries |
| Costs and memory | Costs logged for all 23; bounded buffers; logs excluded; shared base buffer counted once; A5 stores no Batch-1 core |
| Configuration hashing | Independent of key order, sensitive to values; wrong hash rejected |
| Locked-run refusal | `run_batch_causal` refuses 6–10 for all 23; the legacy runner refuses them (`test_legacy_runner_refuses_locked_batches_and_bad_order`); `run_v2.py` is disabled; the driver refuses without a frozen config, with a wrong hash, with `--out-root`, or with uncommitted code |
| Output-directory safety | Never overwritten; completion marker written |
| Reproducibility | Two driver runs give identical `samples.npz` and `per_batch.csv`; the manifest has full provenance |

Full suite at revision 2: **378 passed**. The v1 sources and v1 results are unchanged.

## 10. Locked-run procedure (Phase 8)

1. Phase 7 writes the frozen configuration (`status: frozen`); the driver prints its hash.
2. All code is committed. The driver refuses a locked run if any `.py` file under `src/`, `scripts/` or
   `tests/` is modified or untracked.
3. The user approves that hash.
4. Run:

   ```
   python scripts/run_benchmark_v2.py --split locked --config <frozen.json> --locked-approval <hash>
   ```

5. The driver requires the full precommitted grid and reserves one attempt. Output goes to
   `results/v2_locked/<tag>/`. A verifier checks completeness and correctness before inference.
   See [the Phase 8 plan](PHASE8_EVALUATION.md).

## 11. Development smoke runs

`results/v2_dev/phase6_benchmark/smoke-acetaldehyde-seed0/` covers development batches 2–5 only (verified):
23 detectors, one gas, one seed, 28 s. It was produced **before** revision 2. Its A5 is the Phase-5
Batch-1-core version, its static contamination shows 0.0, and its manifest has no code hash. It is kept
unchanged as a record. A full development run was originally estimated at about 47 minutes.

The audit-closure smoke run, `results/v2_dev/phase6_benchmark/smoke-audit-closure-acetaldehyde-seed0/`,
uses the same gas, seed and batches with all 23 detectors. See its `manifest.json` and `COMPLETE` marker
for provenance. Its purpose is to verify the updated benchmark path before Phase 7 model selection.

## 12. Phase 9 development sensitivity

The [Phase 9 analysis](PHASE9_ANALYSIS.md) records this work and its development-only scope.

- A logical-storage measure, and an accuracy-vs-memory sensitivity analysis: buffer ∈ {0, 100, 250, 500, 1000,
  2000} for every buffer model.
- A matched acceptance-budget variant (`max_accept_frac`).
- Utilisation definitions that are comparable across families.
- Saving list-valued diagnostics such as weight histograms.

## 13. Revision history

**Revision 1 (2026-11-28):** initial framework.

**Revision 2 (2026-11-28), after the independent audit:**

- **A5:**
  - uses the bounded trusted buffer only;
  - excluded from gating contrasts;
  - storage description corrected.
- **Statistics:**
  - families, Holm, sidedness and the joint-endpoint rule (intersection–union) defined;
  - duplicate C2 removed;
  - C5 corrected (A1 vs static); the v1 replication (A0) made exploratory;
  - claims linked to inference.
- **Locked-batch protection:**
  - the legacy V2 runner guarded and `run_v2.py` disabled;
  - the guard claim corrected, with test-suite exceptions disclosed.
- **Runner:** ascending batch order enforced; empty batches rejected.
- **Metrics:**
  - contamination undefined without acceptance and NaN for static models;
  - undefined values flagged;
  - flags evaluated per gas.
- **Configuration:** static models follow the shared decision quantile.
- **Memory:** a view's base buffer counted once; figures defined as implementation footprint.
- **Driver:**
  - provenance added (code and data SHA-256, uncommitted-file list, seeds, command line);
  - locked runs require committed code and refuse `--out-root`;
  - completion marker added;
  - eligibility and trust flags saved.
- **Phase 7:** binding tuning-effort rule added.
- **Tests:** 86 benchmark tests and 2 runner/memory tests added.

**Phase 6 audit closure (2026-12-07):** seeded within-batch ordering for benchmark adaptation, explicit
zero-capacity behavior, tests for row-order invariance and buffer limits, and a new development smoke run.
Phase 7 selection is tracked in the [development tuning plan](PHASE7_TUNING.md) and the research log. The
locked benchmark is pending.
