# Phase 5: controlled online adaptation (A0–A5): design, implementation and results

**Status:** implemented and tested. Real-data results use **development Batches 2–5 only**; locked Batches 6–10
were never run (the runner refuses them). Phase 6 has not started.
**Branch:** `experiment/adaptive-mushroom-body-v2` · **Date:** 2026-11-27 · **Related:** `MEMORY_DESIGN_SPEC.md`, `RESEARCH_LOG.md`

---

## 1. Is sample-level chronological order reliable? **No.**

The UCI page gives only batch-level months. Row order inside each batch file was tested directly by counting
gas-label runs (one run = a maximal block of consecutive rows of the same gas):

| Batch | Rows | Label runs | Expected if random | Longest single-gas block |
|---|---|---|---|---|
| 1 | 445 | 9 | 366 | 88 |
| 2 | 1,244 | 14 | 889 | 525 |
| 3 | 1,586 | 8 | 1,237 | 480 |
| 6 | 2,300 | 11 | 1,781 | 466 |
| 7 | 3,613 | 1,823 | 2,989 | 53 |
| 10 | 3,600 | **3,600** | 3,002 | **1** (perfect alternation) |

Most batches are sorted into single-gas blocks, and batch 10 is an artificial interleave. Row order therefore
reflects how the files were assembled, not acquisition time. Consequences:

- **Real data: batch-causal adaptation only** (primary experiment). Score the whole next batch with the current
  state, record everything, then update.
- **Synthetic data: per-sample test-then-update**, because there the time order is known.
- No experiment treats file row order as physical time.

## 2. Protocol (implemented in `src/flyodor/adaptive_runner.py`)

For each batch b (real) or sample t (synthetic):

1. preprocess with the frozen Batch-1 standardiser;
2. compute the KC codes;
3. compute the novelty score with the current memory (**pure**: tested to leave the memory unchanged);
4. record score and prediction, together with the threshold in force;
5. decide eligibility, acceptance and trust **from the model's own scores only**;
6. update the memory, and optionally recalibrate the thresholds from historical data;
7. move on.

Labels are read only by `evaluate_adaptation`, after the run. Default real-data batches are `(2, 3, 4, 5)`;
batches 6–10 raise `PermissionError` unless `allow_locked=True`, reserved for the Phase 8 locked evaluation.

## 3. Variants (`src/flyodor/adaptation.py`)

| Variant | Online | Gate | Recovery | Trusted retention | Role |
|---|---|---|---|---|---|
| A0 frozen binary | no | — | — | — | v1 reference (δ = 0) |
| A1 frozen graded | no | — | — | — | graded memory, no adaptation |
| A2 online, no recovery | yes | **no** | no | no | **naive negative control**: updates on every sample |
| A3 online + recovery | yes | no | yes | no | isolates recovery (vs A2) |
| A4 gated + recovery | yes | **yes** | yes | no | main candidate; isolates the gate (vs A3) |
| A5 gated + recovery + trusted | yes | yes | yes | **yes** | trusted-memory retention (see §5.4) |

Memory update (`ControlledAdaptiveMemory`), with n_j = number of accepted samples activating KC j, capped at
n_cap:

```
w_j <- max(w_min, w_j · δ_a^{n_j})           depression, accepted samples only
w_j <- w_j + ε_a (1 − w_j)                   recovery (timing below), bounded by 1
A5: cells supported by the trusted buffer (Batch-1 core + trusted online samples, FIFO-bounded) skip recovery
```

**Recovery timing** (`recovery_mode`), configurable:

- `none`;
- `every_update` (= once per batch in the batch runner);
- `periodic(k)` (synthetic streams: every 200 samples);
- `inactivity(n)`: only cells idle for at least n updates.

## 4. Safeguards → implementation

| Requirement | Implementation | Test |
|---|---|---|
| Separate novelty prediction from adaptation eligibility | three thresholds from Batch-1 calibration quantiles: decision q = 0.95, accept q = 0.8, trust q = 0.5 | `test_decide_separates_prediction_eligibility_and_trust` |
| Conservative learning thresholds | accept and trust are stricter than the decision threshold | same |
| Highly novel observations never enter trusted memory | trust requires accept **and** score ≤ τ_trust | `test_untrusted_samples_never_enter_the_buffer`, scenarios 4 and 5 |
| Limit memory updates | per-cell cap n_cap = 5; optional per-update budget (most familiar first); floor w_min | `test_update_depresses_only_accepted_cells_with_cap_and_floor`, `test_decide_budget_keeps_most_familiar` |
| Configurable recovery timing | `recovery_mode` ∈ {none, every_update, periodic, inactivity} | `test_recovery_timing_modes`, `test_recovery_after_inactivity_only_for_idle_cells` |
| Contamination tracked with labels only after prediction | `evaluate_adaptation` (only function that reads labels) | `test_contamination_is_computed_after_the_run` |
| Scoring does not modify state | `score()` is pure | `test_scoring_never_changes_state` |
| Experiment states isolated | a fresh detector per run from a factory; no global state | `test_runs_are_isolated_and_reproducible` |
| Temporal causality | a batch is scored before its own update | `test_batch_causality_on_dev_batches` |
| No test labels in adaptation | shuffling all test labels leaves every decision unchanged | `test_test_labels_never_influence_runs` |
| Locked batches protected | runner refuses batches 6–10 by default | `test_runner_refuses_locked_batches` |

## 5. Design iterations found during synthetic exploration (no real data used)

1. **Online depression must match the training rule.** With δ_a = 0.95, accepted drifted samples barely
   depressed their newly recruited KCs, so no variant could follow any drift. Default changed to δ_a = 0.8
   (depression rate 0.2).
2. **Recovery must follow time, not the number of updates.** Per-sample recovery erased the memory within
   2,000 samples (false alarms 1.0). Recovery now runs once per batch (real data) or every 200 samples (synthetic).
3. **Gate lock-out, fixed by recalibration.** Gate thresholds are in Batch-1 score units. Recovery slowly
   inflates every score, so after some time *nothing* was accepted and every sample was flagged, even with no
   drift (A4 false alarms 1.0). Fix: after each update, recompute all thresholds by re-scoring the **Batch-1
   calibration samples** under the current memory. These are historical and familiar by construction, so no
   test label is involved. Every threshold change is logged.
4. **A5 (trusted retention) is not justified as a primary candidate.**
   - Even with deliberately fast recovery, a familiar class absent for 1,200–1,500 samples returned with ≤ 8%
     false alarms in every variant, because recalibration on its own calibration samples already prevents
     forgetting-induced false alarms.
   - Retention also stops the gate from loosening, which **hurt** gradual-drift tracking (late FPR 0.99 vs 0.31).
   - A5 stays implemented for the Phase 8 ablation "trusted-memory retention".
5. **A floor w_min > 0 compresses the score range.** Every score becomes ≥ w_min, which narrows the
   familiar/novel gap (seen in scenario 3). This is relevant to the Phase 7 grid {0, 0.01, 0.05}.
6. **Evaluation bug found and fixed.** Threshold-dependent metrics were first recomputed with the *final*
   recalibrated threshold for every batch. They now use the recorded per-sample predictions; regression tests
   added. The invalid first diagnostic outputs are kept in `results/v2_dev/phase5_superseded_eval_bug/`.

Online defaults after these iterations (synthetic-only basis; Phase 7 tunes them on Batches 1–5): δ_a = 0.8,
ε_a = 0.01, n_cap = 5, q_accept = 0.8, q_trust = 0.5, recalibration on, buffer 500.

## 6. Results

### 6.1 Synthetic scenarios

Last quarter of each 2,000-sample stream; drift offset 1.0; 10% or 20% novel samples.

| Scenario | A0 / A1 FPR | A2 naive FPR / TPR / contam. | A3 FPR / TPR | **A4 FPR / TPR / contam.** | A5 FPR / TPR |
|---|---|---|---|---|---|
| Gradual drift | 0.99 / 1.00 | 0.29 / 0.38 / 10.9% | 0.09 / 0.18 | **0.31 / 1.00 / 0%** | 0.99 / 1.00 |
| Abrupt drift | 1.00 / 1.00 | 0.18 / 0.48 / 10.9% | 0.03 / 0.18 | 1.00 / 1.00 / 0% | 1.00 / 1.00 |
| No drift, 20% novel | 0.09 / 0.11 | 0.10 / 0.16 / 20.7% | 0.08 / 0.13 | 0.09 / 1.00 / 0% | 0.10 / 1.00 |

- **Gated adaptation follows gradual drift without learning the novel class.**
- **No gated variant follows abrupt drift.** A step change is indistinguishable from novelty, and the gate
  refuses it by design.
- **The naive controls cut false alarms only by learning the novel class** (detection 13–48%). That is the
  failure the instructions require us to reject.

All nine required scenarios are encoded as tests in `tests/test_synthetic_scenarios.py` (11 tests): gradual drift,
abrupt drift, repeated familiar, single novel, repeated novel, catastrophic forgetting, saturation, contamination,
and recovery after inactivity.

### 6.2 Real data, development batches 2–5 only

5 held-out gases × 20 seeds; macro over batches; a priori online defaults. Development data: no statistical tests,
no claims.

| Variant | AUROC | Familiar FPR | Novel detection | Contamination | Accepted per batch |
|---|---|---|---|---|---|
| A0 frozen binary | 0.590 | 0.689 | 0.803 | — | 0 |
| A1 frozen graded | 0.597 | 0.689 | 0.796 | — | 0 |
| A2 naive | 0.572 | 0.334 | 0.409 | 20.0% | 797 |
| A3 online + recovery | 0.572 | 0.322 | 0.394 | 20.0% | 797 |
| **A4 gated + recovery** | **0.601** | **0.660** | **0.781** | **8.0%** | **62** |
| A5 + trusted | 0.599 | 0.676 | 0.789 | 7.3% | 57 |

**Interpretation (development only):**

- On real data gated adaptation changes little: A4 vs A1 is about −3 points FPR, −1.5 points detection and
  +0.004 AUROC.
- It accepts few samples (62 per batch, out of ~800). Consistent with §6.1, the real batch-to-batch changes (months
  apart) look more like the abrupt synthetic case than the gradual one.
- Contamination is 8%, not 0%: on real data some withheld-gas samples score as familiar (AUROC ≈ 0.6) and pass
  the gate.
- The naive controls again reduce false alarms only by learning the withheld gas.
- No conclusion about Batches 6–10 is possible or implied.

## 7. Logs produced (`results/v2_dev/phase5/`)

| Log | File / columns |
|---|---|
| Accepted and rejected adaptation samples | `*_samples.csv`: eligible, accepted, trusted per sample; `*_updates.csv`: n_accepted, n_rejected |
| Memory weight distributions | `*_updates.csv`: w_bin0 … w_bin9 (10-bin histogram) |
| Synaptic saturation | frac_silenced, frac_at_floor, frac_untouched, mean_w |
| Recovery activity | cells_recovered, recovery_gain, cells_protected |
| Threshold changes | tau_decision / tau_accept / tau_trust, and the `*_next` values after recalibration |
| Novelty score distributions | score_q05 … score_q95 per batch; per-sample scores |
| Adaptation contamination | `real_dev_metrics.csv`: accepted_novel, contamination, novel/familiar acceptance rates |

Figures (`figures/`): synthetic rates over time (gradual, abrupt, mixed); saturation and recovery; real-dev per-batch
AUROC, FPR, detection and contamination; acceptance and threshold trajectories; weight distribution; score
distributions.

## 8. Superseded Phase 4b artefacts (kept, not used further)

`src/flyodor/registry_v2.py`, `scripts/run_v2.py`, `scripts/stats_v2.py` and `memory_v2.AdaptiveMemory` (M3) were
built for the Phase 4b design, which evaluated Batches 2–10 together. That run was **stopped before any evaluation**
when Phase 7 designated Batches 6–10 as locked. Only Batch-1 tuning was written (`results/v2/tuning_v2.json`). The
M0–M2 memories and `FlyDetectorV2` remain in use.

## 9. Open items for Phases 6–7

- Fair adaptive conventional baselines must use the same batch-causal schedule, the same gate (q_accept), the same
  recalibration from Batch-1 calibration data, and comparable buffer limits. Existing `baselines_v2.py` needs
  recalibration support and an adaptive KC nearest-neighbour detector.
- The online defaults here come from synthetic data only; Phase 7 should tune δ_a, ε_a, q_accept, w_min and the
  buffer size on Batches 1–5 with the nested leave-one-familiar-gas-out procedure.
- Abrupt drift is a structural limit of score-gated adaptation, not a tuning problem.
