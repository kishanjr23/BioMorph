# BioMorph V2 Phase 8 evaluation and audit

## Primary evaluation

The frozen Phase 7 configuration has hash `0bed28c343b65f88`. Each detector fits and calibrates on
Batch 1, then starts scoring and adapting at Batch 6. The benchmark scores batches 6–10 in order.
Batches 2–5 are excluded from the primary adaptation trajectory. V1 already examined batches 6–10.
This is a locked V2 re-evaluation of a dataset previously seen in V1. The manifest's
`prior_v1_exposure` field marks inclusion of these previously examined reserved batches.

A locked run requires the exact Phase 7 settings and receipt in local Git, written user approval of the
configuration hash, clean committed benchmark and analysis code, five gases, 20 seeds and all 23
detectors. The driver reserves one attempt before evaluating any samples. Its reservation survives an
interruption. An existing locked attempt is reviewed before any recovery decision.

From the local repository root after approval:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B scripts/run_benchmark_v2.py --split locked --config results/v2_dev/phase7/frozen_config.json --locked-approval 0bed28c343b65f88 --tag primary
python -B scripts/analyze_benchmark_v2.py results/v2_locked/primary --verify-only
```

The verifier checks the completion marker and attempt receipt, the recorded configuration and hashes,
every gas/seed/detector combination, shared splits, stored rows, masks and predictions, and the thresholds
used at scoring time. It recomputes AUROC, balanced accuracy, FPR and TPR from the saved sample arrays and
checks the batch and macro tables. The inference command, run against a verified archive with an explicit
`--out` directory, derives its inputs from the same sample arrays.

## Revision-2 analysis

The estimand is the paired difference in batch-macro metrics averaged over seeds and held-out gases.
Use 2,000 draws with seed 20261208. Resample seeds per gas. For each gas and batch, resample physical
observations within the familiar and novel strata. Use the same row weights across detectors and across
selected seeds for that gas and batch, because those seeds score the same physical observations. The
gas-specific resampling is independent across the fixed set of five gases. The bootstrap conditions on
the recorded adaptation paths, predictions and thresholds.

For F1 (five contrasts) and F2 (eleven), adjust the intersection–union p-value across the appropriate
family using Holm. The planned directional statistic sets p to one unless both AUROC and balanced
accuracy improve. To report either direction, also require Holm significance in the joint two-sided
version with concordant endpoint directions. Mixed directions cannot support a joint advantage.
The threshold-degeneracy checks apply to direct claims about a detector. C4 tests the difference
between gating effects. Exploratory pair and mechanism contrasts report intervals.

The false-alarm claim additionally requires the FPR interval wholly below zero, the TPR lower limit
strictly above −0.05, and an unflagged A4 at macro and per-gas levels. The balanced-accuracy endpoint
must be positive under Holm adjustment of its two-sided p-values within the corresponding family.
Development output has confirmatory claim fields set to false.

The protocol compares the complete tuned pipelines. The A4 and aKC-NN encoder settings differ for
Ethanol, Ethylene and Acetaldehyde. A4 versus A1 also includes different selected training settings,
and its encoder differs for Acetaldehyde. Interpret mechanism-specific effects through the matched ablations, including the A3/A4
gating contrast. These limits apply even if the primary family supports an advantage.

## Development validation

Use identical frozen settings, five gases and seeds 0 and 1 for both scenarios. The continuous path
scores and updates from Batch 2 onward. The cold replay starts at Batch 4. Compare the same Batch 4–5
rows as continuous minus cold. This checks how earlier unsupervised adaptation affects subsequent
predictions in development. The test rows were available to Phase 7, so the comparison is exploratory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B scripts/run_benchmark_v2.py --split dev --config results/v2_dev/phase7/frozen_config.json --seeds 2 --out-root results/v2_dev/phase8_development --tag continuous
python -B scripts/run_benchmark_v2.py --split dev --config results/v2_dev/phase7/frozen_config.json --seeds 2 --out-root results/v2_dev/phase8_development --tag cold --dev-start-batch 4
python -B scripts/analyze_benchmark_v2.py results/v2_dev/phase8_development/continuous --cold-dev-run results/v2_dev/phase8_development/cold --out results/v2_dev/phase8_development/analysis
```
