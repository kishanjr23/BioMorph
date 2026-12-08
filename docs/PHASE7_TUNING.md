# BioMorph V2 Phase 7 development selection

The primary evaluation remains Batch 1 fit and calibration followed by a cold start at Batch 6.
Phase 7 opens only batches 1–5. For each of five outer gases, remove all of its rows before constructing
four inner leave-one-familiar-gas-out folds. Toluene stays familiar because it has no rows in batches 3–5.
Within each fold, use the benchmark's seeded 70/30 Batch 1 fit/calibration split and score batches 2–5 in
chronological order before each batch update. Inner pseudo-novel labels enter only after each run.
Use seed 0 uniformly for model selection. The 20-seed evaluation remains pending.

Average AUROC over batches and inner folds with equal weight. Use balanced accuracy of the recorded
predictions as the tie-break, then prefer the first evaluated setting. A failed fold invalidates its
candidate. Log settings, stages, candidate identifiers, per-batch metrics, and errors. Record inner
fold identities, split hashes and row counts. The smoke results played no role in selecting settings.

## Grids and matched comparisons

The ceiling is 72 distinct configurations per detector per outer gas.

- Exhaust the existing static grids. Use all nine KC encoders (2,000 cells × active fractions 0.05, 0.02,
  0.10 × fan-in 7, 4, 12). A1 also varies training depression across the five M1 settings.
- Adaptive Mahalanobis varies λ over 0.05, 0.1, 0.2, 0.5. Adaptive Euclidean kNN, cosine kNN, SVM
  and KC-NN cross their corresponding static grids with buffer or window sizes 100, 250, 500 and 1,000.
  Each also evaluates acceptance quantiles 0.5 and 0.8, including Mahalanobis. Static KC-NN, adaptive KC-NN
  and fly detectors get their own encoder search.
- Select matched gated/naive settings jointly by averaging both detectors' fold metrics. Their model,
  encoder and online parameters stay identical. Gates use the same algorithm and may select different
  acceptance quantiles across detector families. Equivalent naive trajectories at both quantiles reuse their
  computed scores, and both distinct paired configurations are recorded.
- For A3/A4, first exhaust the nine encoders at the default memory, then cross five training depression
  settings with floors 0, 0.01 and 0.05 at the leading encoder. With the leading encoder and training memory,
  cross online depression 0.8, 0.5 and 0.95, recovery 0.01, 0 and 0.05, and the two acceptance quantiles
  at cap 5. Then vary the depression cap over 5, 1, 3, 10 and 20 with the leading online settings. Fill the
  remaining budget from the full grid in a predeclared order randomized with seed 7, skipping settings
  already evaluated, and choose the best across all stages. The default settings are in `phase7.py`.
- Evaluate A2 and A5 once at the A3/A4 winner for each outer gas. A2 disables recovery and A5 adds
  trusted retention (fixed capacity 500 and trust quantile 0.5). Inheriting the winning settings preserves
  these mechanism contrasts. The Phase 6 default decision quantile 0.95 applies throughout.
- A4 vs adaptive KC-NN and A1 vs static KC-NN compare complete detectors where their selected encoders
  differ. A tuned A0 retains the V1 binary memory mechanism. Its encoder can differ from historical V1.

## Reproduction

From the repository root in a working local Python environment:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B scripts/tune_benchmark_v2.py --workers 5
python -B scripts/tune_benchmark_v2.py --validate-only
```

Completed per-outer-gas groups can be resumed on the same source, plan, dataset, and dependency versions.
Reproduce the Phase 7 audit using source commit `df02d13d`. The Phase 8 driver uses the frozen configuration as an input.
The validated frozen file and its hash are written under `results/v2_dev/phase7/`. Running a locked
benchmark requires a separate approval for that exact hash.

The completed selection is recorded in [the research log](RESEARCH_LOG.md) and the [frozen configuration](../results/v2_dev/phase7/frozen_config.json).
