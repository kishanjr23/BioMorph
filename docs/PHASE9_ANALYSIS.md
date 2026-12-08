# BioMorph V2 Phase 9 analysis

## Locked inference

Analyze the recorded Phase 8 predictions once with the precommitted revision-2 script. The script
checks the archive, resamples paired predictions for 2,000 draws and reports the five F1 and eleven
F2 contrasts. Use its family-corrected joint endpoint rule for primary and secondary conclusions.
Review A2 versus A3, A3 versus A4, and A5 versus A4 as mechanism contrasts. Treat A4 versus A1 as a
comparison of tuned pipelines. The two pipelines can differ in training parameters and encoder settings.
V1 previously examined the locked batches. The inference conditions on recorded adaptation
trajectories and the five tested gases.

## Locked findings

The Phase 8 manifest, configuration `0bed28c343b65f88`, and the precommitted analysis hash verified.
The analysis used all 11,500 detector-batch cells and 2,000 paired bootstrap draws. The independent
audit checked 258 contrasts, reproduced their point estimates and Holm corrections, and checked the
protocol claim flags. No primary comparison supported A4's architectural advantage or a false-alarm
benefit under the prespecified rules.

| Gated comparator | A4 minus comparator AUROC (95% CI) | A4 minus comparator balanced accuracy, pp (95% CI) | Joint either-direction Holm p |
|---|---:|---:|---:|
| Mahalanobis | −0.0482 [−0.0611, −0.0354] | −4.47 [−5.93, −3.11] | 0.0025 |
| Euclidean kNN | −0.0372 [−0.0496, −0.0253] | −2.68 [−3.89, −1.55] | 0.0025 |
| Cosine kNN | −0.0236 [−0.0346, −0.0136] | −0.38 [−1.23, 0.45] | 0.7160 |
| One-class SVM | −0.0257 [−0.0398, −0.0113] | −2.57 [−3.64, −1.47] | 0.0030 |
| KC-NN | +0.0109 [−0.0021, 0.0224] | +0.27 [−0.65, 1.13] | 0.7160 |

The macro or per-gas detection flags disqualified the three low-p-value comparators from a formal
reverse-superiority claim. A4 itself was flagged for Ammonia. Its macro AUROC was 0.547 (95% CI
0.535–0.559) and balanced accuracy was 50.9% (95% CI 49.9–51.8%).

A4 and frozen graded A1 had near-zero differences on both primary endpoints. In the matched
within-family gating interaction, Euclidean kNN gained more from gating than the fly memory on both
endpoints (joint either-direction Holm p = 0.0055). The A3 versus A4 exploratory interval favored A3
on both endpoints. A5 versus A4 yielded a near-zero difference. The matched design isolates
gating or trusted retention in those contrasts. The complete pipeline comparison with A1 has
additional setting differences.

Ammonia detection was 34.2% at the operational threshold. The A4 gate admitted 57.2% of samples
for online updates in this outer gas, compared with less than 0.1% each for Ethanol and Ethylene.
Overall macro contamination was 12.6% with empty accepted sets treated as undefined. A4 made no
admissions in 302 of 500 gas-seed-batch cells. These post-run diagnostics establish variation in the
gate’s behavior across gases under sensor drift. The locked inference used the recorded Phase 8 outputs.

## Development sensitivity

Use the frozen settings on Batch 1 fit and calibration and batches 2–5 for scoring and adaptation.
Use all five outer gases and seeds 0 and 1. Phase 7 used these batches for selection, so the results
are exploratory.

- Sweep online buffer capacities 0, 100, 250, 500, 1,000 and 2,000 for both variants of adaptive
  Euclidean kNN, cosine kNN, one-class SVM and KC-NN, and for A5. Capacity zero still retains the
  Batch 1 model. A5 continues updating its synaptic weights at capacity zero.
- In the capped-gate arm, keep each detector’s confidence eligibility rule and cap accepted rows
  at 10% per batch. Realized counts can fall below the cap. In the equal-quota arm, accept exactly
  floor(10% × batch size) of the lowest-score observations for each detector. This substitutes a
  rank quota for the eligibility rule, with gate-independent equal admission counts. The trust
  threshold, decision threshold and recalibration rules are preserved.
- Count compact logical model state, Batch 1 reference storage and retained online storage
  separately. Use float64 feature values and weights, bit-packed KC codes, and one byte per
  sensor index in the wiring. Use packed symmetric precision matrices for Mahalanobis. Use
  reference indices and float64 coefficients for SVM supports. Exclude wiring duplication,
  language overhead, temporary workspaces, shared standardization and calibration data, and
  nominal scalar settings. These accounting choices are independent of implementation bytes.
  Compare online fill as retained online bytes divided by allocated online bytes where capacity
  is positive. Fixed-state detectors have no online buffer fill. The results characterize model
  storage under this accounting convention.
- Save the ten-bin fly weight histograms from the development updates. The locked archive stores
  scalar diagnostics and recorded predictions.

## Development findings

At the same 10% per-batch rank quota, A4's AUROC was 0.486 and balanced accuracy was 50.5%.
The frozen development run scored 0.556 and 52.3%, respectively. The capped-confidence arm averaged
4.4% admissions for A4 and had 49.6% balanced accuracy. Its realized admission fraction illustrates
why an equal cap and an equal admission count answer different questions.

The A5 trusted buffer added little on batches 2â€“5. At capacity 0 it matched A4's 52.3% balanced
accuracy. At capacity 500 it reached 52.2% and increased the mean logical footprint from 29.6 kB
to 71.9 kB. Under the same accounting, gated KC-NN with its frozen capacity used 106.6 kB and scored
66.6% balanced accuracy. These are development trade-offs at the tested seeds and settings.

The audit matched all ten development split hashes and reproduced the frozen control metrics from
Phase 8. It checked 3,360 detector-batch records, the exact update quotas, zero-capacity storage,
and 640 histograms containing 2,000 weights each.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B scripts/analyze_benchmark_v2.py results/v2_locked/primary --out results/v2_analysis/phase9_primary
python -B scripts/phase9_sensitivity.py --workers 5
python -B scripts/phase9_review.py
```
