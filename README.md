# BioMorph V2 electronic nose novelty detection

BT232TD Bioinspired Engineering. **Phase 10 reporting is complete.** BioMorph evaluates a fruit-fly-inspired familiarity memory against conventional detectors under long-term gas-sensor drift.

## Results

The locked benchmark used Batch 1 for fit and calibration, began adaptation at Batch 6, and evaluated batches 6–10 with five held-out gases, 20 seeds, and 23 detectors. V1 had already examined those batches. The verified archive and paired analysis record the completed run and its uncertainty.

A4 recorded **0.547 AUROC** and **50.9% balanced accuracy**. Against gated Mahalanobis, the paired effects were **−0.0482 AUROC** (95% CI −0.0611 to −0.0354) and **−4.47 percentage points** balanced accuracy (95% CI −5.93 to −3.11). None of the five primary comparisons established an A4 advantage. The detection checks also ruled out a formal reverse-superiority claim for gated Mahalanobis. [Detector intervals](results/v2_analysis/phase9_primary/detectors.csv) · [Paired comparisons](results/v2_analysis/phase9_primary/contrasts.csv)

On development batches 2–5, A4 used **29.6 kB** of compact logical model state under the documented accounting, versus **106.6 kB** for gated KC-NN. Their development balanced accuracies were **52.3%** and **66.6%**, respectively. Equal update quotas did not improve A4. [Development sensitivity](results/v2_dev/phase9_sensitivity/macro.csv) · [Methods and limitations](docs/PHASE9_ANALYSIS.md)

## Report and evidence

| Artifact | Contents |
|---|---|
| [Research report PDF](report/BioMorph_V2_Research_Report.pdf) · [Editable Word report](report/BioMorph_V2_Research_Report.docx) | Methods, findings, uncertainty, tradeoffs and source guide |
| [Approved configuration](results/v2_report/config.json) · [Locked manifest](results/v2_report/manifest.json) | Frozen hash `0bed28c343b65f88` and recorded run provenance |
| [Reporting snapshot](results/v2_report/) | Hash-checked locked macro, gas, batch and split tables used by the dashboard |
| [Research log](docs/RESEARCH_LOG.md) · [Benchmark protocol](docs/BENCHMARK_PROTOCOL_V2.md) | Decisions and checks for Phases 1–10 |
| [Historical V1 report](report/BT232TD_EL_Report.pdf) | Original departmental report |

The reporting snapshot contains the exact published tables and original manifest. The **193 MB raw prediction archive** remains in the local checkout at `results/v2_locked/primary/`. Full replay and archive verification require that directory and the original files `data/raw/Dataset/batch1.dat` through `batch10.dat`. The report and default V2 dashboard use the smaller snapshot.

## Setup and run locally

Use Python 3.14 on Windows for the pinned environment. From the repository root in PowerShell:

```powershell
py -3.14 -m venv ..\biomorph-v2-env
$BioMorphPython = '..\biomorph-v2-env\Scripts\python.exe'
& $BioMorphPython -m pip install -r requirements-v2.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $BioMorphPython -B -m streamlit run app\streamlit_app.py
```

The dashboard opens on the presentation view. Switch between three archived A4 predictions and reveal the actual gas, then show the locked benchmark and the development storage comparison. The presentation runs offline from the small reporting snapshot. Open **Evaluation details and downloads** for the full V2 results, report, and V1 archive.

To check the presentation examples against the full local benchmark archive, run `& $BioMorphPython -B -m app.presentation_cases --check`.

## Reproduce the reporting checks

The locked benchmark was already executed once. The commands below work from its saved predictions. Use a fresh output directory for a second analysis.

```powershell
& $BioMorphPython -B scripts\analyze_benchmark_v2.py results\v2_locked\primary --verify-only
& $BioMorphPython -B -m pytest -q -p no:cacheprovider
& $BioMorphPython -B scripts\analyze_benchmark_v2.py results\v2_locked\primary --out results\v2_analysis\phase9_recheck
& $BioMorphPython -B scripts\phase9_sensitivity.py --out results\v2_dev\phase9_sensitivity_recheck --workers 5
& $BioMorphPython -B report\build_v2_report.py
powershell -File report\export_v2_pdf.ps1
& $BioMorphPython -B report\build_v2_report.py --package ..\BioMorph_V2_Reporting_Package.zip
```

The PDF export uses Microsoft Word on Windows. The repository stores the finished PDF and DOCX. Phase 7 tuning can be reproduced at commit `df02d13d`. The primary Phase 8 scoring command and the cold-start design are recorded in the [Phase 8 evaluation plan](docs/PHASE8_EVALUATION.md).
