"""Generate the V2 research report and compact reporting package from verified tables."""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from v2_evidence import (A4, ANALYSIS, FROZEN, GASES, KC, LOCKED_FILES, MAHA, REPLAY, REVIEW, ROOT,
                         SENSITIVITY, SNAPSHOT, checked, digest, load_evidence, records, refresh_snapshot)

REPORT = ROOT / "report/BioMorph_V2_Research_Report"


def fmt(row, key, scale=1, places=3):
    return f"{float(row[key]) * scale:.{places}f}"


def interval(row, metric, scale=1, places=3, paired=False):
    prefix = "d_" if paired else ""
    val = fmt(row, prefix + metric, scale, places)
    lo, hi = (fmt(row, f"{p}_{metric}", scale, places) for p in ("lo", "hi"))
    return f"{val} [{lo}, {hi}]"


def report(evidence):
    from docx import Document
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    doc.core_properties.title = "BioMorph V2 Electronic Nose Novelty Detection"
    doc.core_properties.subject = "BT232TD Bioinspired Engineering research report"
    doc.core_properties.author = "BioMorph project team"
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin, sec.bottom_margin, sec.left_margin, sec.right_margin = (
        Inches(0.72), Inches(0.68), Inches(0.78), Inches(0.78))
    sec.footer_distance = Inches(0.34)
    for name, font, size, before, after in [
        ("Normal", "Calibri", 11, 0, 8), ("Title", "Calibri", 38, 0, 6),
        ("Subtitle", "Calibri", 17, 0, 16), ("Heading 1", "Calibri", 27, 0, 12),
        ("Heading 2", "Calibri", 15, 10, 5), ("Caption", "Calibri", 9, 5, 10),
    ]:
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = font, Pt(size), RGBColor(0, 0, 0)
        style.font.bold = name in ("Title", "Heading 1", "Heading 2")
        style.font.italic = False
        style.paragraph_format.space_before, style.paragraph_format.space_after = Pt(before), Pt(after)
        style.paragraph_format.line_spacing = 1.13
        bdr = style.element.find(".//" + qn("w:pBdr"))
        if bdr is not None:
            bdr.getparent().remove(bdr)

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("BioMorph V2  ·  ").font.size = Pt(9)
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    footer._p.append(page)

    def heading(text):
        doc.add_heading(text, 2)

    def paragraph(text):
        doc.add_paragraph(text)

    def caption(text):
        doc.add_paragraph(text, "Caption")

    def new_page(title):
        doc.add_page_break()
        doc.add_heading(title, 1)

    def table(headers, rows, widths):
        t = doc.add_table(rows=1, cols=len(headers))
        t.autofit = False
        for column, width in zip(t.columns, widths):
            column.width = Inches(width)
        h = OxmlElement("w:tblHeader")
        t.rows[0]._tr.get_or_add_trPr().append(h)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            b = OxmlElement("w:" + edge)
            for a, v in (("val", "single"), ("sz", "4"), ("color", "D9D9D9")):
                b.set(qn("w:" + a), v)
            borders.append(b)
        t._tbl.tblPr.append(borders)
        margins = OxmlElement("w:tblCellMar")
        for side, twips in (("top", "80"), ("bottom", "80"), ("left", "112"), ("right", "112")):
            e = OxmlElement("w:" + side)
            e.set(qn("w:w"), twips)
            e.set(qn("w:type"), "dxa")
            margins.append(e)
        t._tbl.tblPr.append(margins)
        for i, cells in enumerate([headers, *rows]):
            row = t.rows[0] if i == 0 else t.add_row()
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for j, (cell, text, width) in enumerate(zip(row.cells, cells, widths)):
                cell.width = Inches(width)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.06
                run = p.add_run(text)
                run.font.size = Pt(9.5)
                run.bold = i == 0
                if i == 0 or i % 2 == 0:
                    s = OxmlElement("w:shd")
                    s.set(qn("w:fill"), "E7EEE9" if i == 0 else "F5F7F6")
                    cell._tc.get_or_add_tcPr().append(s)
        return t

    m, summary = evidence["manifest"], evidence["summary"]
    macro, ci = evidence["macro"], evidence["intervals"]
    f1 = evidence["f1"]
    run_label = f"{len(m['gases'])} gases, {len(m['seed_list'])} seeds and {len(m['detectors'])} detectors"
    cells = len(m["gases"]) * len(m["seed_list"]) * len(m["detectors"]) * len(m["batches"])
    n_primary = sum(r["supports_joint_advantage"] == "True" for r in f1)
    r_maha = next(r for r in f1 if r["model_b"] == MAHA)
    dev = evidence["dev"]
    a4_gas = {int(r["heldout_gas"]): r for r in evidence["gas"] if r["detector"] == A4}
    replay = next(r for r in records(REPLAY / "continuous_vs_cold.csv") if r["detector"] == A4)
    c3 = next(r for r in evidence["f2"] if r["contrast"] == "C3")
    c4 = [r for r in evidence["f2"] if r["contrast"] == "C4" and r["supports_reverse_advantage"] == "True"]
    labels = {A4: "Fly A4", MAHA: "Gated Mahalanobis", KC: "Gated KC-NN",
              "akNN-E [gated]": "Gated Euclidean kNN", "akNN-cos [gated]": "Gated cosine kNN",
              "aOCSVM [gated]": "Gated one-class SVM"}

    doc.add_paragraph("BioMorph V2", "Title")
    doc.add_paragraph("Electronic Nose Novelty Detection Under Sensor Drift", "Subtitle")
    caption("BT232TD Bioinspired Engineering  ·  Final research report  ·  9 December 2026")
    heading("Research question and answer")
    paragraph("Can a fly-inspired familiarity memory distinguish unfamiliar gases as an electronic nose drifts over time? "
              f"The tested A4 pipeline met the superiority criterion in {n_primary} of {len(f1)} primary comparisons. "
              "Its compact state is the clearest engineering tradeoff observed in the development experiments.")
    table(("Detector", "Macro AUROC [95% CI]", "Balanced accuracy [95% CI] (%)"),
          [(labels[name], interval(ci[name], "auroc"), interval(ci[name], "balanced_accuracy", 100, 1))
           for name in (A4, MAHA, KC)], (2.17, 2.15, 2.62))
    caption("Table 1. Locked estimates. Source 1 and Source 2.")
    heading("Model and evaluation")
    paragraph("The study uses the UCI Gas Sensor Array Drift Dataset (DOI 10.24432/C5RP6W). The fly-inspired "
              "encoder standardizes sensor features and projects them into sparse Kenyon-cell codes. "
              "A4 scores novelty from synaptic familiarity weights and updates the memory only after recording predictions "
              "for the batch. Confidence gating limits updates and synaptic recovery allows unused weights to regain sensitivity.")
    paragraph(f"Batch {m['fit_calibration_batch']} supplied fitting and calibration. Model selection used batches 2–5 and "
              f"left the outer gas out of its tuning folds. The locked evaluation was a cold start at Batch {m['first_update_batch']}. "
              f"It scored batches {m['batches'][0]}–{m['batches'][-1]} chronologically for {run_label}. "
              "The locked adaptation trajectory skipped batches 2–5. V1 previously examined the locked batches.")
    paragraph(f"The archive contained {cells:,} detector-by-batch records. Phase 9 analyzed the recorded predictions "
              f"with {summary['replicates']:,} paired bootstrap draws. The reported uncertainty conditions on the tested gases "
              "and recorded adaptation trajectories.")

    new_page("Locked Comparisons")
    paragraph("Each effect is A4 minus the gated comparator. The primary rule requires jointly supported gains in AUROC "
              "and balanced accuracy after Holm adjustment and passage of the detection checks. The two-sided joint p-values "
              "also identify concordant effects in the reverse direction.")
    table(("Gated comparator", "AUROC difference [95% CI]", "Balanced accuracy difference [95% CI] (pp)", "Joint Holm p"),
          [(labels[r["model_b"]].removeprefix("Gated "), interval(r, "auroc", paired=True),
            interval(r, "balanced_accuracy", 100, 2, paired=True), fmt(r, "p_joint_either_direction_holm", 1, 4))
           for r in f1], (1.55, 1.95, 2.42, 1.02))
    caption("Table 2. The five primary comparisons. pp = percentage points. Source 3.")
    heading("What the comparisons establish")
    paragraph(f"A4's balanced accuracy was {abs(float(r_maha['d_balanced_accuracy'])) * 100:.2f} points lower than gated "
              f"Mahalanobis and its AUROC was {abs(float(r_maha['d_auroc'])):.4f} lower. "
              f"Mahalanobis triggered low-detection flags for "
              f"{int(float(macro[MAHA]['n_gases_flag_rejects_novelty']))} held-out gases, which blocks a formal "
              "reverse-superiority claim under the protocol. A4's small point gains against gated KC-NN were uncertain "
              "because both intervals included zero.")
    paragraph(f"The A4 versus frozen graded A1 comparison produced an AUROC difference of {interval(c3, 'auroc', paired=True)} "
              f"and a balanced accuracy difference of {interval(c3, 'balanced_accuracy', 100, 2, paired=True)} points. "
              "The complete A4 and A1 settings also differ, which limits attribution to adaptation alone.")
    if len(c4) == 1 and "akNN-E" in c4[0]["terms"]:
        paragraph(f"The secondary matched interaction favored gating within Euclidean kNN over gating within the fly "
                  f"memory on both endpoints (joint Holm p = {fmt(c4[0], 'p_joint_either_direction_holm', 1, 4)}). "
                  "The exploratory A5 trusted-buffer comparison was close to zero. Source 3 and Source 4.")
    paragraph(f"A4's locked false-alarm rate was {fmt(macro[A4], 'fpr', 100, 1)}% and its novel detection rate was "
              f"{fmt(macro[A4], 'tpr', 100, 1)}%. Its low detection on Ammonia triggered a protocol flag. "
              "No primary comparison met the false-alarm claim criteria. Source 1 and Source 3.")

    new_page("Detection and Storage Tradeoffs")
    paragraph("Held-out gases show different failure modes at the operating threshold. AUROC measures score ranking, "
              "while detection and false alarms measure the decisions the model actually made.")
    table(("Held-out gas", "AUROC", "False alarms (%)", "Novel detection (%)"),
          [(name, fmt(a4_gas[i], "auroc"), fmt(a4_gas[i], "fpr", 100, 1), fmt(a4_gas[i], "tpr", 100, 1))
           for i, name in GASES.items()], (2.02, 1.10, 1.78, 2.04))
    caption("Table 3. A4 locked results by gas. Source 1.")
    heading("Exploratory development sensitivity")
    paragraph("The matched-quota replay gave each detector the same per-batch count of lowest-scoring samples for "
              "updates. In this two-seed development study, the quota reduced both A4 AUROC and balanced accuracy. "
              "Logical storage uses a compact accounting model for detector state. Implementation footprint includes "
              "the actual data representations and copies retained by the code.")
    wanted = [(A4, "frozen", "A4 frozen gate"), (A4, "equal_quota", "A4 equal 10% quota"),
              (KC, "frozen", "Gated KC-NN")]
    dev_rows = []
    for name, arm, label in wanted:
        row = next(r for r in dev if r["detector"] == name and r["arm"] == arm)
        dev_rows.append((label, fmt(row, "auroc"), fmt(row, "balanced_accuracy", 100, 1),
                         fmt(row, "logical_bytes", .001, 1), fmt(row, "model_bytes_final", .000001, 2)))
    table(("Development run", "AUROC", "Balanced accuracy (%)", "Logical state (kB)", "Implementation (MB)"),
          dev_rows, (2.07, .76, 1.45, 1.19, 1.47))
    caption("Table 4. Batches 2–5 and seeds 0 and 1. Source 5.")
    a5 = {int(row["override_capacity"]): row for row in dev
          if row["detector"].startswith("Fly A5") and row["arm"] == "buffer"}
    paragraph(f"The six-capacity sweep found little improvement from A5 trusted retention. Moving from zero to "
              f"500 trusted samples changed balanced accuracy from {fmt(a5[0], 'balanced_accuracy', 100, 1)}% "
              f"to {fmt(a5[500], 'balanced_accuracy', 100, 1)}%. Source 5.")
    paragraph(f"In the separate continuous adaptation replay, evaluating the same batches 4–5 after earlier updates "
              f"changed A4 false alarms by {float(replay['fpr']) * 100:+.1f} points and novel detection by "
              f"{float(replay['tpr']) * 100:+.1f} points relative to the Batch 4 cold replay. These development batches "
              "also informed model selection. Source 6.")

    new_page("Evidence and Reproduction")
    paragraph(f"Frozen configuration {m['config_hash']}. The benchmark ran at commit {m['git_commit'][:8]} and completed "
              f"on {m['finished'].split()[0]}. The archived manifest contains the code, analysis, dataset and payload hashes. "
              "The report snapshot retains the original manifest and the published table bytes.")
    heading("Source tables")
    for line in [
        "1. Locked detector, gas and batch tables — results/v2_report/ (macro.csv, per_gas.csv, per_batch_mean.csv).",
        "2. Detector estimates with confidence intervals — results/v2_analysis/phase9_primary/detectors.csv.",
        "3. Paired estimates, intervals, joint Holm p-values and claim flags — results/v2_analysis/phase9_primary/contrasts.csv.",
        "4. Mechanism comparisons and gas-by-batch diagnostics — results/v2_analysis/phase9_review/.",
        "5. Development capacity and admission results — results/v2_dev/phase9_sensitivity/macro.csv.",
        "6. Development continuity comparison — results/v2_dev/phase8_development/analysis/continuous_vs_cold.csv.",
    ]:
        paragraph(line)
    heading("Commands from the project root")
    paragraph("Use the pinned Python environment in the project README. Full verification requires the local locked archive "
              "and the sensor data files. Use a new analysis output path for a reproduction check.")
    for line in [
        "python -B scripts/analyze_benchmark_v2.py results/v2_locked/primary --verify-only",
        "python -B scripts/analyze_benchmark_v2.py results/v2_locked/primary `",
        "    --out results/v2_analysis/recheck",
        "python -B report/build_v2_report.py",
        "python -B -m streamlit run app/streamlit_app.py",
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(line)
        run.font.name, run.font.size = "Consolas", Pt(8.5)
    heading("Scope of the evidence")
    paragraph("The locked study uses a single sensor platform and a fixed gas set. V1 previously explored these batches. "
              "The paired intervals reflect seed variation and the recorded measurements, with adaptation trajectories fixed. "
              "Storage estimates and replay results depend on the development settings and accounting used here.")
    doc.save(REPORT.with_suffix(".docx"))


def package(path):
    documents = [REPORT.with_suffix(ext) for ext in (".docx", ".pdf")]
    curated = [
        ROOT / "README.md", ROOT / "requirements-v2.txt", Path(__file__).resolve(),
        ROOT / "report/v2_evidence.py", ROOT / "report/export_v2_pdf.ps1", ROOT / "docs/BENCHMARK_PROTOCOL_V2.md",
        ROOT / "docs/PHASE8_EVALUATION.md", ROOT / "docs/PHASE9_ANALYSIS.md", ROOT / "docs/RESEARCH_LOG.md",
        FROZEN, FROZEN.parent / "COMPLETE", *documents,
        *(SNAPSHOT / f for f in LOCKED_FILES),
        *(ANALYSIS / f for f in ("COMPLETE", "contrasts.csv", "detectors.csv", "summary.json")),
        *(REVIEW / f for f in ("a4_by_gas_and_batch.csv", "fly_comparisons.csv", "audit.json")),
        *(SENSITIVITY / f for f in ("COMPLETE", "manifest.json", "macro.csv")),
        REPLAY / "continuous_vs_cold.csv",
    ]
    with ZipFile(path, "w", ZIP_DEFLATED) as bundle:
        for item in curated:
            bundle.write(item, item.relative_to(ROOT).as_posix())
        bundle.writestr("PACKAGE_README.txt",
                        "BioMorph V2 reporting package\n\n"
                        "Open report/BioMorph_V2_Research_Report.pdf.\n"
                        "The frozen configuration and locked manifest are in results/v2_report/.\n"
                        "The locked sample archive and raw sensor files are kept in the project workspace.\n"
                        "Use the repository and local raw archive for full verification or replay.\n")
        bundle.writestr("SHA256SUMS.txt", "".join(f"{digest(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in curated))
    with ZipFile(path) as bundle:
        checked(bundle.testzip() is None, "The reporting package failed its ZIP integrity check.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, help="Bundle the finished report and verified tables into this ZIP")
    args = parser.parse_args()
    refresh_snapshot()
    evidence = load_evidence()
    if args.package:
        package(args.package)
        print(f"Wrote {args.package}")
    else:
        report(evidence)
        print(f"Wrote {REPORT.with_suffix('.docx')}")


if __name__ == "__main__":
    main()
