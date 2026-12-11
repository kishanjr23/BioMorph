"""Presentation view sourced from the verified BioMorph V2 reporting snapshot."""

from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

from app.presentation_cases import load_cases
from report.v2_evidence import A4, GASES, KC, MAHA, ROOT, SNAPSHOT, load_evidence

STYLE = Path(__file__).with_name("presentation.css")


def show_score(case):
    score, threshold = case["score"], case["threshold"]
    prediction = "Unfamiliar" if case["predicted_unfamiliar"] else "Familiar"
    tone = "novel" if case["predicted_unfamiliar"] else "familiar"
    st.html(f"""
        <div class="bm-score">
          <div class="bm-prediction bm-{tone}">
            <span>A4 prediction</span><strong>{prediction}</strong>
          </div>
          <div class="bm-scale">
            <div class="bm-labels">
              <span>Novelty score <strong>{score:.4f}</strong></span>
              <span>Threshold <strong>{threshold:.4f}</strong></span>
            </div>
            <div class="bm-track" role="img" aria-label="Novelty score {score:.4f}, threshold {threshold:.4f}">
              <div class="bm-cutoff" style="left:{100 * threshold:.5f}%"></div>
              <div class="bm-dot" style="left:{100 * score:.5f}%"></div>
            </div>
            <div class="bm-range"><span>0 · More familiar</span><span>1 · More unfamiliar</span></div>
          </div>
        </div>
    """)


def clear_reveal():
    st.session_state["bm_reveal"] = False


def show_replay(replay):
    cases = replay["cases"]
    with st.container(key="bm_replay", border=True):
        st.subheader("Try a prediction")
        st.caption(f"Recorded A4 replay · Batch {replay['batch']} · {replay['withheld_gas']} held out")
        index = st.radio("Recorded sensor sample", range(len(cases)), horizontal=True,
                         format_func=lambda i: f"Sample {i + 1}", label_visibility="collapsed",
                         key="bm_case", on_change=clear_reveal)
        case = cases[index]
        show_score(case)
        if st.toggle("Reveal actual gas", key="bm_reveal"):
            actual = "Unfamiliar" if case["actual_unfamiliar"] else "Familiar"
            correct = case["actual_unfamiliar"] == case["predicted_unfamiliar"]
            outcome = "Correct prediction" if correct else "Missed unfamiliar gas"
            tone = "bm-correct" if correct else "bm-missed"
            st.html(f"""<div class="bm-reveal {tone}" role="status">
                         <strong>{escape(case['gas'])} · {actual}</strong><span>{outcome}</span></div>""")


def show_results(evidence):
    metrics = evidence["macro"]
    support = evidence["summary"]["supports_architectural_advantage"]
    message = ("The locked comparisons support an A4 advantage." if support
               else "The locked benchmark did not establish a detection advantage for A4.")
    with st.container(key="bm_results", border=True):
        st.subheader("Locked benchmark")
        st.html(f"""
          <table class="bm-comparison" aria-label="Locked benchmark comparison">
            <thead><tr><th scope="col">Detector</th><th scope="col">AUROC</th>
                       <th scope="col">Balanced accuracy</th></tr></thead>
            <tbody>
              <tr><th scope="row">Fly A4</th><td>{float(metrics[A4]['auroc']):.3f}</td>
                  <td>{float(metrics[A4]['balanced_accuracy']):.1%}</td></tr>
              <tr><th scope="row">Gated Mahalanobis</th><td>{float(metrics[MAHA]['auroc']):.3f}</td>
                  <td>{float(metrics[MAHA]['balanced_accuracy']):.1%}</td></tr>
            </tbody>
          </table>
          <p class="bm-finding">{message}</p>
        """)


def show_storage(evidence):
    sizes = {
        r["detector"]: float(r["logical_bytes"]) / 1000
        for r in evidence["dev"] if r["arm"] == "frozen" and r["detector"] in (A4, KC)
    }
    largest = max(sizes.values())
    rows = "".join(
        f"""<div class="bm-storage-row">
              <div><span>{name}</span><strong>{sizes[detector]:.1f} kB</strong></div>
              <div class="bm-bar" aria-hidden="true">
                <span class="bm-{tone}" style="width:{100 * sizes[detector] / largest:.2f}%"></span>
              </div>
            </div>"""
        for detector, name, tone in ((A4, "Fly A4", "fly"), (KC, "Gated KC-NN", "baseline"))
    )
    with st.container(key="bm_memory", border=True):
        st.subheader("Model storage")
        st.caption("Logical model state · development batches 2–5")
        st.html(rows)
        st.caption("The same compact-storage accounting is used for both models.")


def show_evidence(evidence, replay, results_page, archive_page):
    m = evidence["manifest"]
    pair = next(r for r in evidence["f1"] if r["model_b"] == MAHA)
    a4_gases = {int(r["heldout_gas"]): r for r in evidence["gas"] if r["detector"] == A4}
    with st.expander("Evaluation details and downloads"):
        st.write(
            f"Fit and calibration on Batch {m['fit_calibration_batch']}. Cold start at Batch {m['first_update_batch']}, "
            f"then evaluated on batches {m['batches'][0]}–{m['batches'][-1]}. {len(m['gases'])} held-out gases, "
            f"{len(m['seed_list'])} seeds and {len(m['detectors'])} detectors. Earlier project work also examined these batches."
        )
        st.write(
            "A4 minus gated Mahalanobis in the locked evaluation, with paired 95% intervals. "
            f"AUROC {float(pair['d_auroc']):+.4f} [{float(pair['lo_auroc']):+.4f}, {float(pair['hi_auroc']):+.4f}]. "
            f"balanced accuracy {100 * float(pair['d_balanced_accuracy']):+.2f} pp "
            f"[{100 * float(pair['lo_balanced_accuracy']):+.2f}, {100 * float(pair['hi_balanced_accuracy']):+.2f}]."
        )
        st.table([{"Held-out gas": gas, "A4 novel detection": f"{float(a4_gases[i]['tpr']):.1%}",
                   "A4 false alarms": f"{float(a4_gases[i]['fpr']):.1%}"} for i, gas in GASES.items()])
        st.caption("A4 labels scores above the threshold as unfamiliar. The three samples illustrate individual outcomes.")
        st.caption(f"Frozen hash {m['config_hash']} · Replay seed {replay['seed']}")
        report = ROOT / "report/BioMorph_V2_Research_Report.pdf"
        left, right = st.columns(2)
        with left:
            st.download_button("Research report PDF", report.read_bytes(), file_name=report.name,
                               mime="application/pdf", on_click="ignore")
            st.page_link(results_page, label="Full V2 results")
        with right:
            manifest = SNAPSHOT / "manifest.json"
            st.download_button("Locked run manifest", manifest.read_bytes(), file_name=manifest.name,
                               mime="application/json", on_click="ignore")
            st.page_link(archive_page, label="V1 project archive")


def render_presentation(results_page, archive_page):
    st.html(STYLE.read_text(encoding="utf-8"))
    try:
        evidence = load_evidence()
        replay = load_cases(evidence["manifest"])
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"The presentation evidence could not be verified. {exc}")
        st.page_link(results_page, label="Open full V2 results")
        return
    st.html("""
    <section class="bm-hero" aria-label="BioMorph introduction">
      <div class="bm-brand">BioMorph</div>
      <h1>Can a fly-inspired model<br class="bm-wide"> spot an unfamiliar gas?</h1>
      <p>An electronic-nose study of novelty detection under sensor drift.</p>
    </section>
    <ol class="bm-flow" aria-label="How BioMorph makes a prediction">
      <li>Sensor reading</li><li>Fly-inspired memory</li><li>Familiar or unfamiliar</li>
    </ol>
    """)
    show_replay(replay)
    locked, dev = st.columns([1.25, 1], gap="medium")
    with locked:
        show_results(evidence)
    with dev:
        show_storage(evidence)
    show_evidence(evidence, replay, results_page, archive_page)
