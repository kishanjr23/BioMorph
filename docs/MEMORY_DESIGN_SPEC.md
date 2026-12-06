# BioMorph: revised familiarity memory design specification (M0–M3)

**Status:** design proposal, awaiting approval. No source code has been changed.
**Branch:** `experiment/adaptive-mushroom-body-v2` · **Date:** 2026-11-27 · **Predecessor:** `docs/AUDIT_PHASE1-3.md`

This document specifies four KC→MBON familiarity-memory variants to be compared under the existing
chronological protocol. It does **not** assume that any new variant will beat the original model or the
conventional detectors; Section 8 states the hypotheses and the result that would refute each.

Labels used throughout:

- **[P]** published, with the source given.
- **[E]** our engineering proposal (not a claim about biology).
- **[V1]** what the current code does.

---

## 1. Starting point (verified)

The historical results were verified against `results/week5_ci.csv` and `results/benchmark_metrics.csv`
(5 held-out gases × 20 seeds, Batches 2–10, macro AUROC with 95% bootstrap CI):

| Detector | Macro AUROC [95% CI] | Familiar-gas FPR |
|---|---|---|
| kNN (cosine) | 0.600 [0.581, 0.619] | 81.4% |
| Mahalanobis | 0.595 [0.583, 0.606] | 66.1% |
| One-Class SVM | 0.572 [0.564, 0.580] | 78.5% |
| kNN (Euclidean) | 0.570 [0.560, 0.579] | 80.7% |
| **Fly model (v1)** | **0.568 [0.509, 0.647]** | **74.9% [63.3, 85.7]** |
| Isolation Forest | 0.548 [0.534, 0.561] | 32.2% |

**What v1 actually is [V1].** `src/flyodor/memory.py` implements w_j = β^(n_j), so graded depression is already
possible, but Batch-1 tuning (`results/tuning.json`) chose **β = 0 for all five gases**. The reported 0.568 is
therefore the **binary** memory (M0 below). There is no recovery, and no adaptation after Batch 1: the memory,
standardiser and threshold are all frozen. After training, 38–85% of Kenyon cells are fully silenced
(`results/week5_summary.json`).

---

## 2. Literature basis

Retrieved on 2026-11-27. Papers A–C were read in full text (PubMed Central); D was read as metadata and
abstract only. Nothing below goes beyond what was read.

| | Reference | Read | Key content used here |
|---|---|---|---|
| A | Dasgupta S, Sheehan TC, Stevens CF, Navlakha S. *A neural data structure for novelty detection.* PNAS 115(51):13093–13098, 2018. doi:10.1073/pnas.1814448115 · PMID 30509984 · PMC6304992 | full text | Fly Bloom filter; Eq. 2 update rule; δ, ε; time sensitivity; design guidance on decay vs recovery |
| B | Shen Y, Dasgupta S, Navlakha S. *Habituation as a neural algorithm for online odor discrimination.* PNAS 117(22):12402–12410, 2020. doi:10.1073/pnas.1915252117 · PMID 32430320 · PMC7275754 | full text | Habituation at LN1→PN synapses; α = 0.05, β = 0.01; steady state and convergence |
| C | Hattori D, Aso Y, Swartz KJ, Rubin GM, Abbott LF, Axel R. *Representations of Novelty and Familiarity in a Mushroom Body Compartment.* Cell 169(5):956–969.e17, 2017. doi:10.1016/j.cell.2017.04.028 · PMID 28502772 · PMC5806120 | full text | MBON-α′3 repetition suppression; PPL1-α′3 dopamine; timescales; dopamine- and novelty-driven recovery |
| D | Modi MN, Shuai Y, Turner GC. *The Drosophila Mushroom Body: From Architecture to Algorithm in a Learning Circuit.* Annu Rev Neurosci 43:465–484, 2020. doi:10.1146/annurev-neuro-080317-0621333 · PMID 32283995 | abstract only | Framing: parallel memory modules with different stability and flexibility |

### 2.1 Published mechanisms [P]

**KC→MBON depression encodes familiarity (C).** "Novel odors elicit strong activity in output neurons (MBONs)
of the α′3 compartment" and this activity is "rapidly suppressed upon repeated exposure to the same odor". The
suppression "is stimulus specific, lasts for more than 20 min, and recovers in 1 hr" (after 15 odor pulses).
It "requires odor-evoked activity in the DAN innervating the α′3 compartment" (PPL1-α′3), and the authors
conclude that this reflects "dopamine-mediated plasticity at the Kenyon cell-MBONα′3 synapse".

**Two directions of dopamine-gated plasticity (C, citing Cohn et al. 2015 and Hige et al. 2015a, which we did
not read).** "coincident activation of KCs by odor and dopamine release within a compartment can lead to
synaptic depression, but dopamine release in the absence of specific KC activity can lead to synaptic
facilitation and the restoration of MBON output." Two experiments in C support this:

- optogenetic PPL1-α′3 activation without odor restored the suppressed response after 6–10 stimulations;
- 15 interleaved pulses of four *other* novel odors reduced the suppression of the first odor from 100% to 70%,
  while solvent alone produced little recovery.

**The fly Bloom filter (A).** The paper models MBON-α′3 with m = 350 KC inputs, of which k = 20 are active per
odor. All weights start at w(i) = 1. After each odor presentation x (A, Eq. 2):

```
w(i) ← w(i) · δ      if KC i is active for x          0 ≤ δ < 1
w(i) ← w(i) + ϵ      if KC i is not active for x      0 ≤ ϵ ≤ 1
```

The novelty score is the sum of the active weights divided by k, so it lies in [0, 1]. "When ignoring time, we
set δ = 0 and ϵ = 0", which gives binary weights, as in a traditional Bloom filter. A describes this as
"additive-increase, multiplicative-decrease" and gives two rules:

- decay "should be aggressive";
- recovery "should be relatively slower".

On saturation: "unless old data are forgotten, the Bloom filter would eventually fill up such that every bit is
reset to zero." A's main text does not state an upper bound on w(i).

**Habituation acts upstream of the mushroom body (B).** "The locus of habituation lies at the LN1 PN synapse."
PN input is reduced by an inhibitory weight, x_i = max(s_i − w_i, 0), updated as

```
w_i^t = w_i^{t−1} + α x_i^{t−1} − β w_i^{t−1}        α = 0.05 (habituation), β = 0.01 (recovery)
```

with w initialised to 0, steady state w* = α/(α+β)·s, and geometric convergence at rate 1 − (α+β). B frames
this as filtering redundant (background) input. **It is not a KC→MBON familiarity memory.**

**Architecture (D, abstract).** Learning is organised as "parallel memory traces" (modules) with different
stability and flexibility. We use this only as framing for the stability–plasticity trade-off.

### 2.2 What the literature does **not** give us

- No rule for adapting a familiarity memory to **sensor drift**. In the fly, familiar odors themselves do not
  drift, so this problem has no direct biological counterpart.
- No mechanism that stops a fly from familiarising to a novel odor. In the fly, repeated exposure to a novel
  odor *does* make it familiar (C). Our task requires the opposite for the withheld gas, so any such gate is
  **[E]**.
- Time-based recovery in the fly is measured in minutes to hours (C). Our data have only batch-level time
  stamps, so time is mapped onto batches **[E]**.

---

## 3. Common definitions

The encoder is **unchanged from Phases 1–3** (verified in the audit): z = standardise(x) using Batch-1 fit
statistics; KC drive a = W z; code c(x) ∈ {0,1}^m with exactly k active cells; active set A(x).

| Symbol | Meaning | Default |
|---|---|---|
| m | number of Kenyon cells | 2,000 |
| k | active cells per sample (top-k) | Batch-1-tuned (2–10% of m) |
| w ∈ [0,1]^m | KC→MBON weights (one output neuron) | initialised to 1 |
| n_j | number of training presentations that activated KC j | — |
| s(x) | novelty score = (1/k) Σ_{j∈A(x)} w_j ∈ [0, 1] | — |
| τ | decision threshold = 95th percentile of calibration scores | frozen after Batch 1 |

Every variant uses the same score s(x) and the same threshold rule, so variants differ **only** in how w is
learned and changed.

```mermaid
flowchart LR
  X[128 sensor features] --> Z[Frozen standardiser<br/>Batch-1 fit rows]
  Z --> KC[Sparse random projection<br/>m = 2,000 KCs]
  KC --> WTA[Top-k winner-take-all<br/>binary code c]
  WTA --> MEM{{KC→MBON weights w<br/>M0 / M1 / M2 / M3}}
  MEM --> S[Novelty score<br/>mean w over active KCs]
  S --> D[Familiar / unfamiliar<br/>s > τ]
  D -. M3 only: gated, label-free,<br/>after the batch is scored .-> MEM
```

---

## 4. The four variants

### M0: Original binary familiarity memory (reference)

| | |
|---|---|
| Biological motivation | [P] Repetition suppression at KC→MBON-α′3 (C); A's time-free special case δ = ϵ = 0 |
| Initialisation | w_j = 1 |
| Update (training) | for each Batch-1 fit sample: w_j ← 0 for j ∈ A(x) |
| Recovery | none |
| Novelty | s(x) = (1/k) Σ_{j∈A(x)} w_j = fraction of the sample's cells never used in training |
| Parameters | m, k, inputs per KC (all existing) |
| Complexity | training O(N·k); scoring O(k) per sample; memory O(m) |
| Failure modes | **saturation**: diverse training silences most cells (38–85% measured); cannot tell "seen once" from "seen 200 times"; under drift, familiar samples land on unused cells and are flagged novel (FPR 74.9%) |

Equivalent to v1 with β = 0. **Regression requirement:** M0 must reproduce the v1 fly results exactly.

### M1: Graded multiplicative synaptic depression

| | |
|---|---|
| Biological motivation | [P] A's Eq. 2 with 0 < δ < 1 and ϵ = 0: graded, rather than all-or-none, suppression |
| Initialisation | w_j = 1 |
| Update (training) | w_j ← δ · w_j for j ∈ A(x); closed form w_j = δ^(n_j), so the result does not depend on presentation order |
| Recovery | none |
| Novelty | as M0; scores are continuous and reflect how *often* a cell was used |
| Parameters | δ ∈ (0, 1), Batch-1-tuned; grid {0.5, 0.8, 0.9, 0.95, 0.99} |
| Complexity | same as M0 |
| Failure modes | still saturates: w_j → 0 as n_j grows, only more slowly. δ near 1 gives weak familiarity contrast; δ near 0 reduces to M0. **Already partly tested:** v1's Batch-1 tuning preferred δ = 0 over 0.5, 0.9 and 0.99 |

Note **[E]**: in v1, M1 was tuned away inside the hyperparameter search. v2 evaluates it explicitly as its own
model, so its behaviour under drift is measured rather than inferred.

### M2: Graded depression with bounded synaptic recovery

| | |
|---|---|
| Biological motivation | [P] A's full Eq. 2 (multiplicative decrease, additive increase); [P] C: dopamine without KC activity facilitates and restores output, and other novel odors restore suppressed responses |
| Initialisation | w_j = 1 |
| Update (training) | for each fit sample, in a **seeded random order** [E]: w_j ← δ·w_j if j ∈ A(x); otherwise w_j ← min(1, w_j + ϵ) |
| Recovery | additive, event-driven (once per presentation), **bounded at 1** [E: A's main text states no bound] |
| Novelty | as M0 |
| Parameters | δ (decay), ϵ (recovery), w_max = 1. A's rule "decay aggressive, recovery slower" → constrain ϵ ≪ 1 − δ. Grid: δ ∈ {0, 0.5, 0.9}, ϵ ∈ {10⁻⁴, 10⁻³, 10⁻², 5·10⁻²} |
| Complexity | training O(N·m) (recovery touches every inactive cell; ~300 × 2,000 updates, negligible); scoring O(k) |
| Failure modes | order dependence (recent presentations dominate when ϵ is large) → seeded order plus a test; ϵ too large → everything looks novel (memory forgets within training); ϵ too small → behaves like M1 |

**Why M2 targets saturation (analysis [E]).** Suppose KC j is active in a fraction p_j of presentations. Ignoring
the cap, the expected weight settles at

$$ w_j^{*} \;=\; \frac{(1-p_j)\,\epsilon}{p_j\,(1-\delta)} \quad(\text{capped at } 1). $$

So weights become graded by *usage frequency*: rarely used cells stay near 1, frequently used cells settle low,
and no cell is permanently silenced unless p_j ≈ 1. Under M0, by contrast, w_j = 0 for every cell used even once.
This mean-field result is a design prediction, to be checked empirically with the saturation monitor (§6).

### M3: Controlled adaptive memory (novelty-gated, label-free, batch-level)

M3 is the only variant that changes **after** Batch 1. All of its adaptive components are **[E]**, motivated by
but not copied from biology.

| | |
|---|---|
| Biological motivation | [P] Depression needs coincident KC activity and dopamine; recovery happens through dopamine without KC activity and through exposure to other odors; suppression decays over about an hour (C). [P] Parallel modules trade stability against flexibility (D) |
| Initialisation | the trained M2 weights from Batch 1 (or M1 if ϵ = 0) |
| Online loop | for b = 2, …, 10 (**prequential**): ① score every sample of batch b with the current w and the frozen τ; ② record all metrics; ③ only then update w using batch b, without labels |
| Gate (familiarity consolidation) | G_b = { x ∈ batch b : s(x) ≤ τ_g }, where τ_g = q_g-quantile of the Batch-1 calibration scores, with q_g ≤ 0.95 (stricter than the decision threshold) |
| Online depression | w_j ← w_j · δ_a^(min(n_j^b, n_cap)), where n_j^b = number of samples in G_b that activate j. Order-free within a batch (audit item R7) |
| Online recovery | soft, bounded, once per batch: w_j ← w_j + ϵ_a·(1 − w_j) for cells **not** active in G_b (relaxation toward 1; mapping of C's time-dependent recovery onto batches) |
| Novelty | as M0, always computed **before** the batch's update |
| Parameters | δ_a ∈ [0.9, 0.99] (gentle online depression), ϵ_a ∈ [0, 0.05], q_g ∈ {0.25, 0.5, 0.75}, n_cap (limits any one batch's influence), and a switch to turn adaptation off (= M2) |
| Complexity | per batch O(N_b·k + m); no extra memory beyond w |
| Failure modes | see below |

**Departures from biology (all [E]):**

1. **The gate blocks learning from samples that look novel.** The fly familiarises to novel odors (C), but here
   that would teach the model the withheld gas. Samples flagged novel therefore cause **no** depression.
2. **Recovery is batch-clocked, not event- or minute-clocked**, because the dataset has no within-batch time
   order (audit R7).
3. **The threshold τ stays frozen.** Only the weights adapt. Threshold adaptation is a separate, optional
   factor, kept separate so its effect can be measured.

**M3 failure modes (to be monitored, not assumed away):**

- **Self-capture.** A withheld-gas sample that slips through the gate depresses its own cells, so later
  withheld-gas samples look familiar and detection falls. Measure the fraction of gated samples that are the
  withheld gas *after the fact* (evaluation only, never fed back).
- **Confirmation loop.** Drifted familiar samples just above τ_g never update, so the memory stays behind the
  drift. Trade-off controlled by q_g.
- **Forgetting.** Recovery restores cells of familiar gases absent from a batch (e.g. toluene in batches 3–5),
  so they later reappear as false alarms. Controlled by ϵ_a.
- **Batch-size dominance.** Batch 7 has 3,613 samples and batch 4 has 161. Mitigated by n_cap; alternatively,
  scale updates by 1/|G_b|.
- **Instability.** The ordering of batches 2–10 is fixed and cannot be resampled; seed variability covers wiring
  and splits only.

```mermaid
stateDiagram-v2
  [*] --> Trained: Batch 1 — fit M2 weights, freeze scaler and threshold τ
  Trained --> Score: next batch b
  Score --> Record: s(x) for every sample (weights from batches before b)
  Record --> Gate: G_b = { s(x) ≤ τ_g } — no labels used
  Gate --> Depress: w ← w · δ_a^min(n, n_cap) on cells active in G_b
  Depress --> Recover: w ← w + ϵ_a(1 − w) on cells not active in G_b
  Recover --> Score: b < 10
  Recover --> [*]: b = 10
```

---

## 5. Summary comparison

| | M0 | M1 | M2 | M3 |
|---|---|---|---|---|
| Weights | binary | graded | graded, bounded | graded, bounded |
| Depression | reset to 0 [P] | ×δ [P] | ×δ [P] | ×δ (training) and ×δ_a, gated (online) [E] |
| Recovery | none | none | +ϵ per presentation, capped at 1 [P]+[E] | M2's, then +ϵ_a(1−w) per batch [E] |
| Adapts after Batch 1 | no | no | no | yes, label-free, prequential |
| Order dependence | none | none | within training (seeded) | across batches (fixed chronology) |
| New parameters | — | δ | δ, ϵ | δ, ϵ, δ_a, ϵ_a, q_g, n_cap |
| Main risk | saturation, drift FPs | slower saturation | over-forgetting | self-capture of the withheld gas |

---

## 6. Evaluation design (protocol requirements)

1. **Unchanged foundation.** Phase 1–3 code, splits, standardiser and encoder are unchanged; M0–M2 run through
   the existing frozen protocol (`protocol.run_detector`).
2. **New prequential runner for M3** (a new function; `run_detector` is not edited). Batch b is scored before any
   update that uses batch b. Labels never enter `update()`.
3. **Fair adaptive baselines** (required before any M3 claim), using the *same* gate (each model's own score
   ≤ its own q_g calibration quantile) and the same batch schedule:
   - kNN (Euclidean and cosine) that appends gated samples, with a memory cap;
   - Mahalanobis with running class-free mean and covariance updates from gated samples;
   - One-Class SVM refitted on a sliding window of gated samples.
4. **Tuning.**
   - δ and ϵ: tuned on Batch 1 with the existing leave-one-familiar-gas-out procedure.
   - Online parameters (δ_a, ϵ_a, q_g, n_cap): these **cannot be tuned without future data**. Fix defaults in
     advance (δ_a = 0.95, ϵ_a = 0.01, q_g = 0.5, n_cap = 5), report them as the primary result, and report a
     pre-declared sensitivity grid separately as secondary.
5. **Monitors**, logged per batch: fraction of cells with w < 0.05 (saturation), mean weight, |G_b|, and the
   share of G_b that is the withheld gas (evaluation only).
6. **Outputs** go to `results/v2/`. v1 files are never overwritten.
7. **Statistics.** Same two-level paired bootstrap and Holm correction (`stats.py`). Primary metrics: macro AUROC
   and familiar-gas FPR on Batches 2–10.

---

## 7. Implementation recommendations (for after approval)

- New `src/flyodor/memory_v2.py` with one interface: `fit(codes, rng)`, `score(codes)`,
  `update(codes, gate_mask)` (no-op for M0–M2), and `state_summary()`.
- Keep `memory.py` (v1) untouched; wrap it as M0 for the regression test.
- `flymodel.py`: inject the memory object rather than constructing `FamiliarityMemory` internally (small
  refactor, with ablation variants unchanged).
- New `scripts/run_v2.py` writing to `results/v2/`; registry entries for M0–M3 and the adaptive baselines.
- Tests to write **before** the implementations (from the audit roadmap):
  - M0 reproduces v1 exactly;
  - M1 matches w = δ^n;
  - M2 respects the cap and is deterministic under a seed;
  - M2 matches the mean-field fixed point on synthetic data;
  - prequential causality (changing batch b+1 leaves scores of batches ≤ b unchanged);
  - label independence (shuffled labels give identical scores and updates);
  - the gate uses only the model's own scores;
  - no file under `results/` (v1) is modified.

---

## 8. Hypotheses and how each could be refuted

| ID | Hypothesis | Comparison | Refuted if |
|---|---|---|---|
| H-M1 | Graded depression improves drift robustness over binary memory | M1 vs M0, paired | Δ macro AUROC ≤ 0 or CI includes 0 |
| H-M2 | Bounded recovery reduces saturation **and** improves performance | M2 vs M1; saturation monitor | saturation falls but AUROC/FPR do not improve; or neither changes |
| H-M3a | Gated adaptation reduces familiar-gas FPR without losing detection | M3 vs M2 | FPR does not fall, or detection rate falls by ≥ as much |
| H-M3b | M3 beats adaptive conventional models given the same gate and schedule | M3 vs adaptive kNN / Mahalanobis / OC-SVM | Any adaptive baseline matches or beats M3 (Holm-corrected) |
| H-0 | Fly-inspired memory remains no better than conventional models | all | — this is an acceptable conclusion and will be reported as such |

**Out of scope for M0–M3, recorded for later:** PN-level habituation (B) as an input-side drift filter. It is
biologically distinct (antennal lobe, not KC→MBON) and should be tested as a separate factor, because it could
also subtract part of the familiar gases' own signal.
