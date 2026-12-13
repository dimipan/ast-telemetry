# Targeted revision protocol (AST, 29-page manuscript)

Status: **draft for approval, 2026-12-13. Nothing in this protocol has been run.** It is committed before
execution, so the commit timestamp records what was fixed in advance. Any later change to it is a declared
amendment with its own commit, made before the affected analysis is run.

## 0. Scope and invariants

The revision tests how well the existing manuscript supports its measurement principle. It does not
redesign AST.

The following stay unchanged:
- the task-binding contract (M, Y, S, e);
- the separation of domain semantics, measurement and downstream decisions;
- the frozen configuration Θ, θ_SI = 0.20 and υ_complete = 0.80;
- the update rules and the progress and friction channels;
- the monotonic acquisition-state contract.

`asttel/` is not edited. Every analysis is a new script in `experiments/` that reads the published
monitor, and every output goes to `outputs/revision/`.

The following are excluded:
- new environments;
- policy training;
- learned or perceptual bindings;
- calibration experiments;
- integration with ETL or other frameworks;
- any change to LUCIFER, Resolver or Reachable.

**Stopping rule.** After A–D are run and reported as they come out, and the manuscript wording is agreed,
the AST revision is closed for the thesis. A later journal review that raises a consequential
methodological issue is assessed separately.

**Reporting rule.** Every result is reported, including ties, unfavourable results and inconclusive
results. Comparators are not tuned after their performance has been seen.

**Two separate claims.** Architectural generality (one monitor applied unchanged across bindings) and
diagnostic superiority (better discrimination than simpler measurements) are different claims. The
conclusions will state which one each result supports.

## 1. Definitions shared by A–C

- **Aggregate realised gain:** g(t) = Σ_i max(0, υ_i(t) − υ_i(t−1)). This is the `gain` field of the
  Study 3 records.
- **Attributed signed gain:** ϱ(t). This is the gain AST's gate uses (target coordinate only, signed).
- **Material-gain tolerance:** ε = τ_g = 0.01. This is the frozen AST value. In AST it decides whether an
  attributed attempt succeeded. Here it is applied to the aggregate gain g(t), which is a different
  quantity: an exchange can have g(t) ≥ ε while its attributed gain is below τ_g. This difference is
  stated whenever results are reported.
- **Local completion:** requirement i is complete when υ_i(t) ≥ υ_complete = 0.80. This is the
  operational threshold.
- **Global (mission) completion:** every requirement is locally complete.
- **Unresolved volume:** 1 − υ_i(t). This is AST's continuous weighting. It is not a completion gate, and
  a requirement at 0.85 is locally complete but still has volume 0.15.
- **AST:** evaluated exactly as published, with no added gate of any kind.

## A. Simple-detector comparison

**Question.** Does conditioning recurrence on realised gain and unresolved volume give diagnostic value
beyond (i) recurrence alone and (ii) the absence of gain alone?

**Data.** The trajectories of the published studies, regenerated with the published seeds, spans and
warm-up:
- MiniGrid I1 and I2 (warm-up 5);
- Crafter injected (warm-up 2, open spans closed as published);
- MetaWorld I1 and I2 (warm-up 5);
- the SAR expert-scored regimes S1–S3, used descriptively.

MultiWOZ, Map Task, AnnoMI and BOIR have no stall labels and are excluded.

**Comparators.** Each comparator has a continuous score, used for ROC-AUC, and a fixed operating point,
used for alarm metrics.

| Comparator | Continuous score | Operating point (primary) |
|---|---|---|
| AST (published) | SI⊥(t) | SI⊥(t) > 0.20 |
| R: recurrence only | R(t) = Σ_i μ_i^pair(t)² / Σ_i μ_i^pair(t) (1) | R(t) > 0.20 |
| N: no-gain, ungated | L(t), consecutive exchanges with g < ε (2) | L(t) ≥ 3 |
| N_glob: no-gain, mission-gated | L(t), set to 0 once global completion is reached | L(t) ≥ 3 |
| N_loc: no-gain, locally gated | L(t), set to 0 when the attributed requirement is locally complete | L(t) ≥ 3 |

(1) μ_i^pair is the nearest-vector recurrence of the published component analysis (Appendix E, Lc):
- it is computed over the full history of each requirement, the same historical window as AST;
- it is aggregated with AST's own relative weighting (numerator μ², denominator μ);
- the gain gate and unresolved volume are removed.

So R is the lesion "Lc with D ≡ 1 and 1 − υ ≡ 1". Its geometry matches the existing comparator. In the
SAR regimes it is computed on the stored 4096-dimensional sentence embeddings, so it also serves as the
redundancy-type comparator. It is not described as a reproduction of the Token Waste Ratio of Gorle et al.

(2) L(t) = L(t−1) + 1 if g(t) < ε, otherwise 0. The warm-up exchanges are counted but not scored, as for
AST.

**Pre-registered settings.**
- **Operating points.** The primary operating point for R uses θ_SI = 0.20, which is not tuned. A
  secondary operating point is reported for every comparator: the threshold whose alarm rate on the
  non-stall exchanges of the condition equals AST's alarm rate on the same exchanges. It is set using
  negatives only, never positives.
- **Window sensitivity for the N family:** k ∈ {2, 3, 5}, with k = 3 as the primary window.

**Metrics.** The published `events.si_metrics` definitions are used, with the comparator score in place
of SI⊥ and its own threshold:
- ROC-AUC;
- precision;
- exchange recall (the post-completion alarm rate in I2);
- span coverage;
- for SAR, the stall burden per regime and G_SAR (descriptive).

**Decision criteria.** The practical-effect margin is the one already used in Appendix E: 0.02 ROC-AUC.

Pre-resolution conditions (MiniGrid I1, Crafter injected, MetaWorld I1):
- AST − comparator > 0.02: AST advantage;
- |difference| ≤ 0.02: no difference demonstrated;
- AST − comparator < −0.02: comparator advantage.

Post-completion conditions (MiniGrid I2, MetaWorld I2): lower ROC-AUC and a lower alarm rate mean stronger
suppression (as in Amendment A1). The same margin is applied with the sign reversed.

Each condition is reported on its own. There is no pooled verdict.

**Interpretation, fixed in advance.**
- **Built-in caveat.** The injected loops are close to zero-gain by construction, so N has direct access
  to the property that defines the labels. A tie with N in a condition therefore means the labels do not
  separate the two measurements there. It does not mean AST adds nothing.
- **AST advantage over R only:** the evidence supports conditioning on task acquisition, not
  recurrence geometry.
- **N matches or beats AST:** realised-gain stagnation is the main source of discrimination in these
  conditions. The manuscript then claims architectural generality, not diagnostic superiority.
- **Mixed results across conditions:** the detectors' properties depend on the acquisition structure. This
  is reported per condition.

## B. Saturation audit

The preliminary MetaWorld figures obtained on 2026-12-13 are **exploratory** and are reported as such:
- at least one history at full rank in 74% of I1 exchanges and 60% of clean exchanges;
- 38 of 280 labelled stall exchanges.

**Property.** rank(V_i) = d implies V_i V_i⁺ = I, so μ_i(t) = 1 for any new evidence.

**Rank computation.** The numerical rank uses the tolerance of the implemented solver:
`np.linalg.lstsq(..., rcond=None)` uses cutoff = max(n, m) · machine-ε · σ_max, the same default as
`np.linalg.matrix_rank`.

**Substrates.**
- MetaWorld C0, I1 and I2 (d = 13, 50 exchanges).
- Crafter clean and injected. d is about 57 and is computed at run time; there are 60 exchanges.
- MiniGrid (d = 364, 80 exchanges) and SAR (d = 4096, at most about 20 turns) cannot saturate. This is
  reported as a structural fact.

**Per-exchange states.** "Active" means the history is non-empty, so the requirement enters the
denominator. "Contributing" means υ_i < 1, so the numerator can be non-zero.
- S0: no active history saturated.
- S1: some active histories saturated, but not all.
- S2: all active histories saturated. Geometric discrimination is then gone, and gain and unresolved
  volume decide friction.
- Saturated histories whose requirement is fully resolved (υ_i = 1) are flagged separately. They add
  nothing to the numerator but still enter the denominator through μ_i = 1.

**Reported, per substrate and condition:**
- the distribution of S0/S1/S2 over time;
- the first exchange at which saturation occurs;
- the share of saturated histories among active and among contributing histories;
- the mean unresolved volume of saturated contributing histories;
- AST's mean friction, alarm rate and ROC-AUC stratified by S0 against S1 ∪ S2, in clean, I1 and I2;
- the published lesion readouts stratified in the same way, using the existing component-analysis code.

**Interpretation.** This is a characterisation, not a criterion. The estimator is not changed. The
manuscript gains one sentence and one appendix paragraph that state the property and its measured extent.

## C. Termination independent of friction

**Policies.** The 300 saved policies in `checkpoints/study4/` (5 variants × 2 training conditions × 10
seeds × 3 corpora). There is no training.

**Evaluation condition N_term.**
- Condition B's friction stop is disabled; the environment is run as condition "A".
- The budget of 50 exchanges and the completion definition are unchanged.
- An episode is truncated at the first exchange where L(t) ≥ 3, with L(t) from Section 1 computed from the
  environment's acquisition state. k = 3 matches the primary window of A.
- One deterministic episode per policy, as published.

**Reporting.**
- the Table 1 metrics with the published bootstrap procedure;
- reported **separately for policies trained under A and under B**, each next to its published row.

**Interpretation, fixed in advance.**
- N_term does not use friction, but it shares the resolution map S with AST.
- It is also related to the Coupled-Blind objective, which penalises exchanges without realised gain. It
  may therefore favour Coupled-Blind, much as Condition B favours the friction-penalised variants.
- The result is read as **transfer of learned behaviour across supervisory criteria**, not as an
  objective measure of downstream utility.
- The paper's existing claim (completion under friction-triggered supervision) is kept as it is. Any
  broader statement must be supported by N_term.

## D. Pending exposure cells (Table E.1)

- **Primary.** Recover the eligibility rule and script of the original component analysis
  (`ast_manuscript_revision`, other machine), and reproduce the "10.8 to 44.9 points in all seven
  eligible cells" result and footnote b.
- **Fallback, only if the original cannot be recovered.** The rule is stated explicitly, and the cells
  are restated in the paper as a declared amendment, never silently.
  - Disclosure: on 2026-12-13 several candidate rules were tried while trying to reproduce the cells. One
    rule (attributed gain above 0.01 with a non-empty history) reproduced 10.8 points in MetaWorld C0 and
    I2. It did not reproduce the Crafter count or the seven cells.
  - Because of that exploration, any fallback rule is not prespecified. The author decides whether to
    use it.

## E. Anticipated manuscript changes

These are proposed after the results are in, and require the author's approval.
- **Novelty claims.**
  - The abstract ("Existing methods … do not monitor whether the live process of information gathering is
    resolving the task") and the Introduction ("None of these approaches provides a real-time monitor …")
    are narrowed to AST's specific contributions:
    - the task-conditioned friction formulation;
    - the replaceable binding feeding a frozen causal monitor that is independent of the policy;
    - its evaluation across heterogeneous substrates.
  - No new claim about the absence of prior work.
- **Related Work.**
  - Gorle et al. (IGT and TWR, information and redundancy in multi-turn LLM dialogue).
  - ETL and specification-based runtime verification (STL).
  - Latent failure detectors (PCA-kmeans, logpZO).
  - Three to five sentences in total.
- **Wording.**
  - Define "model-free": no model of system dynamics, with task semantics supplied by the binding.
  - Mark the BOIR binding as an oracle diagnostic: it uses the true hypothesis.
  - One Discussion sentence on deployment-time threshold calibration as a downstream option.
- **Results added by this revision.**
  - The saturation property: one sentence in the Methods or Discussion and one appendix paragraph.
  - Appendix tables for A and C, with one or two Results sentences each, worded according to the
    pre-registered interpretation.
  - The Table E.1 cells, if D changes them.
- **Already present and not repeated.** The paper already states that AST is not Bayesian information
  gain and that PE^B is not an expected information gain (Section 2).
- **After approval.**
  - Re-freeze the paper and move `ast-freeze`.
  - Re-import Chapter 3 of the thesis.
  - Add THESIS_LOG entries.
  - Update the thesis synthesis only where it states AST's evidence.

## F. Files and compute

**New in this repository.** No existing file changes, except MANIFEST and VERIFICATION after execution:
- `experiments/revision_detectors.py` (A);
- `experiments/revision_saturation.py` (B);
- `experiments/revision_termination.py` (C, an evaluation-only subclass of the interview environment);
- outputs in `outputs/revision/`.

**Estimated compute**, CPU on one core:
- A: about 6 min;
- B: about 6 min;
- C: about 5 min.

**Manuscript.** `thesis/src/ast_paper/main.tex` is edited only after the results are reviewed and the
author approves.
