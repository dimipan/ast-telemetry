# Protocol of the supplementary analyses (Appendices E.1–E.2, F.4, I.4)

This specification was committed to this repository before any of the three analyses was run (commit
`bcaf495`). Below are its analysis sections, with internal references removed. Departures from it are listed
in [reproduction.md](reproduction.md).

**Invariants.** The monitor (`asttel/`), the frozen configuration Θ, θ_SI = 0.20 and υ_complete = 0.80, the
bindings and the update rules are unchanged. Every analysis is a separate script in `experiments/` that reads
the published monitor.

**Reporting rule.** Every result is reported, including ties, unfavourable results and inconclusive results.
Comparators are not tuned after their performance has been seen.

## 1. Shared definitions

- **Aggregate realised gain:** g(t) = Σ_i max(0, υ_i(t) − υ_i(t−1)).
- **Attributed signed gain:** ϱ(t), the gain used by AST's gate (target coordinate only, signed).
- **Material-gain tolerance:** ε = τ_g = 0.01, applied here to g(t). This differs from AST, which applies
  it to the attributed gain.
- **Local completion:** requirement i is complete when υ_i(t) ≥ 0.80.
- **Global completion:** every requirement is locally complete.
- **Unresolved volume:** 1 − υ_i(t). This is AST's continuous weighting, not a completion gate.
- **AST:** evaluated exactly as published, with no added gate.

## A. Comparison with simpler detectors (Appendix E.1)

**Question.** Does conditioning recurrence on realised gain and unresolved volume give diagnostic value
beyond recurrence alone, and beyond the absence of gain alone?

**Data.** The published trajectories, with the published seeds, spans and warm-up:
- MiniGrid I1 and I2, with warm-up 5;
- Crafter injected, with warm-up 2 and open spans closed;
- MetaWorld I1 and I2, with warm-up 5;
- the SAR expert-scored regimes S1–S3, used descriptively.

**Detectors.**

| Detector | Continuous score | Primary operating point |
|---|---|---|
| AST | SI⊥(t) | SI⊥(t) > 0.20 |
| R: recurrence only | Σ_i μ_i^pair(t)² / Σ_i μ_i^pair(t), using nearest-vector recurrence with D ≡ 1 and 1 − υ ≡ 1 | R(t) > 0.20 |
| N: no-gain counter | L(t) = L(t−1) + 1 if g(t) < ε, else 0 | L(t) ≥ 3 |
| N_glob | L(t), set to 0 once every requirement is complete | L(t) ≥ 3 |
| N_loc | L(t), set to 0 when the attributed requirement is complete | L(t) ≥ 3 |

Warm-up exchanges are counted but not scored. Window sensitivity for the counters is k ∈ {2, 3, 5}, with
k = 3 primary.

**Secondary operating point.** For each comparator, the threshold whose alarm rate on the nominal exchanges
of the condition equals AST's. It is set using nominal exchanges only.

**Metrics.** The published definitions from `asttel/events.py`:
- ROC-AUC;
- precision;
- exchange recall, which is the alarm rate on labelled exchanges in I2;
- span coverage;
- for SAR, stall burden per regime and G_SAR.

**Decision criteria.** The practical-effect margin is 0.02 ROC-AUC.

| Condition | AST − comparator > 0.02 | Within ±0.02 | AST − comparator < −0.02 |
|---|---|---|---|
| MiniGrid I1, Crafter injected, MetaWorld I1 | AST advantage | no difference demonstrated | comparator advantage |

In MiniGrid I2 and MetaWorld I2, lower ROC-AUC and a lower alarm rate indicate stronger suppression, so the
same margin applies with the sign reversed. Each condition is reported on its own, with no pooled verdict.

**Interpretation fixed in advance.**
- The injected loops are close to zero-gain by construction. A tie with N therefore means the labels do not
  separate the two measurements in that condition.
- If AST has an advantage over R only, the evidence supports conditioning on acquisition, not recurrence
  geometry.
- If N matches or beats AST, the conclusion is architectural generality, not diagnostic superiority.

## B. Rank saturation (Appendix I.4)

**Property.** If rank(V_i) = d, then V_i V_i⁺ = I and μ_i(t) = 1 for any new evidence.

**Numerical rank.** It is computed with the solver's tolerance, max(n, m) · machine-ε · σ_max, which is
the default of `np.linalg.lstsq(rcond=None)` and of `np.linalg.matrix_rank`.

**Substrates.**
- MetaWorld C0, I1 and I2 (d = 13).
- Crafter, clean and injected.
- MiniGrid (d = 364, 80 exchanges) and SAR (d = 4096, at most 20 turns) cannot saturate. This is reported as
  a structural fact.

**Exchange states.** "Active" means a non-empty history. "Contributing" means υ_i < 1.
- S0: no active history is saturated.
- S1: some active histories are saturated, but not all.
- S2: all active histories are saturated.
- Saturated histories of fully resolved requirements are flagged separately.

**Reported results:**
- the shares of each state over time;
- the first saturated exchange;
- the share of saturated histories among active and among contributing histories;
- the mean unresolved volume of saturated contributing histories;
- AST and lesion results stratified by S0 against S1 ∪ S2.

This analysis characterises the monitor. It is not a decision criterion.

## C. Stopping rule without friction (Appendix F.4)

**Policies.** The 300 saved policies in `checkpoints/study4/`, with no training.

**Evaluation.**
- The environment runs without the friction stop.
- The 50-exchange budget and the completion definition are unchanged.
- An episode is truncated at the first exchange where L(t) ≥ 3.
- There is one deterministic episode per policy.

**Reporting.** Table 1 metrics with the published bootstrap, reported separately for policies trained under
Condition A and Condition B.

**Interpretation fixed in advance.** The rule does not use friction, but it uses the same resolution map as
AST. It is related to the Coupled-Blind objective, which penalises exchanges without gain.
