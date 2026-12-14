# AST formulation study: protocol (committed before execution)

Date: 2026-12-14. Amends `DESIGN.md` according to the adviser's six corrections and the clarification on scope.
Data: the trajectories and states produced by the v2.0 release (`./reproduce.sh studies`, checked against
`reference/`). The monitor, bindings, thresholds and data are unchanged. New code lives on branch
`versionB-acquisition-figure` of `ast-telemetry`, which becomes the v2.1 release after approval.

## 0. Findings of the implementation inspection (before any computation)

**Attribution.** §2.1 of the paper defines i_t as "the requirement targeted by the preceding action". The bindings implement it in two different ways.

| Substrate | Attribution rule in code | Kind |
|---|---|---|
| SAR | scripted `target_dimension` of the question | action-derived |
| MultiWOZ | regular-expression slot request in the system turn; fallback: the slot with the largest belief change in the same exchange | action-derived with outcome fallback |
| MiniGrid | sector in which the agent spent most steps during the exchange | behaviour-derived |
| BOIR | maximum a posteriori hypothesis of the window | inferred by the estimator |
| Map Task | landmark with the highest resolution score in the same exchange; `general` (⊥) if none | **outcome-derived** |
| AnnoMI | dimension with the highest score in the same exchange; **`presenting_problem` if none** | **outcome-derived with a fixed default** |
| Crafter | requirement with the largest gain in the same exchange; if no gain, argmax of s_i(1 − υ_i) | **outcome-derived** |
| MetaWorld | same rule as Crafter; when every milestone is resolved, the argmax ties at 0 and returns `reach` | **outcome-derived** |

**Consequences.**
- Under outcome-derived attribution, an attributed exchange is, by construction, mostly one in which the attributed requirement gained. The attempt and success counters therefore do not measure the yield of attempts. This affects the PE yield term, the empirical-yield implementation in C, and statistic A5 below.
- The fixed AnnoMI default places every unscored exchange in the history of `presenting_problem`.
- No future information is used. Attribution reads only the current exchange's evidence, which the monitor receives in the same step.

**Proposed handling.** This is a disclosure, not a correction.
- The paper states the attribution rule of each binding as a binding assumption.
- A5 and the yield-based progress implementation are reported separately for action-derived and outcome-derived substrates.
- Changing the bindings is out of scope unless the author decides otherwise.

**Resolution granularity is set by the binding.** Some structures in Table A are therefore partly encoded by the binding.

| Substrate | Granularity of s_i |
|---|---|
| MultiWOZ | binary belief-state slots (0 or 1, cumulative) |
| Crafter | fraction of satisfied rubric predicates (steps of 1/2 or 1/3, or 0/1) |
| MetaWorld | milestone scores from kinematic thresholds |
| SAR, Map Task, AnnoMI | graded expert or annotation scores |
| MiniGrid | fraction of revealed walkable tiles |
| BOIR | posterior p (true hypothesis) or 1 − p (competitors) |

Table A reports granularity beside the statistics.

**Other observations.**
- SAR scores are per answer, not cumulative, so the max update is non-trivial. MultiWOZ scores are the cumulative belief state, so the max update is idempotent there.
- One SAR S3 turn carries a score that differs from the same answer's score elsewhere. This is a property of the corpus and is left unchanged.
- MiniGrid has no condition without loops. Its structure statistics therefore come from I1 (loops scheduled at exchanges 8–19 and 40–49) and are labelled as such.

## 1. Investigation A: acquisition-structure statistics

**Conventions.**
- **Episode.** One trajectory file. BOIR is split into epochs, because the state resets at each goal change.
- **Gain tolerance.** ε = 1e-9, the convention of the existing PE and atomicity analyses. As a sensitivity setting, every statistic is also computed with ε = 0.01.
- **Completion.** υ_complete = 0.80, the paper's convention. "Open" means υ_i < 0.80.
- **Increments.** Δυ_i(t) = υ_i(t) − υ_i(t−1) within an episode, with υ(0) = 0 at each episode or epoch start.
- **Aggregation.** Exchange-level fractions are pooled over all exchanges of the condition. Requirement-level fractions are pooled over requirement-episodes. Run lengths are pooled over runs.
- **Empty denominators.** Reported as "n/a" with n = 0. Every cell reports its denominator.

| ID | Statistic | Definition | Denominator |
|---|---|---|---|
| A1 | intermittency | exchanges with Σ_i Δυ_i(t) > ε | all exchanges |
| A2 | first-update completion | requirement-episodes whose first positive increment brings υ_i to ≥ 0.80 | requirement-episodes that reach ≥ 0.80 |
| A3 | increments to completion | mean number of positive increments of requirement i up to and including the exchange at which υ_i first reaches ≥ 0.80 | same as A2 |
| A4 | co-advancement | exchanges at which ≥ 2 requirements have Δυ_i > ε. This is not a measure of sequential order. | exchanges with Σ Δυ > ε |
| A5 | unsuccessful attributed attempts | attributed exchanges (i_t ∈ M) with Δυ_{i_t}(t) ≤ ε | attributed exchanges; split by attribution kind (§0) |
| A6 | plateau runs | maximal runs of consecutive exchanges with Σ Δυ ≤ ε during which some requirement is open at υ(t−1); runs end at episode or epoch boundaries | runs; report median, 90th percentile, maximum, and the fraction of open exchanges inside runs of length ≥ 3 |
| A7 | post-completion activity | exchanges strictly after the first exchange at which every requirement is ≥ 0.80 | all exchanges of episodes that reach full completion; also report the number of such episodes |
| A8 | final completion | requirement-episodes with υ_i ≥ 0.80 at the last exchange | requirement-episodes |

**Conditions.**
- SAR S1, S2 and S3, each under the expert scorer and the LLM-ensemble scorer (three corpora each).
- MultiWOZ (40), Map Task (27), AnnoMI (20).
- MiniGrid I1 (20 seeds, loops scheduled).
- Crafter clean (100 seeds).
- MetaWorld C0, the scripted controller (all qualified seeds).
- BOIR S1 and S3 (by epoch).

**Investigation B** is the SAR rows of this table under the two scorers, read alongside the existing telemetry comparison (Appendix Table B.1). No new scoring and no LLM inference.

**Reading.** Descriptive and conditional on each binding. No cross-substrate test.

## 2. Investigation C: measurement substitution

### 2.1 Categories of channel requirement

| Category | Progress channel | Friction channel |
|---|---|---|
| **Interface requirement** (needed to be an implementation) | causal function of A_t, the acquisition state and histories through exchange t; one non-negative score per declared requirement; used as a ranking | causal function of A_t; one scalar per exchange; higher means more activity without acquisition; may be thresholded |
| **Measurement desiderata** (desirable; assessed, not required) | P-D1 a fully resolved requirement does not outrank open ones; P-D2 uses only declared inputs (no environment access) | F-D1 bounded in [0, 1]; F-D2 non-increasing in realised gain with other inputs fixed; F-D3 zero when every requirement is fully resolved; F-D4 non-decreasing over a run of unproductive exchanges; F-D5 zero before any history exists |
| **Implementation properties** | which desiderata each implementation satisfies, partly satisfies or violates (analytical, §3) | same |
| **Empirical behaviour** | next-gain events (2.2) | existing loop windows and SAR regimes (2.3) |

The desiderata are not taken from PE^B or SI^⊥, and neither reference implementation satisfies all of them.

### 2.2 Progress implementations

**Implementations.**
- PE^B, the reference.
- Empirical yield, P_i = (1 + k_i)/(2 + m_i), from the monitor's attempt and success counters.
- Unresolved volume, P_i = 1 − υ_i.
- Recency, as defined by each study's original evaluation.

**Timing.** A score at prediction exchange t uses the state after the update at t, exactly as the original evaluation does.

**Events.** Unchanged:
- `events.pe_metrics` for MiniGrid I1, Crafter (clean and injected) and MetaWorld (clean and I1), with the original warm-up and k ∈ {1, 3, 5};
- the MultiWOZ next-slot event of `study2_multiwoz.next_slot_prediction`;
- the Map Task k = 5 mention event of `study2_maptask.next_gain_prediction`.

**Eligibility.** All declared requirements are candidates for every implementation. This matches the original evaluation.

**Ties.** Expected hit = |argmax set ∩ event set| / |argmax set|, with ties at a tolerance of 1e-12. This is applied to all four implementations. The original PE values, which take the first maximum, are recomputed and reported beside the tie-corrected values. The published numbers remain the published numbers.

**State reconstruction.**
- Counters are not stored in the trajectory files. The studies are therefore re-run with a read-only wrapper around `Monitor.step` that copies the counters after each step.
- Before any score is computed, the re-run records must equal the v2.0 trajectories (υ, PE, SI, target). Otherwise the run stops.

**Reporting.**
- Accuracy by implementation, substrate and horizon, with n.
- Attribution kind (§0) is shown beside each substrate.
- No significance claims and no "best" implementation.

### 2.3 Friction implementations

These are re-tabulated from existing outputs (`reference/component_analysis.json`, `reference/revision/detectors.json`). Nothing is recomputed.

**Implementations.**
- SI^⊥, the reference.
- Nearest-vector SI (Lc).
- SI without unresolved-volume weighting (Lb).
- SI without the gain gate (La).
- Recurrence only (R).
- No-gain counter (N), and the counter masked by completion (N_glob, N_loc).

**Reported.** The existing ROC-AUC, alarm rate on labelled exchanges and nominal alarm rate, plus SAR regime separation. These are arranged by implementation and analysed against the properties in §3.

## 3. Formal properties: statements with assumptions

**Standing assumptions (H).**
- H1: a fixed schema M within an episode.
- H2: υ(0) = 0, and histories and counters are empty at the start of each episode or epoch.
- H3: a fixed configuration Θ.
- H4: deterministic measurement functions Ψ.
- H5: the binding output at t depends only on evidence y_1..y_t. The binding is causal, and AST cannot guarantee this.

| Property | Statement | Holds under |
|---|---|---|
| T1 causality | z_t is a function of (s, r, i)_{1:t} | H1–H5 |
| T2 process invariance | two processes producing identical bound sequences (s, r, i)_{1:t} receive identical z_{1:t} | H1–H4 |
| T3 information bound | if two evidence streams have identical bound sequences, no Ψ can distinguish them; what the binding discards is unrecoverable | H1–H4 |
| T4 boundedness | υ_i(t) ∈ [0, 1] | s_i ∈ [0, 1] |
| T5 monotonicity | υ_i is non-decreasing within an episode | the max update (H2 resets) |
| T6 binding substitution | replacing (S, e, attribution rule) changes the input sequence and leaves U and Ψ unchanged | architecture |
| T7 measurement substitution | replacing Ψ leaves the binding and U unchanged | architecture; whether the new Ψ is *meaningful* is empirical |

These are properties of the construction. They are not presented as findings.

## 4. Literature check (before the novelty statement is drafted)

The check is bounded and uses primary sources only.
- Closest candidates:
  - task-progress monitors in vision-language navigation;
  - learned progress or value estimation in robot learning;
  - runtime verification over signals;
  - turn-level information and redundancy metrics for dialogue (Gorle et al.);
  - trajectory and failure monitors for LLM agents.
- Output: a table with the columns "what it establishes", "what it shares", "difference" (rules §2.2).
- If a source can't be accessed, that is stated.

## 5. Reporting rule

Every result is reported, including results that run against the relationships anticipated in `DESIGN.md` §4C. The relation between acquisition structure and measurement behaviour is described as consistent or inconsistent with the observed structure. It is not claimed as a cause, and it is not claimed to predict behaviour in new domains.
