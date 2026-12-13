# Verification

## 2026-12-12/13: full reproduction of the 29-page paper

Fresh Python 3.12 environment (versions in `requirements.txt`), AMD Ryzen 7 5800H, CPU only. The data
checksums passed (`sha256sum -c data/MANIFEST.sha256`), and the 14 unit tests passed.

**Studies 1-3.** All ten summaries match `reference/` (maximum absolute difference 2e-4 in MetaWorld, physics
simulation; below 1e-13 elsewhere). Run time 5.5 min on one core.

**Component analysis.** `experiments/component_analysis.py` was written for this repository from the lesion
definitions in Appendix E. All 24 rows of Table E.2 match the paper to the printed digit. The full readout
equals the monitor's own friction at every exchange (asserted in the script).
- The gain-gate exposure cells of Table E.1 are not reproduced yet. A rule of positive realised gain above
  0.01 with a non-empty recurrence history gives the paper's 10.8-point increase in MetaWorld C0 and I2. It
  gives neither the Crafter count (69 exchanges, 62 seeds) nor exactly seven eligible cells. The original
  eligibility rule is needed.

**Study 4, saved policies.** Evaluating the 300 policies in `checkpoints/study4/` reproduces Table 1 exactly
(maximum absolute difference 2e-16). The calibration gives ρ = 0.143, as in the paper.

**Study 4, retrained.** All 300 policies were retrained from scratch on this machine.
- Training is deterministic here. Two retrains, with PyTorch 2.15.0 / NumPy 2.5.5 and with the original
  PyTorch 2.14.1 / NumPy 2.2.6, gave bit-identical weights.
- The original policies were trained on another machine (Python 3.10, Ubuntu 22.04), and the retrained
  weights differ from them. Small floating-point differences between processors grow during PPO training.
- Every published Table 1 value lies within the bootstrap interval of the retrained policies, and the ranking
  of the variants is unchanged. The largest change is the AST-Obs stall burden under termination A, 0.00
  published against 0.87 [0.00, 2.60] retrained.

| Variant | Termination B, categories resolved, published | retrained | Stall burden %, published | retrained |
|---|---|---|---|---|
| Baseline | 2.37 [1.67, 3.10] | 2.40 [1.73, 3.07] | 26.53 [21.34, 31.98] | 26.06 [20.86, 32.20] |
| Coupled-Blind | 3.53 [2.67, 4.37] | 3.27 [2.57, 3.87] | 12.90 [8.86, 17.43] | 12.91 [9.17, 16.79] |
| AST-Obs | 1.73 [0.73, 3.03] | 1.77 [0.73, 3.07] | 37.47 [27.58, 45.78] | 36.92 [27.00, 45.59] |
| AST-Pen | 7.07 [6.33, 7.77] | 6.97 [6.17, 7.73] | 0.00 | 0.00 |
| Full-AST | 6.93 [6.23, 7.60] | 7.03 [6.30, 7.77] | 0.00 | 0.00 |

## 2026-12-13: revision analyses A–C (PROTOCOL_REVISION.md, commit bcaf495)

Run as specified, with no change to `asttel/`. Outputs are in `reference/revision/`.

**Harness check.** The AST rows recomputed by `revision_detectors.py` equal the published Extended Data Table 2
and Table E.2 values. The full readout equals the monitor's own friction at every exchange (asserted).

**Run times.** A 3.3 min, B 5.3 min, C 8 s (one core).

**Implementation clarifications:**
- **Matched operating point.** It is the smallest threshold whose alarm rate on non-stall exchanges does not
  exceed AST's rate there. Ties in integer scores prevent exact equality, so the achieved rates are reported.
  This is an operating-point-matched comparison. The same negatives select and evaluate the threshold, so it
  is not independent validation.
- **Window sensitivity.** The no-gain ROC-AUC uses the continuous counter, so k changes only the alarm
  metrics.
- **SAR.** Stall burden for every detector is computed over all turns, as for AST.
- **Saturation strata.** Span coverage is not defined within a stratum, so it is not reported per stratum.
  MetaWorld C0 has no stall labels, so only clean alarm rates are reported for it.

## 2026-12-13: corrections after the independent audit

The entry above is kept as written. It is corrected here.

- **Harness assertion.**
  - The entry above says the full readout "equals the monitor's own friction at every exchange (asserted)". That
    assertion was self-referential. `revision_common._friction` replaced `Monitor.friction` and returned its own
    `full` readout, so the check compared the replacement with itself.
  - `revision_common` now keeps the unpatched `Monitor.friction` and asserts at every exchange that the `full`
    readout equals it, called separately on the same state (tolerance 1e-12).
  - Rerun on 2026-12-13 (Python 3.12, single-thread BLAS): the assertion held at every exchange of A, B and C. All
    previously archived values in `reference/revision/*.json` are unchanged (max |diff| 0).
  - A standalone check before the fix found the same result: 8,848 calls, max difference 0.0.
  - The independent audit found exact agreement by the same method.
- **Secondary operating point.**
  - `PROTOCOL_REVISION.md` required each comparator's negative alarm rate to equal AST's. The implemented rule
    takes the smallest threshold whose in-sample rate does not exceed AST's, because integer counter scores tie.
  - Equality holds in 6 of the 20 comparisons.
  - This tie-handling rule was not prespecified. It was documented with the results, without a prior amendment.
  - The same nominal exchanges select and evaluate the threshold, so these are in-sample operating points.
- **Preliminary saturation count.**
  - The exploratory count made before the protocol, 38 of 280 MetaWorld I1 stall exchanges in the saturated
    stratum, is superseded: the count is 40/280 before warm-up exclusion and 40/200 scored.
  - The difference of two events is not explained by warm-up exclusion.
  - The exploratory 74% and 60% shares are unchanged.
- **Added outputs.** No analysis or parameter changed.
  - `detectors.json` gains `labelled_resolution_state`: attained resolution and AST alarm location on scored
    labelled exchanges (paper Table E.6).
  - `termination.json` gains `paired_with_own_termination_condition`: each policy evaluated under its own
    termination condition and under the no-gain rule (Table F.1). All 209 policies that complete under their own
    condition complete on the same exchange under the no-gain rule. The 91 others fail under both.
- **Reproduction.** `./reproduce.sh` now runs these analyses (`revision` target, also part of `all`), and
  `check.py` compares `outputs/revision/*.json` with `reference/revision/`.

## 2026-12-13: Investigation D closed by removal (option C)

- **Claims.** The 29-page paper's Table E.1 exposure cells could not be reproduced: "10.8 to 44.9 percentage
  points in all seven eligible cells" and footnote b (Crafter: 69 qualifying exchanges, 62 seeds, 44.9 points;
  25 exchanges after warm-up, 80.0 points).
- **Search.** The eligibility rule that defines a qualifying exchange was not found on the working machine:
  - home directory, session records, archives;
  - the earlier public repository and its outputs.
  The folder `ast_manuscript_revision` on the other machine was not available.
  The `results/checks` path cited by the 29-page paper was never part of the public repository.
- **Decision.** The advisers authorised removal (option C) and ruled out constructing a new rule. The revised paper
  therefore removes:
  - the seven-cell claim and footnote b;
  - footnote c, which qualified the cell count;
  - footnote a, the amendment chronology, whose timing cannot be substantiated;
  - the eligibility-rule sentence;
  - the statements that the component analysis and its criteria were prespecified.
- **Kept.** Every value in Table E.2 (reproduced exactly) and the analytical property of the gate: D(rho) <= 1
  for rho >= 0, so the gate cannot raise friction under non-negative gain.
- **Code and reference.** `component_analysis.py` and `reference/component_analysis.json` now mark the exposure
  cells as not reported. No analysis was rerun under a new rule.

## 2026-12-13: release check for v2.0

A fresh output folder, Python 3.12, single-thread BLAS. `./reproduce.sh` (all targets except retraining) ran in 17.5 min.

- **Exit status:** zero.
- **Reference comparison:** all 15 outputs match `reference/`.
  - Study 3 MetaWorld agrees to 1.8e-4, inside its documented tolerance.
  - Every other output agrees to 6e-14 or better, including the component analysis, Study 4 and the three revision analyses.
