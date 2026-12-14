# Reproduction record

## Release v2.1: the formulation paper

Release v2.1 reproduces *Task-Referenced Representation and Measurement of Information Acquisition*. It adds analyses
and figures that read the v2.0 outputs. The monitor, bindings, thresholds, data and every v2.0 result are unchanged.
The analysis protocol, fixed before computation, is [protocol_v21.md](protocol_v21.md).

```
./reproduce.sh studies    # v2.0 Studies 1-3, the trajectories every v2.1 analysis reads
./reproduce.sh v21        # v2.1 analyses and Figs. 1-5 (~4 min on one core)
```

| Paper item | Script | Output |
|---|---|---|
| Figs. 1 and 2, schematics (no data) | `schematics_v21.py` | `figures_v21/fig_concept.*`, `fig_architecture.*` |
| Fig. 3, acquisition structures | `figures_v21.py` | `figures_v21/fig_acquisition.*`; selection rule and files in `fig_acquisition.json` |
| Fig. 4, semantic substitution | `figures_v21.py` | `figures_v21/fig_semantic.*` |
| Fig. 5, measurement substitution | `figures_v21.py` | `figures_v21/fig_measurement.*`; plotted values in `fig_measurement.json` |
| Table 1; Appendix C, structure statistics A1-A8, gain tolerance 0.01, both SAR scorers | `v21_structure.py` | `v21/structure.json` |
| Appendix E.1, progress readouts with expected tie credit, analytical uniform baseline, first-maximum values | `v21_progress.py` | `v21/progress.json` |
| Appendix E.2-E.7, friction readouts | v2.0 `component_analysis.py`, `revision_detectors.py` | `component_analysis/`, `revision/detectors.json` |
| Appendix C.4, F and G | v2.0 studies 1-4 | as in the v2.0 table below |

**Checks.**
- `v21_progress.py` re-runs each study with a read-only copy of the monitor's counters after every update. Before
  any score is computed, it requires the re-run trajectories (υ, PE, SI, target) to equal the v2.0 trajectories.
  Otherwise it stops.
- `check.py` compares `v21/structure.json` and `v21/progress.json` with `reference/v21/`.
- With the first-maximum rule, the progress accuracies equal the v2.0 published values.
- Fig. 5 plots values read from `v21/progress.json`, `reference/revision/detectors.json` and
  `reference/component_analysis.json`. It recomputes nothing.

**Release check (v2.1).** A fresh `./reproduce.sh v21` on the outputs of `./reproduce.sh studies`, with the
environment of `requirements.txt`, took 3.5 min:
- Both v2.1 outputs match `reference/v21/` exactly (maximum difference 0).
- The figure data files and the rendered figures are identical to those in the paper.

**Evaluation correction.** The v2.0 progress evaluation credited the first maximum in schema order when scores
tied, and it used a sampled uniform baseline for the simulated substrates. v2.1 reports expected credit over tied
maxima and an analytical uniform baseline on the same events, beside the first-maximum values. The v2.0 outputs
and their reference files are kept unchanged.

`figures/` holds the figures of the v2.0 paper, written by `figures.py`. `figures_v21/` holds the figures of the
formulation paper.

## Release v2.0

### What reproduces what

`./reproduce.sh` writes every output to `$AST_OUTPUT` (default `outputs/`). It then compares each output with
`reference/` (`experiments/check.py`).

| Paper item | Script | Output |
|---|---|---|
| Fig. 3, acquisition trajectories (selection rule in `figures.acquisition_panels`) | the `study1`–`study3` scripts, `figures.py` | `figures/fig_acquisition.*` (selected files in `fig_acquisition.json`) |
| Fig. 4, SAR regimes; Results, SAR | `study1_sar.py --scores expert`, `figures.py` | `study1_sar_expert/` |
| SAR with automated scorers; Table B.1 | `study1_sar.py --scores ensemble`, `study1_agreement.py` | `study1_sar_ensemble/`, `study1_agreement/` |
| MultiWOZ | `study2_multiwoz.py` | `study2_multiwoz/` |
| HCRC Map Task | `study2_maptask.py` | `study2_maptask/` |
| AnnoMI; Table C.1; Fig. J.1 | `study2_annomi.py`, `figures.py` | `study2_annomi/` |
| MiniGrid; Extended Data Table 2; Fig. J.2 | `study3_minigrid.py`, `figures.py` | `study3_minigrid/` |
| Crafter; Extended Data Table 2 | `study3_crafter.py` | `study3_crafter/` |
| MetaWorld; Extended Data Table 2; Figs J.3 and J.4 | `study3_metaworld.py`, `figures.py` | `study3_metaworld/` |
| Table D.1, next-gain prediction | the three `study3_*.py` scripts | `pe` entries of each `summary.json` |
| BOIR; Table D.2 | `study3_boir.py` | `study3_boir/` |
| Tables E.1 and E.2, component analysis | `component_analysis.py` | `component_analysis/` |
| Appendix E.1, simpler detectors; Tables E.3–E.5 (all k ∈ {2, 3, 5}) | `revision_detectors.py` | `revision/detectors.json` |
| Appendix E.2, resolution state on labelled exchanges; Table E.6 | `revision_detectors.py` | `revision/detectors.json`, key `labelled_resolution_state` |
| Appendix F.4, stopping rule without friction; Table F.1 | `revision_termination.py` | `revision/termination.json` |
| Appendix I.4, rank saturation; Table I.1 | `revision_saturation.py` | `revision/saturation.json` |
| Table 1, Fig. 5, closed-loop PPO | `study4_evaluate.py checkpoints/study4`, `figures.py` | `study4/table1.json` |
| Appendix F, cost-weight calibration (ρ = 0.143) | `study4_train.py` | `checkpoints/study4/rho.json` |

Figs. 1 and 2, Extended Data Table 1, Table A.1 and Appendices G–I are descriptive. The bindings are in
`asttel/bindings/` and the monitor is in `asttel/monitor.py`. The protocol of Appendices E.1–E.2, F.4 and I.4 is
in [protocol.md](protocol.md).

### Release check (v2.0)

The run used a fresh Python 3.12 environment with the versions in `requirements.txt`. It ran on CPU only, with
single-thread BLAS.

- **Pre-checks:** the data checksums pass and the unit tests pass.
- **Full run:** `./reproduce.sh` (every target except retraining) took 17.5 min on one core.
- **Reference comparison:** all 15 outputs match `reference/`.
  - MetaWorld, a physics simulation, agrees to 1.8e-4, inside its documented tolerance.
  - Every other output agrees to 6e-14 or better.
- **Harness assertion:** the supplementary analyses compute every friction readout from the published
  monitor's state. They assert at every exchange that the full readout equals the unpatched
  `Monitor.friction`, called separately.

### Retraining Study 4

PPO training is seeded and single-threaded, so it is deterministic on a given machine. It is not
bit-identical across processors. The 300 policies behind Table 1 are therefore shipped in
`checkpoints/study4/`, and evaluating them reproduces Table 1 exactly.

A full retrain on different hardware leaves the ranking of the variants unchanged, and every published value
lies inside the retrained bootstrap interval:

| Variant | Condition B, categories resolved, published | retrained | Stall burden %, published | retrained |
|---|---|---|---|---|
| Baseline | 2.37 [1.67, 3.10] | 2.40 [1.73, 3.07] | 26.53 [21.34, 31.98] | 26.06 [20.86, 32.20] |
| Coupled-Blind | 3.53 [2.67, 4.37] | 3.27 [2.57, 3.87] | 12.90 [8.86, 17.43] | 12.91 [9.17, 16.79] |
| AST-Obs | 1.73 [0.73, 3.03] | 1.77 [0.73, 3.07] | 37.47 [27.58, 45.78] | 36.92 [27.00, 45.59] |
| AST-Pen | 7.07 [6.33, 7.77] | 6.97 [6.17, 7.73] | 0.00 | 0.00 |
| Full-AST | 6.93 [6.23, 7.60] | 7.03 [6.30, 7.77] | 0.00 | 0.00 |

The largest change is the AST-Obs stall burden under Condition A: 0.00 published against 0.87 [0.00, 2.60]
retrained.

### Departures from the protocol and implementation notes

- **Secondary operating point.** The protocol requires the comparator's nominal alarm rate to equal AST's.
  Integer counter scores tie, so the implemented rule takes the smallest threshold whose in-sample rate does
  not exceed AST's.
  - Equality holds in 6 of the 20 comparisons.
  - This tie-handling rule was not prespecified.
  - The same nominal exchanges select and evaluate the threshold.
- **Masking.** The completion gates of N_glob and N_loc mask the counter's output. The underlying count
  continues, so it reappears when attribution moves to an incomplete requirement.
- **Window size.** The counters' ROC-AUC uses the continuous count, so k changes only the alarm metrics.
- **SAR.** Stall burden is computed over all turns for every detector.
- **Saturation strata.** Span coverage is not defined within a stratum and is not reported. MetaWorld C0 has
  no stall labels, so only nominal alarm rates are reported for it.
- **Exploratory saturation count.** A count taken before the protocol gave 38 of 280 MetaWorld I1 stall
  exchanges in the saturated stratum. It is superseded by 40 of 280, or 40 of 200 scored.
- **Harness assertion.** In the first run, the assertion compared the patched readout with its own return
  value. It now calls the original method separately. All archived values were unchanged (maximum
  difference 0).
- **Added outputs.** Two outputs are added, with no analysis or parameter changed:
  - the resolution state on labelled exchanges (Table E.6);
  - the paired completion outcome of each policy under its own termination condition and under the no-gain
    rule (Table F.1).

### Gain-gate exposure counts not reported

An earlier version of the paper reported increases of 10.8 to 44.9 percentage points in alarm rate after
removing the gain gate, "in all seven eligible cells", with a Crafter count of 69 qualifying exchanges. The
eligibility rule that defines a qualifying exchange is not available, so these counts cannot be reproduced.

The revised paper therefore removes them. The ROC-AUC results of the component analysis (Table E.2) are
reproduced exactly and are kept. `component_analysis.py` marks the exposure cells as not reported.
