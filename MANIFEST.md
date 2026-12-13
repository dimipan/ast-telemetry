# Manifest

Each figure and table of the paper (29-page version, and the revised version with Appendices E.1-E.2, F.4 and
I.4), the script that produces it, and the output it is checked against. Outputs are written to
`outputs/<study>/` and compared with `reference/<study>.json` (and `reference/revision/*.json`) by
`experiments/check.py`.

| Paper item | Script | Output | Status |
|---|---|---|---|
| Fig. 1, Fig. 2 | Schematics; no data | — | — |
| Fig. 3, SAR regimes (child corpus, expert scores) | `study1_sar.py --scores expert`, `figures.py` | `study1_sar_expert/`, `figures/fig3_sar.pdf` | verified |
| Results, SAR with automated scorers; Table B.1 | `study1_sar.py --scores ensemble`, `study1_agreement.py` | `study1_sar_ensemble/`, `study1_agreement/` | verified |
| Results, MultiWOZ | `study2_multiwoz.py` | `study2_multiwoz/` | verified |
| Results, HCRC Map Task | `study2_maptask.py` | `study2_maptask/` | verified |
| Results, AnnoMI; Table C.1; Fig. J.1 | `study2_annomi.py`, `figures.py` | `study2_annomi/`, `figures/supp_annomi.pdf` | verified |
| Results, MiniGrid; Extended Data Table 2; Fig. J.2 | `study3_minigrid.py`, `figures.py` | `study3_minigrid/`, `figures/supp_minigrid.pdf` | verified |
| Results, Crafter; Extended Data Table 2 | `study3_crafter.py` | `study3_crafter/` | verified |
| Fig. 4, MetaWorld; Extended Data Table 2; Fig. J.3 | `study3_metaworld.py`, `figures.py` | `study3_metaworld/`, `figures/fig4_metaworld.pdf`, `figures/supp_metaworld.pdf` | verified |
| Table D.1, next-gain prediction | `study3_minigrid.py`, `study3_crafter.py`, `study3_metaworld.py` | `pe` entries of each `summary.json` | verified |
| Results, BOIR; Table D.2 | `study3_boir.py` | `study3_boir/` | verified |
| Table E.2, paired results of the full monitor and each lesion | `component_analysis.py` | `component_analysis/` | verified |
| Table E.1, deciding results (ROC-AUC changes, SAR stall burden, post-completion alarm rates) | `component_analysis.py` | `component_analysis/` | verified |
| Table E.1, gain-gate exposure cells ("10.8 to 44.9 points in all seven eligible cells", footnotes a-c) | — | — | removed from the revised paper: the original eligibility rule is unavailable (VERIFICATION.md) |
| Table 1, Fig. 5, closed-loop PPO | `study4_evaluate.py checkpoints/study4`, `figures.py` | `study4/table1.json`, `figures/fig5_rl.png` | verified |
| Appendix F, cost-weight calibration (ρ = 0.143) | `study4_train.py` | `checkpoints/study4/rho.json` | verified |
| Results 3.4.5 and Appendix E.1, simpler detectors; Tables E.3, E.4, E.5 (all k in {2, 3, 5}) | `revision_detectors.py` | `revision/detectors.json` | verified (revised paper) |
| Results 3.4.2-3.4.3 and Appendix E.2, resolution state on labelled exchanges; Table E.6 | `revision_detectors.py` | `revision/detectors.json`, key `labelled_resolution_state` | verified (revised paper) |
| Section 3.5 and Appendix F.4, no-gain stopping rule; Table F.1 | `revision_termination.py` | `revision/termination.json` | verified (revised paper) |
| Section 2.2 and Appendix I.4, rank saturation; Table I.1 | `revision_saturation.py` | `revision/saturation.json` | verified (revised paper) |
| Extended Data Table 1, Table A.1, Appendices G-I | Descriptive; bindings in `asttel/bindings/`, monitor in `asttel/monitor.py` | — | — |
