#!/usr/bin/env bash
# Reproduce the paper. Run from the repository root. Outputs go to $AST_OUTPUT (default outputs/).
#   ./reproduce.sh            every result: studies, component analysis, Study 4 evaluation of the saved policies,
#                             the revision analyses and the v2.1 analyses (~22 min on one core)
#   ./reproduce.sh studies    Studies 1-3 (~6 min on one core)
#   ./reproduce.sh components component analysis of the friction index, Appendix E (~4 min)
#   ./reproduce.sh rl-eval    Study 4: evaluate the 300 saved policies in checkpoints/study4 (Table 1, Fig. 5)
#   ./reproduce.sh revision   simpler detectors, resolution state, saturation and no-gain stopping rule
#                             (Appendix E.1-E.2, F.4 and I.4; docs/protocol.md) (~9 min)
#   ./reproduce.sh v21        v2.1: acquisition-structure statistics, progress readouts with expected tie credit,
#                             and Figs. 1-5 of the formulation paper (needs studies) (~4 min)
#   JOBS=16 ./reproduce.sh rl-train   Study 4: retrain the 300 policies, then evaluate them (~1-2 h on 16 cores)
# Every target ends with the figures and a comparison of all results with reference/.
set -euo pipefail
cd "$(dirname "$0")"
export AST_OUTPUT="${AST_OUTPUT:-outputs}" PYTHONPATH="${PYTHONPATH:-}:$PWD"
JOBS="${JOBS:-1}"

studies() {
    python experiments/study1_sar.py --scores expert
    python experiments/study1_sar.py --scores ensemble
    python experiments/study1_agreement.py
    python experiments/study2_maptask.py
    python experiments/study2_multiwoz.py
    python experiments/study2_annomi.py
    python experiments/study3_minigrid.py
    python experiments/study3_crafter.py
    python experiments/study3_metaworld.py
    python experiments/study3_boir.py
}
components() { python experiments/component_analysis.py; }
rl_eval() { python experiments/study4_evaluate.py checkpoints/study4; }
revision() {
    python experiments/revision_detectors.py
    python experiments/revision_saturation.py
    python experiments/revision_termination.py
}
v21() {
    python experiments/v21_structure.py --outputs "$AST_OUTPUT"
    PYTHONPATH="$PYTHONPATH:$PWD/experiments" python experiments/v21_progress.py --outputs "$AST_OUTPUT"
    python experiments/figures_v21.py --outputs "$AST_OUTPUT"
    python experiments/schematics_v21.py --out "$AST_OUTPUT/figures_v21"
}
rl_train() {
    python experiments/study4_train.py --jobs "$JOBS"
    python experiments/study4_evaluate.py "$AST_OUTPUT/study4_checkpoints"
}

case "${1:-all}" in
    studies) studies ;;
    components) components ;;
    rl-eval) rl_eval ;;
    revision) revision ;;
    rl-train) rl_train ;;
    v21) v21 ;;
    figures) ;;
    all) studies; components; rl_eval; revision; v21 ;;
    *) echo "usage: $0 [all|studies|components|rl-eval|revision|v21|rl-train|figures]"; exit 1 ;;
esac
python experiments/figures.py --outputs "$AST_OUTPUT"
python experiments/check.py --outputs "$AST_OUTPUT"
