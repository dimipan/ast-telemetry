"""Protocol A: simple-detector comparison (docs/protocol.md, committed as bcaf495).

Detectors on the published Study 1 and Study 3 trajectories:
    AST     published friction SI, alarm SI > 0.20
    R       recurrence only (nearest-vector recurrence, no gain gate, no unresolved volume), alarm R > 0.20
    N       consecutive exchanges with aggregate gain < 0.01, alarm L >= k (k = 3 primary; 2 and 5 sensitivity)
    N_glob  N set to 0 after global mission completion
    N_loc   N set to 0 when the attributed requirement is locally complete (upsilon >= 0.80)
Secondary operating point (operating-point-matched comparison, not independent validation): the comparator threshold
whose alarm rate on the non-stall exchanges of the condition does not exceed AST's alarm rate there.
"""
import json

import numpy as np

from asttel.data import output_dir, write_json
from revision_common import (event_metrics, matched_threshold, negatives, no_gain_counters, sar_sessions,
                             study3_conditions)

THETA = 0.20
KS = (2, 3, 5)
K_PRIMARY = 3
MARGIN = 0.02
POST_COMPLETION = {"MiniGrid I2", "MetaWorld I2"}


def verdict(cell, ast_auc, comp_auc):
    if ast_auc is None or comp_auc is None:
        return "not evaluable"
    diff = ast_auc - comp_auc
    if cell in POST_COMPLETION:
        diff = -diff
    if diff > MARGIN:
        return "AST advantage"
    if diff < -MARGIN:
        return "comparator advantage"
    return "no difference demonstrated (within 0.02, descriptive)"


def resolution_state(runs, warmup, schema, complete=0.80):
    """Attained resolution on scored labelled exchanges (post-update state, as the monitor evaluates it)."""
    c = dict.fromkeys(("labelled", "nominal", "target_complete", "all_complete", "low_gain", "ast_alarms",
                       "ast_alarms_target_complete", "ast_alarms_all_complete"), 0)
    for records in runs:
        for r in records:
            if r["t"] <= warmup:
                continue
            if not r["stall_gt"]:
                c["nominal"] += 1
                continue
            up, target = r["upsilon"], r["target"]
            tc = target in up and up[target] >= complete
            ac = all(up[d] >= complete for d in schema)
            alarm = r["si"] > THETA
            c["labelled"] += 1
            c["target_complete"] += tc
            c["all_complete"] += ac
            c["low_gain"] += r["g"] < 0.01
            c["ast_alarms"] += alarm
            c["ast_alarms_target_complete"] += alarm and tc
            c["ast_alarms_all_complete"] += alarm and ac
    return c


def main():
    out = output_dir("revision")
    cells = study3_conditions()
    result = {"study3": {}, "sar": {}}
    for cell, (runs, warmup, close, schema) in cells.items():
        for records in runs:
            no_gain_counters(records, schema)
        ast = event_metrics(runs, "full", THETA, warmup, close)
        ast_neg_rate = ast["negative_alarm_rate"]
        row = {"AST": {"primary": ast}}
        row["R"] = {"primary": event_metrics(runs, "R", THETA, warmup, close)}
        tau = matched_threshold(negatives(runs, "R", warmup), ast_neg_rate)
        row["R"]["matched"] = {"threshold": tau, **event_metrics(runs, "R", tau, warmup, close)}
        for name in ("N", "N_glob", "N_loc"):
            row[name] = {f"k={k}": event_metrics(runs, name, k - 0.5, warmup, close) for k in KS}
            row[name]["primary"] = row[name][f"k={K_PRIMARY}"]
            tau = matched_threshold(negatives(runs, name, warmup), ast_neg_rate)
            row[name]["matched"] = {"threshold": tau, **event_metrics(runs, name, tau, warmup, close)}
        row["verdict_auc"] = {name: {"auc_difference_AST_minus_comparator":
                                     None if row[name]["primary"]["auc"] is None
                                     else ast["auc"] - row[name]["primary"]["auc"],
                                     "verdict": verdict(cell, ast["auc"], row[name]["primary"]["auc"])}
                              for name in ("R", "N", "N_glob", "N_loc")}
        if cell in POST_COMPLETION:
            row["post_completion_alarm_rate"] = {
                name: {"AST": ast["recall"], "comparator": row[name]["primary"]["recall"],
                       "difference_AST_minus_comparator": ast["recall"] - row[name]["primary"]["recall"]}
                for name in ("R", "N", "N_glob", "N_loc")}
        row["labelled_resolution_state"] = resolution_state(runs, warmup, schema)
        result["study3"][cell] = row

    sessions = sar_sessions()
    for _, _, records, schema in sessions:
        no_gain_counters(records, schema)
    detectors = {"AST": ("full", THETA), "R": ("R", THETA)}
    for name in ("N", "N_glob", "N_loc"):
        for k in KS:
            detectors[f"{name} k={k}"] = (name, k - 0.5)
    for det, (key, thr) in detectors.items():
        burden = {}
        for corpus, regime, records, _ in sessions:
            burden.setdefault(regime, []).append(100.0 * float(np.mean([r["scores"][key] > thr for r in records])))
        table = {reg: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for reg, v in burden.items()}
        table["G_SAR"] = (table["S2"]["mean"] + table["S3"]["mean"]) / 2 - table["S1"]["mean"]
        result["sar"][det] = table

    write_json(out / "detectors.json", result)
    for cell, row in result["study3"].items():
        print(f"\n== {cell}")
        for name in ("AST", "R", "N", "N_glob", "N_loc"):
            m = row[name]["primary"]
            auc = "  n/a" if m["auc"] is None else f"{m['auc']:.3f}"
            print(f"  {name:7s} AUC {auc}  prec {m['precision']:.3f}  recall {m['recall']:.3f}  "
                  f"span {m['span_coverage']:.3f}  neg-alarm {m['negative_alarm_rate']:.3f}")
        for name, v in row["verdict_auc"].items():
            print(f"  {name:7s} {v['verdict']}")
    print("\n== SAR stall burden (%)")
    for det, t in result["sar"].items():
        print(f"  {det:12s} " + "  ".join(f"{r} {t[r]['mean']:.2f}±{t[r]['sd']:.2f}" for r in ("S1", "S2", "S3"))
              + f"  G {t['G_SAR']:.2f}")


if __name__ == "__main__":
    main()
