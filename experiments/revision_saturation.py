"""Protocol B: historical-subspace saturation audit (docs/protocol.md, committed as bcaf495).

For every scored exchange and every requirement with a non-empty history (active), the numerical rank of the
history is computed with the solver's tolerance before the current exchange is appended, exactly the history the
published friction uses. A history is saturated when its rank equals the representation dimension d, which makes
its recurrence mu_i = 1 for any new evidence.

Exchange states: S0 no active history saturated; S1 some but not all; S2 all active histories saturated.
Contributing histories have upsilon_i < 1 (non-zero numerator weight); saturated histories of fully resolved
requirements (upsilon_i = 1) are flagged: they enter the denominator only.
The estimator is not changed. This is a characterisation, not a decision criterion.
"""
import numpy as np

from asttel.bindings import minigrid
from asttel.data import load_json, output_dir, write_json
import revision_common as rc
from revision_common import READOUTS, auc, study3_conditions, traced

LESIONS = ("full", "no_gate", "no_volume", "nearest")
THETA = 0.20


def annotate(records, schema):
    for r in records:
        dim, ranks = r["dim"], r["ranks"]
        active = sorted(ranks)
        sat = [d for d in active if dim is not None and ranks[d] >= dim]
        contributing = [d for d in active if r["upsilon"][d] < 1.0]
        r["n_active"], r["n_sat"] = len(active), len(sat)
        r["n_contrib"], r["n_sat_contrib"] = len(contributing), len([d for d in sat if d in contributing])
        r["n_sat_resolved"] = len([d for d in sat if r["upsilon"][d] >= 1.0])
        r["sat_volumes"] = [1.0 - r["upsilon"][d] for d in sat if d in contributing]
        r["state"] = "S0" if not sat else ("S2" if len(sat) == len(active) else "S1")


def summarise(runs, warmup, dim_hint):
    recs = [r for records in runs for r in records if r["dim"] is not None]
    dims = sorted({r["dim"] for r in recs})
    states = {s: float(np.mean([r["state"] == s for r in recs])) for s in ("S0", "S1", "S2")}
    by_bin = {}
    for r in recs:
        b = f"{10 * ((r['t'] - 1) // 10) + 1}-{10 * ((r['t'] - 1) // 10) + 10}"
        by_bin.setdefault(b, []).append(r["state"])
    bins = {b: {s: float(np.mean([x == s for x in v])) for s in ("S0", "S1", "S2")} | {"n": len(v)}
            for b, v in sorted(by_bin.items(), key=lambda kv: int(kv[0].split("-")[0]))}
    firsts = [next((r["t"] for r in records if r.get("n_sat", 0) > 0), None) for records in runs]
    hit = [f for f in firsts if f is not None]
    frac_active = [r["n_sat"] / r["n_active"] for r in recs if r["n_active"]]
    frac_contrib = [r["n_sat_contrib"] / r["n_contrib"] for r in recs if r["n_contrib"]]
    vols = [v for r in recs for v in r["sat_volumes"]]
    strata = {}
    for name, keep in (("S0", lambda r: r["state"] == "S0"), ("S1+S2", lambda r: r["state"] in ("S1", "S2"))):
        sel = [r for records in runs for r in records if r["t"] > warmup and r["dim"] is not None and keep(r)]
        pos = [r for r in sel if r.get("stall_gt")]
        neg = [r for r in sel if not r.get("stall_gt")]
        strata[name] = {"n_event": len(pos), "n_clean": len(neg)}
        for les in LESIONS:
            p = [r["readouts"][les] for r in pos]
            n = [r["readouts"][les] for r in neg]
            strata[name][les] = {
                "auc": auc(p, n),
                "mean_si_event": float(np.mean(p)) if p else None,
                "mean_si_clean": float(np.mean(n)) if n else None,
                "alarm_rate_event": float(np.mean(np.array(p) > THETA)) if p else None,
                "alarm_rate_clean": float(np.mean(np.array(n) > THETA)) if n else None,
            }
    return {
        "representation_dim": dims or [dim_hint],
        "exchanges": len(recs),
        "state_shares": states,
        "state_shares_by_exchange_bin": bins,
        "sessions_with_saturation": f"{len(hit)}/{len(runs)}",
        "first_saturation_exchange": {"min": min(hit), "median": float(np.median(hit))} if hit else None,
        "mean_share_saturated_of_active": float(np.mean(frac_active)) if frac_active else 0.0,
        "mean_share_saturated_of_contributing": float(np.mean(frac_contrib)) if frac_contrib else 0.0,
        "exchanges_with_saturated_resolved_history": int(sum(r["n_sat_resolved"] > 0 for r in recs)),
        "mean_unresolved_volume_of_saturated_contributing": float(np.mean(vols)) if vols else None,
        "stratified_metrics": strata,
    }


def structural():
    """MiniGrid and SAR: compare representation dimension with the longest requirement history."""
    out = {}
    runs = [traced(minigrid.run_session, s, ((8, 20), (40, 50))) for s in range(20)]
    max_hist = max(max(r["ranks"].values(), default=0) for records in runs for r in records)
    dims = {r["dim"] for records in runs for r in records if r["dim"] is not None}
    out["MiniGrid I1"] = {"representation_dim": sorted(dims), "max_history_rank": max_hist,
                          "max_exchanges": 80, "can_saturate": False}
    lengths = []
    for corpus in ["hiker", "elderly", "child"]:
        c = load_json("sar", f"{corpus}.json")
        lengths += [len(v) for v in c["scenarios"].values()]
    out["SAR"] = {"representation_dim": 4096, "max_turns_per_session": max(lengths), "can_saturate": False}
    return out


def main():
    rc.WITH_RANKS["on"] = True
    out = output_dir("revision")
    cells = study3_conditions(include_clean=True)
    result = {"structural": structural()}
    for cell in ("Crafter clean", "Crafter injected", "MetaWorld C0", "MetaWorld I1", "MetaWorld I2"):
        runs, warmup, _, schema = cells[cell]
        for records in runs:
            annotate(records, schema)
        result[cell] = summarise(runs, warmup, None)
    write_json(out / "saturation.json", result)
    print(result["structural"])
    for cell in ("Crafter clean", "Crafter injected", "MetaWorld C0", "MetaWorld I1", "MetaWorld I2"):
        s = result[cell]
        print(f"\n== {cell}: d={s['representation_dim']}  exchanges {s['exchanges']}  states {s['state_shares']}")
        print(f"   sessions saturating {s['sessions_with_saturation']}  first {s['first_saturation_exchange']}  "
              f"share of active {s['mean_share_saturated_of_active']:.3f}  of contributing "
              f"{s['mean_share_saturated_of_contributing']:.3f}  vol {s['mean_unresolved_volume_of_saturated_contributing']}")
        for st, m in s["stratified_metrics"].items():
            f = m["full"]
            print(f"   {st:6s} n_event {m['n_event']:4d} n_clean {m['n_clean']:4d}  AST auc {f['auc']}  "
                  f"alarm event {f['alarm_rate_event']}  alarm clean {f['alarm_rate_clean']}")


if __name__ == "__main__":
    main()
