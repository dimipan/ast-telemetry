"""Acquisition-structure statistics A1-A8 (docs/protocol_v21.md, section 1).
Reads trajectory files written by ./reproduce.sh studies. Read-only; no monitor is run."""
import argparse
import json
from pathlib import Path

import numpy as np

from asttel import trajectory
from asttel.params import UPSILON_COMPLETE as C

ATTRIBUTION = {"sar": "action", "multiwoz": "action (outcome fallback)", "minigrid": "behaviour",
               "boir": "inferred", "maptask": "outcome", "annomi": "outcome (fixed default)",
               "crafter": "outcome", "metaworld": "outcome"}


def conditions(root):
    sar = lambda scorer, reg: sorted((root / f"study1_sar_{scorer}" / "trajectories").glob(f"*_{reg}.jsonl"))
    rows = [(f"SAR {r} ({s})", "sar", sar(s, r)) for s in ("expert", "ensemble") for r in ("S1", "S2", "S3")]
    rows += [("MultiWOZ", "multiwoz", sorted((root / "study2_multiwoz/trajectories").glob("*.jsonl"))),
             ("Map Task", "maptask", sorted((root / "study2_maptask/trajectories").glob("*.jsonl"))),
             ("AnnoMI", "annomi", sorted((root / "study2_annomi/trajectories").glob("*.jsonl"))),
             ("MiniGrid I1 (loops scheduled)", "minigrid", sorted((root / "study3_minigrid/trajectories").glob("I1_*.jsonl"))),
             ("Crafter clean", "crafter", sorted((root / "study3_crafter/trajectories").glob("clean_*.jsonl"))),
             ("MetaWorld scripted", "metaworld", sorted((root / "study3_metaworld/trajectories").glob("C0_*.jsonl"))),
             ("BOIR S1", "boir", sorted((root / "study3_boir/trajectories").glob("S1_*.jsonl"))),
             ("BOIR S3", "boir", sorted((root / "study3_boir/trajectories").glob("S3_*.jsonl")))]
    return rows


def episodes(files):
    for f in files:
        header, records = trajectory.read(f)
        schema = header["schema"]
        groups = {}
        for r in records:
            groups.setdefault(r.get("epoch", 0), []).append(r)
        for recs in groups.values():
            U = np.array([[r["upsilon"][d] for d in schema] for r in recs])  # T x N
            prev = np.vstack([np.zeros(len(schema)), U[:-1]])
            target = [schema.index(r["target"]) if r["target"] in schema else None for r in recs]
            yield U, U - prev, prev, target


def stats(files, eps):
    n_ex = n_gain = n_co = 0
    req_complete = first_update = 0
    increments = []
    att = att_fail = 0
    runs, open_ex, open_in_long = [], 0, 0
    full_eps = full_ex = post = 0
    req_eps = req_final = 0
    for U, D, P, target in episodes(files):
        T, N = U.shape
        g = np.clip(D, 0, None)
        total = g.sum(axis=1)
        adv = (g > eps).sum(axis=1)
        n_ex += T
        n_gain += int((total > eps).sum())
        n_co += int(((total > eps) & (adv >= 2)).sum())
        for i in range(N):
            hit = np.nonzero(U[:, i] >= C)[0]
            if hit.size:
                req_complete += 1
                tc = hit[0]
                pos = np.nonzero(g[: tc + 1, i] > eps)[0]
                increments.append(len(pos))
                first_update += int(pos.size > 0 and pos[0] == tc and len(pos) == 1)
        for t, i in enumerate(target):
            if i is not None:
                att += 1
                att_fail += int(D[t, i] <= eps)
        is_open = (P < C).any(axis=1)
        run = 0
        flat_open = (total <= eps) & is_open
        open_ex += int(is_open.sum())
        lengths = []
        for t in range(T):
            if flat_open[t]:
                run += 1
            elif run:
                lengths.append(run)
                run = 0
        if run:
            lengths.append(run)
        runs += lengths
        open_in_long += sum(l for l in lengths if l >= 3)
        done = np.nonzero((U >= C).all(axis=1))[0]
        if done.size:
            full_eps += 1
            full_ex += T
            post += int(T - done[0] - 1)
        req_eps += N
        req_final += int((U[-1] >= C).sum())
    frac = lambda a, b: {"value": a / b if b else None, "num": a, "den": b}
    runs = np.array(runs) if runs else np.array([0])
    return {
        "n_exchanges": n_ex,
        "A1_intermittency": frac(n_gain, n_ex),
        "A2_first_update_completion": frac(first_update, req_complete),
        "A3_increments_to_completion": {"mean": float(np.mean(increments)) if increments else None, "n": len(increments)},
        "A4_co_advancement": frac(n_co, n_gain),
        "A5_unsuccessful_attributed": frac(att_fail, att),
        "A6_plateaus": {"n_runs": int((runs > 0).sum()), "median": float(np.median(runs)),
                        "p90": float(np.percentile(runs, 90)), "max": int(runs.max()),
                        "open_in_runs_ge3": frac(open_in_long, open_ex)},
        "A7_post_completion": {**frac(post, full_ex), "episodes_complete": full_eps},
        "A8_final_completion": frac(req_final, req_eps),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs")
    args = p.parse_args()
    root = Path(args.outputs)
    result = {}
    for label, kind, files in conditions(root):
        if not files:
            raise SystemExit(f"missing trajectories for {label}")
        result[label] = {"attribution": ATTRIBUTION[kind], "n_files": len(files),
                         "eps_1e-9": stats(files, 1e-9), "eps_0.01": stats(files, 0.01)}
    out = root / "v21"
    out.mkdir(parents=True, exist_ok=True)
    (out / "structure.json").write_text(json.dumps(result, indent=1, default=float))
    print(f"{'condition':32s} {'A1':>6s} {'A2':>11s} {'A3':>5s} {'A4':>6s} {'A5':>6s} {'A6 med/p90/max':>15s} {'A6>=3':>6s} {'A7':>10s} {'A8':>6s}")
    f = lambda x: "  n/a" if x["value"] is None else f"{x['value']:.2f}"
    for label, row in result.items():
        s = row["eps_1e-9"]
        a6 = s["A6_plateaus"]
        a3 = s["A3_increments_to_completion"]["mean"]
        print(f"{label:32s} {f(s['A1_intermittency']):>6s} {f(s['A2_first_update_completion']):>5s} (n={s['A2_first_update_completion']['den']:3d})"
              f" {('n/a' if a3 is None else f'{a3:.2f}'):>5s} {f(s['A4_co_advancement']):>6s} {f(s['A5_unsuccessful_attributed']):>6s}"
              f" {a6['median']:4.0f}/{a6['p90']:3.0f}/{a6['max']:3d}    {f(a6['open_in_runs_ge3']):>6s}"
              f" {f(s['A7_post_completion']):>5s} ({s['A7_post_completion']['episodes_complete']:3d}) {f(s['A8_final_completion']):>6s}")


if __name__ == "__main__":
    main()
