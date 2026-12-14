"""Progress-channel substitution (docs/protocol_v21.md, section 2.2).
Re-runs the studies with a read-only wrapper that copies the attempt and success counters after each monitor step,
checks that the re-run trajectories equal the v2.0 trajectories, then scores four progress implementations on the
original next-gain events with expected tie credit."""
import argparse
import json
from pathlib import Path

import numpy as np

from asttel import dialogue, trajectory
from asttel.data import load_embeddings, load_json
from asttel.monitor import Monitor
from asttel.bindings import minigrid, crafter as cr, metaworld as mw

import study2_maptask as maptask
import study2_multiwoz as multiwoz
import study3_crafter as s3c
import study3_metaworld as s3m
import study3_minigrid as s3g

SNAP = []
_step = Monitor.step


def _traced(self, embedding, scores, target):
    out = _step(self, embedding, scores, target)
    SNAP.append({"attempts": dict(self.attempts), "successes": dict(self.successes)})
    return out


Monitor.step = _traced


def attach(records):
    """Pair the last len(records) snapshots with the records (one step per record)."""
    snaps = SNAP[-len(records):]
    SNAP.clear()
    for r, s in zip(records, snaps):
        r["_att"], r["_suc"] = s["attempts"], s["successes"]
    return records


def check(records, path):
    _, ref = trajectory.read(path)
    assert len(ref) == len(records), path
    for a, b in zip(records, ref):
        assert a["target"] == b["target"], path
        for key in ("upsilon", "pe"):
            for d in b[key]:
                assert abs(a[key][d] - b[key][d]) < 1e-9, (path, key, d)
        assert abs(a["si"] - b["si"]) < 1e-9, path


def scores(record, kind):
    if kind == "pe":
        return record["pe"]
    if kind == "residual":
        return {d: 1.0 - u for d, u in record["upsilon"].items()}
    if kind == "yield":
        return {d: (1.0 + record["_suc"][d]) / (2.0 + record["_att"][d]) for d in record["upsilon"]}
    raise ValueError(kind)


def credit(score, event, tol=1e-12):
    top = max(score.values())
    tied = [d for d, v in score.items() if v >= top - tol]
    return len(set(tied) & event) / len(tied)


def first_max(score, event):
    return float(max(score, key=score.get) in event)


TIES = {}


def tie_stat(key, score, event, tol=1e-12):
    top = max(score.values())
    tied = [d for d, v in score.items() if v >= top - tol]
    t = TIES.setdefault(key, {"events": 0, "tied": 0, "tied_first_hit": 0.0, "tied_expected_hit": 0.0, "tie_size": 0})
    t["events"] += 1
    if len(tied) > 1:
        t["tied"] += 1
        t["tie_size"] += len(tied)
        t["tied_first_hit"] += float(tied[0] in event)
        t["tied_expected_hit"] += len(set(tied) & event) / len(tied)


KINDS = ("pe", "yield", "residual")
CURRENT = ["?"]


def study3_events(runs, warmup, horizons=(1, 3, 5), eps=1e-9):
    out = {}
    for k in horizons:
        acc = {kind: 0.0 for kind in KINDS}
        pe_first = recency = uniform = n = 0
        for records in runs:
            for j in range(warmup, len(records) - k):
                base = records[j - 1]
                gained = {d for q in records[j:j + k] for d, u in q["upsilon"].items()
                          if u > base["upsilon"].get(d, 0) + eps}
                if not gained:
                    continue
                n += 1
                for kind in KINDS:
                    acc[kind] += credit(scores(base, kind), gained)
                pe_first += first_max(base["pe"], gained)
                tie_stat(CURRENT[0] + f"/k={k}", base["pe"], gained)
                recency += base["target"] in gained
                uniform += len(gained) / len(base["upsilon"])
        out[f"k={k}"] = {**{kind: acc[kind] / max(1, n) for kind in KINDS},
                         "pe_first_max": pe_first / max(1, n), "recency": recency / max(1, n),
                         "uniform_expected": uniform / max(1, n), "n": n}
    return out


def run_minigrid(root):
    runs = []
    for s in range(s3g.N_SEEDS):
        r = attach(minigrid.run_session(s, s3g.I1_SPANS))
        check(r, root / "study3_minigrid/trajectories" / f"I1_s{s}.jsonl")
        runs.append(r)
    CURRENT[0] = "minigrid/I1"
    return {"I1": study3_events(runs, s3g.WARMUP)}


def run_crafter(root):
    out = {}
    for name, spans in (("clean", ()), ("injected", s3c.SPANS)):
        runs = []
        for s in range(s3c.N_SEEDS):
            r = attach(cr.run_session(s, spans))
            check(r, root / "study3_crafter/trajectories" / f"{name}_s{s}.jsonl")
            runs.append(r)
        CURRENT[0] = f"crafter/{name}"
        out[name] = study3_events(runs, s3c.WARMUP)
    return out


def run_metaworld(root):
    seeds = mw.qualify(range(s3m.N_SEEDS))
    SNAP.clear()
    clean, i1 = [], []
    for seed, sign in sorted(seeds.items()):
        c, _ = mw.run_session(seed, sign)
        c = attach(c)
        check(c, root / "study3_metaworld/trajectories" / f"C0_s{seed}.jsonl")
        r1, _ = mw.run_session(seed, sign, mw.I1_SPANS, "orbit")
        r1 = attach(r1)
        check(r1, root / "study3_metaworld/trajectories" / f"I1_s{seed}.jsonl")
        clean.append(c)
        i1.append(r1)
    CURRENT[0] = "metaworld/clean"
    a = study3_events(clean, s3m.WARMUP)
    CURRENT[0] = "metaworld/I1"
    return {"clean": a, "I1": study3_events(i1, s3m.WARMUP)}


def run_multiwoz(root):
    embeddings = load_embeddings("multiwoz")
    data = load_json("multiwoz", "sessions.json")
    schema = data["schema"]
    acc = {kind: 0.0 for kind in KINDS}
    pe_first = recency = n = 0
    for s in data["sessions"]:
        turns = [{"question": qa["question"], "answer": qa["answer"], "knowledge_values": qa["knowledge_scores"],
                  "target_dimension": multiwoz.target_of(qa["question"], qa["belief_delta"])} for qa in s["qa_pairs"]]
        records = attach(dialogue.run(turns, schema, embeddings, {d: 1.0 for d in schema}))
        check(records, root / "study2_multiwoz/trajectories" / f"{s['dialogue_id'].removesuffix('.json')}.jsonl")
        qa = s["qa_pairs"]
        for t in range(len(qa) - 1):
            nxt = {d for d, v in qa[t + 1]["belief_delta"].items() if v > 0}
            if not nxt:
                continue
            recent = next((max(qa[u]["belief_delta"].items(), key=lambda kv: kv[1])[0] for u in range(t, -1, -1)
                           if any(v > 0 for v in qa[u]["belief_delta"].values())), None)
            n += 1
            for kind in KINDS:
                acc[kind] += credit(scores(records[t], kind), nxt)
            pe_first += first_max(records[t]["pe"], nxt)
            tie_stat("multiwoz", records[t]["pe"], nxt)
            recency += recent in nxt
    return {"k=1": {**{kind: acc[kind] / n for kind in KINDS}, "pe_first_max": pe_first / n,
                    "recency": recency / n, "n": n}}


def run_maptask(root, k=5):
    embeddings = load_embeddings("maptask")
    sessions = load_json("maptask", "annotations.json")["sessions"]
    acc = {kind: 0.0 for kind in KINDS}
    pe_first = recency = n = 0
    for s in sessions:
        records = attach(dialogue.run(maptask.to_turns(s), s["shared_landmarks"], embeddings))
        check(records, root / "study2_maptask/trajectories" / f"{s['dialogue_id']}.jsonl")
        qa = s["qa_pairs"]
        for t in range(len(qa) - 1):
            mentioned = {lm for tt in range(t + 1, min(len(qa), t + 1 + k))
                         for lm, v in qa[tt]["knowledge_scores"].items() if v > 0.0}
            if not mentioned:
                continue
            recent, best = None, 0.0
            for lm, v in qa[t]["knowledge_scores"].items():
                if v > best:
                    recent, best = lm, v
            n += 1
            for kind in KINDS:
                acc[kind] += credit(scores(records[t], kind), mentioned)
            pe_first += first_max(records[t]["pe"], mentioned)
            tie_stat("maptask", records[t]["pe"], mentioned)
            recency += recent is not None and recent in mentioned
    return {f"k={k}": {**{kind: acc[kind] / n for kind in KINDS}, "pe_first_max": pe_first / n,
                       "recency": recency / n, "n": n}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs")
    args = p.parse_args()
    root = Path(args.outputs)
    result = {"multiwoz": run_multiwoz(root), "maptask": run_maptask(root), "minigrid": run_minigrid(root),
              "crafter": run_crafter(root), "metaworld": run_metaworld(root)}
    out = root / "v21"
    out.mkdir(parents=True, exist_ok=True)
    result["pe_ties"] = TIES
    (out / "progress.json").write_text(json.dumps(result, indent=1))
    for key, t in TIES.items():
        if t["tied"]:
            print(f"ties {key:22s} {t['tied']:4d}/{t['events']:4d} events tied, mean size {t['tie_size']/t['tied']:.1f}, "
                  f"first-max hit {t['tied_first_hit']/t['tied']:.3f} vs expected {t['tied_expected_hit']/t['tied']:.3f}")
    for study, conds in result.items():
        if study == "pe_ties":
            continue
        if any(c.startswith("k=") for c in conds):
            conds = {"-": conds}
        for cond, hs in conds.items():
            for h, v in hs.items():
                print(f"{study:9s} {cond:9s} {h:4s} n={v['n']:4d}  PE {v['pe']:.3f} (first-max {v['pe_first_max']:.3f})"
                      f"  yield {v['yield']:.3f}  residual {v['residual']:.3f}  recency {v['recency']:.3f}")


if __name__ == "__main__":
    main()
