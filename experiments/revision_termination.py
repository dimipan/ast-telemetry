"""Protocol C: friction-independent termination (docs/protocol.md, committed as bcaf495).

The 300 saved Study 4 policies are evaluated, without training, in the published interview environment run as
condition "A" (no friction stop), with one added truncation rule: the episode stops at the first exchange where
three consecutive exchanges had aggregate realised gain below 0.01. Budget (50 exchanges), completion definition,
evaluation seeds and the bootstrap procedure are those of the published evaluation. Results are reported separately
for policies trained under Condition A and under Condition B.

This rule does not use friction, but it shares the resolution map with AST and is related to the Coupled-Blind
objective (which penalises exchanges without realised gain). Results are read as transfer of learned behaviour across
supervisory criteria.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from asttel.data import load_embeddings, load_json, output_dir, write_json
from asttel.rl.env import LEGACY_NAMES, VARIANTS, InterviewEnv
from asttel.rl.evaluate import bootstrap_ci, rollout

CORPORA = ["hiker", "child", "elderly"]
METRICS = ["categories_resolved", "total_knowledge", "full_resolution", "mean_si", "stall_burden", "turns",
           "truncated"]
PATTERN = re.compile(r"^ppo_(?:bayesian_)?(?P<variant>.+)_cond(?P<condition>[AB])_seed(?P<seed>\d+)_(?P<corpus>[a-z]+)\.zip$")
K, EPS = 3, 0.01
ROOT = Path(__file__).resolve().parent.parent


class NoGainTermination(InterviewEnv):
    def __init__(self, corpus, embeddings, variant):
        super().__init__(corpus, embeddings, variant, condition="A")

    def reset(self, seed=None, options=None):
        self.no_gain_run = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        g = sum(max(0.0, x) for x in info["knowledge_gain"].values())
        self.no_gain_run = self.no_gain_run + 1 if g < EPS else 0
        if self.no_gain_run >= K and not terminated:
            truncated = True
        return obs, reward, terminated, truncated, info


def main():
    out = output_dir("revision")
    embeddings = load_embeddings("sar")
    corpora = {c: load_json("sar", f"{c}.json") for c in CORPORA}
    rows = []
    for path in sorted((ROOT / "checkpoints" / "study4").glob("*.zip")):
        m = PATTERN.match(path.name)
        if not m:
            continue
        variant = LEGACY_NAMES.get(m["variant"], m["variant"])
        seed, corpus, trained = int(m["seed"]), m["corpus"], m["condition"]
        model = PPO.load(path, device="cpu")
        env = NoGainTermination(corpora[corpus], embeddings, variant)
        eval_seed = 10000 + seed * 100_000 + CORPORA.index(corpus) * 1_000
        alt = rollout(model, env, eval_seed)
        own = rollout(model, InterviewEnv(corpora[corpus], embeddings, variant, condition=trained), eval_seed)
        rows.append({"trained": trained, "variant": variant, "seed": seed, "corpus": corpus, **alt,
                     "own_condition": {k: own[k] for k in ("full_resolution", "turns", "categories_resolved")}})
    seed_means = defaultdict(list)
    for r in rows:
        seed_means[(r["trained"], r["variant"], r["seed"])].append(r)
    published = json.loads((ROOT / "reference" / "study4.json").read_text())
    table = {}
    for trained in ("A", "B"):
        for variant in VARIANTS:
            seeds = sorted(s for c, v, s in seed_means if c == trained and v == variant)
            table[f"trained {trained}/{variant}"] = {
                "no_gain_termination": {metric: dict(zip(("mean", "ci_low", "ci_high"), bootstrap_ci(
                    [np.mean([r[metric] for r in seed_means[(trained, variant, s)]]) for s in seeds])))
                    for metric in METRICS},
                "published_same_training_condition": published[f"{trained}/{variant}"],
            }
    paired = {}
    for trained in ("A", "B"):
        for variant in VARIANTS:
            sel = [r for r in rows if r["trained"] == trained and r["variant"] == variant]
            paired[f"trained {trained}/{variant}"] = {
                "complete_both": int(sum(r["full_resolution"] and r["own_condition"]["full_resolution"] for r in sel)),
                "complete_own_only": int(sum(r["own_condition"]["full_resolution"] and not r["full_resolution"] for r in sel)),
                "complete_no_gain_only": int(sum(r["full_resolution"] and not r["own_condition"]["full_resolution"] for r in sel)),
                "complete_both_same_turn": int(sum(r["full_resolution"] and r["own_condition"]["full_resolution"]
                                               and r["turns"] == r["own_condition"]["turns"] for r in sel)),
                "n": len(sel)}
    write_json(out / "termination.json", {"rule": f"truncate after {K} consecutive exchanges with aggregate gain < {EPS}",
                                          "n_policies": len(rows), "table": table,
                                          "paired_with_own_termination_condition": paired})
    for key, row in table.items():
        n = row["no_gain_termination"]
        p = row["published_same_training_condition"]
        print(f"{key:26s} cats {n['categories_resolved']['mean']:.2f} [{n['categories_resolved']['ci_low']:.2f},"
              f"{n['categories_resolved']['ci_high']:.2f}]  full {n['full_resolution']['mean']:.2f} "
              f"[{n['full_resolution']['ci_low']:.2f},{n['full_resolution']['ci_high']:.2f}]  turns "
              f"{n['turns']['mean']:.1f}   | published cats {p['categories_resolved']['mean']:.2f} "
              f"full {p['full_resolution']['mean']:.2f}")


if __name__ == "__main__":
    main()
