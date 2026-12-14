# Acquisition-State Telemetry

Code and data for *Task-Referenced Representation and Measurement of Information Acquisition* (release v2.1).
Release v2.0 reproduces the earlier version, *Model-Free Runtime Measurement of Task-Relevant Information*,
and every v2.0 result is unchanged in v2.1.

Acquisition-State Telemetry (AST) represents how a process acquires the information its task requires, with the
declared task requirements as the reference. A semantic binding maps each piece of evidence to resolution scores
over the declared requirements, and, where a measurement needs them, to an evidence representation and an
attribution. A causal state accumulates the attained resolution of each requirement. Measurement functions read
two channels from that state: **progress**, a prospective assessment of later acquisition for each requirement,
and **friction**, activity in relation to persistent non-advancement. The reference implementations are the
Bayesian progress estimator PE^B and the gain-gated stalling index SI^⊥. One monitor configuration is applied, unchanged, to dialogue,
grid exploration, capability unlocking, robotic manipulation, Bayesian intent inference and closed-loop
reinforcement learning.

```python
from asttel.monitor import Monitor

monitor = Monitor(schema=["location", "time", "description"])
progress, friction, gains = monitor.step(embedding, scores={"location": 0.4}, target="location")
```

## Install

Python 3.10 or later. All computation runs on CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Reproduce

```bash
./reproduce.sh                  # every result: Studies 1-3, component analysis, Study 4 from the saved policies,
                                # simpler detectors, saturation, no-gain stopping rule and v2.1 (~22 min)
./reproduce.sh revision         # only the analyses of Appendices E.1-E.2, F.4 and I.4 (docs/protocol.md, ~9 min)
./reproduce.sh v21              # v2.1 analyses and Figs. 1-5 of the formulation paper (after studies, ~4 min)
JOBS=16 ./reproduce.sh rl-train # Study 4 retrained from scratch (~1-2 h on 16 cores)
```

[docs/reproduction.md](docs/reproduction.md) maps every figure, table and appendix to its script, and
[docs/protocol_v21.md](docs/protocol_v21.md) gives the v2.1 analysis protocol.

Every target ends by drawing the figures and comparing every result with `reference/`. The stored sentence
embeddings and language-model scores in `data/` mean that no language model is needed.
[docs/reproduction.md](docs/reproduction.md) maps every figure and table of the paper to its script and output and
records the release check. [docs/protocol.md](docs/protocol.md) is the protocol of the supplementary analyses.

**Study 4 retraining.** PPO training is seeded and single-threaded, so it is deterministic on a given machine
and independent of `JOBS` and of the package versions tested. It is not bit-identical across processors,
because small floating-point differences grow during training. The 300 policies behind Table 1 are therefore
shipped in `checkpoints/study4/`, and `./reproduce.sh` evaluates them exactly. A retrain on other hardware gives
policies with the same ranking and every published value inside the bootstrap intervals; see
docs/reproduction.md.

## Repository

```
asttel/                 monitor, frozen parameters, metrics and bindings
  params.py             frozen configuration and decision thresholds
  monitor.py            progress and friction channels
  dialogue.py           dialogue session runner and session metrics
  events.py             stall-detection and next-gain prediction metrics
  bindings/             MiniGrid, Crafter, MetaWorld and BOIR bindings
  rl/                   interview environment, the five policy variants, rollouts
experiments/            one script per study, the component analysis, figures and the reference check
tools/                  regeneration of embeddings and LLM scores (needs a local Ollama server)
data/                   inputs, with their own README, licences and checksums
checkpoints/study4/     the 300 trained policies of Study 4 and the calibrated cost weight
reference/              reference outputs of every study and supplementary analysis
docs/                   reproduction record and the protocol of the supplementary analyses
tests/                  unit tests
```

Scripts read from `data/` (or from the directory named by `AST_DATA`) and write to `AST_OUTPUT` (default
`outputs/`).

## Regenerating model outputs

With a local Ollama server:

```bash
pip install -e ".[tools]"
python tools/embed.py sar maptask multiwoz annomi
python tools/score_sar.py
```

## Licence

Code: MIT. Data: see `data/README.md`.
