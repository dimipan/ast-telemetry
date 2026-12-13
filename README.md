# Acquisition-State Telemetry

Code and data for *Model-Free Runtime Measurement of Task-Relevant Information*.

Acquisition-State Telemetry (AST) measures, at every exchange, how an autonomous system is acquiring the
information its task requires. A task binding maps each observation to resolution scores over a declared task
schema and to a unit-norm evidence embedding. A frozen monitor turns this stream into two telemetry channels:
**progress**, the residual acquisition value of each task coordinate, and **friction**, recurrent evidence that
yields no gain while the task remains unresolved. One monitor configuration is applied, unchanged, to dialogue,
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
                                # simpler detectors, saturation and no-gain stopping rule (~18 min on one core)
./reproduce.sh revision         # only the analyses of Appendices E.1-E.2, F.4 and I.4 (docs/protocol.md, ~9 min)
JOBS=16 ./reproduce.sh rl-train # Study 4 retrained from scratch (~1-2 h on 16 cores)
```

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
