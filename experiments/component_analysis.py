"""Component analysis of the friction index (Appendix E, Tables E.1 and E.2).

Friction does not feed back into the acquisition state, the progress channel or any binding, so each lesion is
an alternative friction readout of the same frozen causal state. One pass over the evaluation trajectories
computes, at every exchange, the full readout and three lesioned readouts:

    no_gate     removes the gain gate,             D = 1
    no_volume   removes unresolved-volume weighting, 1 - upsilon_i(t) = 1
    nearest     replaces subspace recurrence by recurrence to the closest single historical representation,
                mu_pair = 1 - (1 - max_r' (r . r')^2)^(1/2)

The full readout is checked against the monitor's own friction at every exchange. The paired metrics
(Table E.2) are then computed with the unchanged event metrics of Studies 1 and 3.

Pending: the prespecified exposure cells of the gain-gate criterion (Table E.1, "10.8 to 44.9 points in all
seven eligible cells" and footnote b) need the eligibility rule of the original protocol.
"""
import json

import numpy as np

import asttel.monitor as M
from asttel import dialogue, events
from asttel.bindings import crafter as cr
from asttel.bindings import metaworld as mw
from asttel.bindings import minigrid
from asttel.data import load_embeddings, load_json, output_dir, write_json

READOUTS = ("full", "no_gate", "no_volume", "nearest")
SAR_REGIMES = {"S1_efficient": "S1", "S2_agent": "S2", "S3_interviewee": "S3"}
_monitors = []


def _readouts(self, r, gain):
    th = self.theta
    out = dict.fromkeys(READOUTS, 0.0)
    if np.linalg.norm(r) < th.eps_g:
        return out
    gate = max(th.d_min, 1.0 - th.lam * gain)
    num = dict.fromkeys(READOUTS, 0.0)
    den = dict.fromkeys(READOUTS, 0.0)
    for d in self.schema:
        if not self.history[d]:
            continue
        mu = 1.0 - M.residual(np.column_stack(self.history[d]), r, th.eps_g)
        closest = max(float(r @ h) ** 2 for h in self.history[d])
        mu_pair = 1.0 - (1.0 - min(1.0, closest)) ** 0.5
        vol = 1.0 - self.upsilon[d]
        for name, m, g, v in (("full", mu, gate, vol), ("no_gate", mu, 1.0, vol),
                              ("no_volume", mu, gate, 1.0), ("nearest", mu_pair, gate, vol)):
            num[name] += m * m * g * v
            den[name] += m
    for name in READOUTS:
        if den[name] >= th.eps_g:
            out[name] = float(max(0.0, min(1.0, num[name] / (den[name] + th.eps_g))))
    return out


_original_init, _original_step = M.Monitor.__init__, M.Monitor.step


def _init(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    self.readouts = []
    _monitors.append(self)


def _friction(self, r, gain):
    self._last = _readouts(self, r, gain)
    return self._last["full"]


def _step(self, embedding, scores, target):
    self._last = dict.fromkeys(READOUTS, 0.0)
    result = _original_step(self, embedding, scores, target)
    self.readouts.append(self._last)
    return result


M.Monitor.__init__, M.Monitor.friction, M.Monitor.step = _init, _friction, _step


def traced(fn, *args, **kwargs):
    """Run one session and attach the four readouts to its records."""
    start = len(_monitors)
    out = fn(*args, **kwargs)
    records = out[0] if isinstance(out, tuple) else out
    (monitor,) = _monitors[start:]
    assert len(monitor.readouts) == len(records)
    for rec, ro in zip(records, monitor.readouts):
        assert abs(rec["si"] - ro["full"]) < 1e-12, "full readout differs from the monitor"
        rec["readouts"] = ro
    return out


def relabel(runs, name):
    return [[{**r, "si": r["readouts"][name]} for r in records] for records in runs]


def conditions():
    cells = {
        "MiniGrid I1": ([traced(minigrid.run_session, s, ((8, 20), (40, 50))) for s in range(20)], 5, False),
        "MiniGrid I2": ([traced(minigrid.run_session, s, ((55, 67),)) for s in range(20)], 5, False),
        "Crafter injected": ([traced(cr.run_session, s, ((3, 6), (8, 11))) for s in range(100)], 2, True),
    }
    i1, i2 = [], []
    for seed, sign in sorted(mw.qualify(range(20)).items()):
        clean, _ = mw.run_session(seed, sign)
        i1.append(traced(mw.run_session, seed, sign, mw.I1_SPANS, "orbit")[0])
        t_success = next((r["t"] for r in clean if r["engine_success"]), None)
        if t_success is None or t_success + mw.I2_MARGIN + mw.I2_WIDTH > mw.MAX_EXCHANGES:
            continue
        a = t_success + mw.I2_MARGIN
        i2.append(traced(mw.run_session, seed, sign, ((a, a + mw.I2_WIDTH),), "loiter")[0])
    cells["MetaWorld I1"] = (i1, 5, False)
    cells["MetaWorld I2"] = (i2, 5, False)
    return cells


def sar_sessions():
    embeddings = load_embeddings("sar")
    sessions = []
    for corpus in ["hiker", "elderly", "child"]:
        c = load_json("sar", f"{corpus}.json")
        for scenario, regime in SAR_REGIMES.items():
            turns = [dict(t) for t in c["scenarios"][scenario]]
            records = traced(dialogue.run, turns, c["dimensions"], embeddings, c["importance"], c["dependencies"])
            sessions.append((regime, records, c["dimensions"]))
    return sessions


def sar_table(sessions, name):
    burden = {}
    for regime, records, schema in sessions:
        relabelled = [{**r, "si": r["readouts"][name]} for r in records]
        burden.setdefault(regime, []).append(dialogue.summary(relabelled, schema)["stall_burden"])
    table = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in burden.items()}
    table["G_SAR"] = (table["S2"]["mean"] + table["S3"]["mean"]) / 2 - table["S1"]["mean"]
    return table


def main():
    out = output_dir("component_analysis")
    cells, sessions = conditions(), sar_sessions()
    keys = ("auc", "precision", "recall", "span_coverage")
    result = {}
    for name in READOUTS:
        row = {}
        for cell, (runs, warmup, close) in cells.items():
            m = events.si_metrics(relabel(runs, name), warmup, close_open_spans=close)
            row[cell] = {k: m[k] for k in keys}
        row["SAR expert"] = sar_table(sessions, name)
        result[name] = row
    result["gain_gate_exposure_cells"] = "not reported: the eligibility rule of the original protocol is unavailable, and the claim is removed from the paper (VERIFICATION.md, 2026-12-13)"
    write_json(out / "summary.json", result)
    for name in READOUTS:
        for cell, m in result[name].items():
            if cell == "SAR expert":
                print(f"{name:10s} {cell:17s} " + "  ".join(
                    f"{r} {m[r]['mean']:.2f}±{m[r]['sd']:.2f}" for r in ("S1", "S2", "S3")) + f"  G {m['G_SAR']:.2f}")
            else:
                print(f"{name:10s} {cell:17s} " + "  ".join(f"{k} {m[k]:.3f}" for k in keys))


if __name__ == "__main__":
    main()
