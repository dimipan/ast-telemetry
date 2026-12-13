"""Shared instrumentation for the revision analyses (PROTOCOL_REVISION.md, A and B).

The published monitor is not modified. Its friction method is wrapped so that, at every exchange, the published
readout is recorded together with readouts computed from the same causal state:

    full        published SI (asserted equal, at every exchange, to the unpatched Monitor.friction called separately
                on the same state; until 2026-12-13 the assertion compared the readout with itself, see VERIFICATION.md)
    no_gate     D = 1                                  (Appendix E, La)
    no_volume   1 - upsilon_i = 1                      (Appendix E, Lb)
    nearest     nearest-vector recurrence              (Appendix E, Lc)
    R           nearest-vector recurrence, D = 1 and 1 - upsilon_i = 1   (protocol A, recurrence only)

and, for protocol B, the numerical rank of every non-empty requirement history, computed with the tolerance of the
solver the monitor uses (numpy lstsq with rcond=None: max(n, m) * machine eps * largest singular value, the default
of numpy.linalg.matrix_rank).
"""
import numpy as np

import asttel.monitor as M
from asttel import dialogue
from asttel.bindings import crafter as cr
from asttel.bindings import metaworld as mw
from asttel.bindings import minigrid
from asttel.data import load_embeddings, load_json

READOUTS = ("full", "no_gate", "no_volume", "nearest", "R")
SAR_REGIMES = {"S1_efficient": "S1", "S2_agent": "S2", "S3_interviewee": "S3"}
WITH_RANKS = {"on": False}
_monitors = []


def _readouts(self, r, gain):
    th = self.theta
    out = dict.fromkeys(READOUTS, 0.0)
    ranks = {}
    if np.linalg.norm(r) < th.eps_g:
        return out, ranks
    gate = max(th.d_min, 1.0 - th.lam * gain)
    num = dict.fromkeys(READOUTS, 0.0)
    den = dict.fromkeys(READOUTS, 0.0)
    for d in self.schema:
        if not self.history[d]:
            continue
        V = np.column_stack(self.history[d])
        if WITH_RANKS["on"]:
            ranks[d] = int(np.linalg.matrix_rank(V))
        mu = 1.0 - M.residual(V, r, th.eps_g)
        closest = max(float(r @ h) ** 2 for h in self.history[d])
        mu_pair = 1.0 - (1.0 - min(1.0, closest)) ** 0.5
        vol = 1.0 - self.upsilon[d]
        for name, m, g, v in (("full", mu, gate, vol), ("no_gate", mu, 1.0, vol), ("no_volume", mu, gate, 1.0),
                              ("nearest", mu_pair, gate, vol), ("R", mu_pair, 1.0, 1.0)):
            num[name] += m * m * g * v
            den[name] += m
    for name in READOUTS:
        if den[name] >= th.eps_g:
            out[name] = float(max(0.0, min(1.0, num[name] / (den[name] + th.eps_g))))
    return out, ranks


_original_init, _original_step, _original_friction = M.Monitor.__init__, M.Monitor.step, M.Monitor.friction


def _init(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    self.trace = []
    _monitors.append(self)


def _friction(self, r, gain):
    self._last, self._ranks = _readouts(self, r, gain)
    self._dim = int(np.asarray(r).shape[0])
    reference = _original_friction(self, r, gain)
    assert abs(self._last["full"] - reference) < 1e-12, "full readout differs from the original Monitor.friction"
    return self._last["full"]


def _step(self, embedding, scores, target):
    self._last, self._ranks, self._dim = dict.fromkeys(READOUTS, 0.0), {}, None
    result = _original_step(self, embedding, scores, target)
    self.trace.append({"readouts": self._last, "ranks": self._ranks, "dim": self._dim})
    return result


M.Monitor.__init__, M.Monitor.friction, M.Monitor.step = _init, _friction, _step


def traced(fn, *args, **kwargs):
    """Run one session and attach readouts, ranks and aggregate gain to its records."""
    start = len(_monitors)
    out = fn(*args, **kwargs)
    records = out[0] if isinstance(out, tuple) else out
    (monitor,) = _monitors[start:]
    assert len(monitor.trace) == len(records)
    prev = {d: 0.0 for d in monitor.schema}
    for rec, tr in zip(records, monitor.trace):
        assert abs(rec["si"] - tr["readouts"]["full"]) < 1e-12, "full readout differs from the monitor"
        rec.update(tr)
        rec["g"] = sum(max(0.0, rec["upsilon"][d] - prev[d]) for d in monitor.schema)
        prev = dict(rec["upsilon"])
    return out


def no_gain_counters(records, schema, eps=0.01, complete=0.80):
    """Consecutive exchanges with aggregate gain below eps: ungated, mission-gated and locally gated."""
    L = 0
    for rec in records:
        L = L + 1 if rec["g"] < eps else 0
        mission_done = all(rec["upsilon"][d] >= complete for d in schema)
        local_done = rec["target"] in rec["upsilon"] and rec["upsilon"][rec["target"]] >= complete
        rec["scores"] = {**{k: v for k, v in rec["readouts"].items()},
                         "N": float(L), "N_glob": 0.0 if mission_done else float(L),
                         "N_loc": 0.0 if local_done else float(L)}


def study3_conditions(include_clean=False):
    """Published Study 3 conditions: name -> (runs, warm-up, close_open_spans, schema)."""
    cells = {
        "MiniGrid I1": ([traced(minigrid.run_session, s, ((8, 20), (40, 50))) for s in range(20)], 5, False,
                        minigrid.SCHEMA),
        "MiniGrid I2": ([traced(minigrid.run_session, s, ((55, 67),)) for s in range(20)], 5, False, minigrid.SCHEMA),
    }
    if include_clean:
        cells["Crafter clean"] = ([traced(cr.run_session, s) for s in range(100)], 2, True, cr.SCHEMA)
    cells["Crafter injected"] = ([traced(cr.run_session, s, ((3, 6), (8, 11))) for s in range(100)], 2, True,
                                 cr.SCHEMA)
    c0, i1, i2 = [], [], []
    for seed, sign in sorted(mw.qualify(range(20)).items()):
        clean = traced(mw.run_session, seed, sign)[0] if include_clean else mw.run_session(seed, sign)[0]
        c0.append(clean)
        i1.append(traced(mw.run_session, seed, sign, mw.I1_SPANS, "orbit")[0])
        t_success = next((r["t"] for r in clean if r["engine_success"]), None)
        if t_success is None or t_success + mw.I2_MARGIN + mw.I2_WIDTH > mw.MAX_EXCHANGES:
            continue
        a = t_success + mw.I2_MARGIN
        i2.append(traced(mw.run_session, seed, sign, ((a, a + mw.I2_WIDTH),), "loiter")[0])
    if include_clean:
        cells["MetaWorld C0"] = (c0, 5, False, mw.SCHEMA)
    cells["MetaWorld I1"] = (i1, 5, False, mw.SCHEMA)
    cells["MetaWorld I2"] = (i2, 5, False, mw.SCHEMA)
    return cells


def sar_sessions():
    """SAR expert-scored regimes: list of (corpus, regime, records, schema)."""
    embeddings = load_embeddings("sar")
    sessions = []
    for corpus in ["hiker", "elderly", "child"]:
        c = load_json("sar", f"{corpus}.json")
        for scenario, regime in SAR_REGIMES.items():
            turns = [dict(t) for t in c["scenarios"][scenario]]
            records = traced(dialogue.run, turns, c["dimensions"], embeddings, c["importance"], c["dependencies"])
            sessions.append((corpus, regime, records, c["dimensions"]))
    return sessions


def auc(pos, neg):
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.concatenate([pos, neg])
    ranks = np.empty(len(order))
    sorter = np.argsort(order, kind="mergesort")
    sorted_vals = order[sorter]
    # average ranks for ties
    i = 0
    while i < len(sorted_vals):
        j = i
        while j + 1 < len(sorted_vals) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[sorter[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def event_metrics(runs, key, threshold, warmup, close_open_spans=False):
    """The published asttel.events.si_metrics, with score `key` and alarm `score > threshold`."""
    pos, neg, delays = [], [], []
    tp = fp = fn = 0
    for records in runs:
        in_span, fired, start = False, None, None
        for r in records:
            if r["t"] <= warmup:
                continue
            s = r["scores"][key]
            label, pred = r["stall_gt"], s > threshold
            (pos if label else neg).append(s)
            tp += label and pred
            fn += label and not pred
            fp += (not label) and pred
            if label and not in_span:
                in_span, start, fired = True, r["t"], None
            if label and pred and fired is None:
                fired = r["t"]
            if not label and in_span:
                in_span = False
                delays.append(fired - start if fired is not None else np.inf)
        if close_open_spans and in_span:
            delays.append(fired - start if fired is not None else np.inf)
    detected = [d for d in delays if np.isfinite(d)]
    return {
        "auc": auc(pos, neg),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "span_coverage": len(detected) / max(1, len(delays)),
        "negative_alarm_rate": float(np.mean(np.asarray(neg) > threshold)) if neg else None,
        "n_event": len(pos),
        "n_clean": len(neg),
    }


def negatives(runs, key, warmup):
    return np.array([r["scores"][key] for records in runs for r in records
                     if r["t"] > warmup and not r["stall_gt"]], dtype=float)


def matched_threshold(values, target_rate):
    """Smallest threshold whose alarm rate (score > threshold) on `values` does not exceed `target_rate`."""
    for tau in np.unique(values):
        if np.mean(values > tau) <= target_rate + 1e-12:
            return float(tau)
    return float(values.max()) if len(values) else 0.0
