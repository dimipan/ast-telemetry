"""Figures of the formulation paper (release v2.1), drawn from released trajectories and analysis outputs only.

fig_acquisition   complementary acquisition phenomena (fixed selection rule, see ACQUISITION)
fig_semantic      the same SAR dialogues under expert and ensemble resolution maps
fig_measurement   progress and friction readouts computed from the same acquisition states

Usage: python experiments/figures_v21.py --outputs $AST_OUTPUT
Requires the outputs of `./reproduce.sh studies` and `./reproduce.sh v21`, and reference/ for the friction readouts."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from asttel import trajectory
from asttel.params import UPSILON_COMPLETE

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["FreeSans", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans", "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
CMAP = plt.get_cmap("Blues")
INK, GREY, ACCENT = "#222222", "#8c8c8c", "#d55e00"
LOOP_FILL = "#f6d2bc"
SCORER_STYLE = {"expert": dict(color="#222222", lw=1.3, ls="-"),
                "ensemble": dict(color="#0072b2", lw=1.3, ls=(0, (3.5, 1.5)))}
OKABE = {"pe": "#0072b2", "residual": "#009e73", "yield": "#e69f00", "uniform": "#7f7f7f", "recency": "#cc79a7"}

ACQUISITION = """Selection rule, fixed before drawing: SAR child corpus with expert scores, regimes S1 and S2;
MultiWOZ, the session of median length (lower median, ties by file name); MiniGrid, seed 0 of condition I1,
the condition whose loops are scheduled during exploration, with the labelled loop exchanges (stall_gt) marked;
MetaWorld, seed 0 of the scripted controller (C0)."""


def median_length(folder):
    files = sorted(Path(folder).glob("*.jsonl"))
    lengths = {f: len(trajectory.read(f)[1]) for f in files}
    target = sorted(lengths.values())[(len(files) - 1) // 2]
    return next(f for f in files if lengths[f] == target)


def matrix(header, records):
    schema = header["schema"]
    t = np.array([r["t"] for r in records])
    U = np.array([[r["upsilon"][d] for r in records] for d in schema])
    gain = np.clip(np.diff(np.concatenate([np.zeros((len(schema), 1)), U], axis=1), axis=1), 0, None).sum(0)
    return schema, t, U, gain


def heat(ax, schema, t, U, labels=None, fontsize=6):
    extent = (t[0] - 0.5, t[-1] + 0.5, len(schema) - 0.5, -0.5)
    im = ax.imshow(U, aspect="auto", cmap=CMAP, vmin=0, vmax=1, extent=extent, interpolation="nearest")
    ax.set_yticks(range(len(schema)))
    ax.set_yticklabels(labels or [d.replace("_", " ") for d in schema], fontsize=fontsize)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelbottom=False, length=2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    for k in range(1, len(schema)):
        ax.axhline(k - 0.5, color="white", lw=0.8)
    return im


def gainbar(ax, t, gain, xlim):
    ax.bar(t, gain, width=0.8, color=INK, lw=0)
    ax.set_xlim(*xlim)
    top = max(1, int(np.ceil(gain.max() - 1e-9)))
    ax.set_ylim(0, top * 1.08)
    ax.set_yticks([0, top])
    ax.set_ylabel(r"$\Sigma_i\Delta\upsilon_i$", labelpad=1)
    ax.set_xlabel("exchange $t$", labelpad=1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.tick_params(length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def label(ax, letter, title):
    ax.set_title(title, loc="left", fontsize=7, pad=3)
    ax.text(-0.01, 1.02, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def colourbar(fig, im, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.2, 0.4, 0.6, UPSILON_COMPLETE, 1.0])
    cb.ax.axvline(UPSILON_COMPLETE, color=ACCENT, lw=0.9)
    cb.ax.tick_params(labelsize=6, length=2)
    cb.set_label(r"attained resolution $\upsilon_i(t)$, binding-specific scale; orange mark: completion threshold 0.80", fontsize=6, labelpad=2)


def save(fig, path, meta):
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=300)
    plt.close(fig)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {path.with_suffix('.pdf')}")


def acquisition(root, path):
    sar = root / "study1_sar_expert" / "trajectories"
    files = {"S1": sar / "child_S1.jsonl", "S2": sar / "child_S2.jsonl",
             "mwoz": median_length(root / "study2_multiwoz" / "trajectories"),
             "grid": root / "study3_minigrid" / "trajectories" / "I1_s0.jsonl",
             "mw": root / "study3_metaworld" / "trajectories" / "C0_s0.jsonl"}
    fig = plt.figure(figsize=(6.3, 4.3))
    top = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.62], wspace=0.42, left=0.11, right=0.99, top=0.95, bottom=0.6)
    bot = GridSpec(1, 2, figure=fig, width_ratios=[1.5, 1], wspace=0.3, left=0.11, right=0.99, top=0.47, bottom=0.17)
    meta = {"rule": ACQUISITION, "panels": {}}
    slots = {"S1": top[0], "S2": top[1], "mwoz": top[2], "grid": bot[0], "mw": bot[1]}
    titles = {"S1": "SAR, systematic inquiry (S1)", "S2": "SAR, repetitive questioning (S2)",
              "mwoz": "MultiWOZ, {}", "grid": "MiniGrid, condition I1, seed 0",
              "mw": "MetaWorld, scripted controller, seed 0"}
    letters = {"S1": "a", "S2": "", "mwoz": "b", "grid": "c", "mw": "d"}
    im = None
    for key, f in files.items():
        header, records = trajectory.read(f)
        schema, t, U, gain = matrix(header, records)
        inner = slots[key].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.08)
        ax, axg = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        labels = None
        if key == "grid":
            labels = [d.replace("sector_", "sector ").replace("_", ",") for d in schema]
        im = heat(ax, schema, t, U, labels=labels if key != "S2" else [""] * len(schema))
        if key in ("S1", "S2"):  # action-derived attribution: the questioned category
            for j, r in enumerate(records):
                if r["target"] in schema:
                    ax.plot(t[j], schema.index(r["target"]), marker="o", ms=2.4, mfc="none", mec=ACCENT, mew=0.7)
        if key == "grid":
            loops = [r["t"] for r in records if r.get("stall_gt")]
            spans = []
            for x in loops:
                if spans and x == spans[-1][1] + 1:
                    spans[-1][1] = x
                else:
                    spans.append([x, x])
            for a, b in spans:
                axg.axvspan(a - 0.5, b + 0.5, fc=LOOP_FILL, ec="none", zorder=0)
                for axx in (ax, axg):
                    for edge in (a - 0.5, b + 0.5):
                        axx.axvline(edge, color=ACCENT, lw=1.0, ls=(0, (3, 1.5)))
            meta["minigrid_loop_spans"] = spans
        if key == "mw":
            succ = [r["t"] for r in records if r.get("engine_success")]
            if succ:
                for axx in (ax, axg):
                    axx.axvline(succ[0] - 0.5, color=ACCENT, lw=1.2)
        gainbar(axg, t, gain, (t[0] - 0.5, t[-1] + 0.5))
        title = titles[key].format(Path(f).stem)
        label(ax, letters[key], title)
        meta["panels"][key] = {"file": str(Path(f).relative_to(root)), "exchanges": len(records), "title": title}
    handles = [Line2D([], [], marker="o", ls="", ms=4, mfc="none", mec=ACCENT, mew=0.8, label="questioned category (a)"),
               Patch(fc=LOOP_FILL, ec=ACCENT, lw=1.0, ls=(0, (3, 1.5)), label="labelled loop exchanges (c)"),
               Line2D([], [], color=ACCENT, lw=1.2, label="first simulator success (d)"),
               Patch(fc=INK, ec="none", label=r"aggregate gain $\Sigma_i\Delta\upsilon_i(t)$, binding-specific")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.53, 0.0), ncol=1, frameon=False, fontsize=6.5)
    colourbar(fig, im, [0.11, 0.065, 0.38, 0.018])
    save(fig, path, meta)


def semantic(root, path):
    """The same SAR dialogues (child corpus, S1 and S2) under expert and ensemble resolution maps."""
    fig = plt.figure(figsize=(6.3, 3.9))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1, 1, 0.85], hspace=0.5, wspace=0.28,
                  left=0.1, right=0.985, top=0.93, bottom=0.2)
    meta = {"rule": "SAR child corpus, regimes S1 and S2, the dialogues of Fig. 3a", "panels": {}}
    im = None
    for row, regime in enumerate(("S1", "S2")):
        runs = {}
        for scorer in ("expert", "ensemble"):
            f = root / f"study1_sar_{scorer}" / "trajectories" / f"child_{regime}.jsonl"
            header, records = trajectory.read(f)
            runs[scorer] = (header, records)
            meta["panels"][f"{regime}/{scorer}"] = str(f.relative_to(root))
        (he, re_), (hn, rn) = runs["expert"], runs["ensemble"]
        assert he["schema"] == hn["schema"] and [r["t"] for r in re_] == [r["t"] for r in rn]
        assert [r["target"] for r in re_] == [r["target"] for r in rn]
        for col, scorer in enumerate(("expert", "ensemble")):
            header, records = runs[scorer]
            schema, t, U, _ = matrix(header, records)
            ax = fig.add_subplot(gs[row, col])
            im = heat(ax, schema, t, U, labels=None if col == 0 else [""] * len(schema))
            for j, r in enumerate(records):
                if r["target"] in schema:
                    ax.plot(t[j], schema.index(r["target"]), marker="o", ms=2.2, mfc="none", mec=ACCENT, mew=0.6)
            ax.tick_params(axis="x", labelbottom=True, labelsize=6)
            if row == 1:
                ax.set_xlabel("exchange $t$", labelpad=1)
            name = "expert scores" if scorer == "expert" else "language-model ensemble"
            label(ax, "abcdef"[row * 3 + col], f"{regime}, {name}")
        inner = gs[row, 2].subgridspec(2, 1, hspace=0.35)
        summaries = [(r"mean $\bar{\upsilon}(t)$", lambda U: U.mean(0)),
                     (r"share $\upsilon_i\geq0.80$", lambda U: (U >= UPSILON_COMPLETE).mean(0))]
        for k, (ylab, fn) in enumerate(summaries):
            axm = fig.add_subplot(inner[k])
            for scorer in ("expert", "ensemble"):
                header, records = runs[scorer]
                schema, t, U, _ = matrix(header, records)
                axm.step(t, fn(U), where="mid", **SCORER_STYLE[scorer])
                meta["panels"][f"{regime}/{scorer}/{'mean' if k == 0 else 'share_complete'}"] = [round(float(v), 4) for v in fn(U)]
            axm.set_ylim(-0.03, 1.05)
            axm.set_yticks([0, 0.5, 1])
            axm.set_xlim(t[0] - 0.5, t[-1] + 0.5)
            axm.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            axm.tick_params(labelsize=6, length=2, labelbottom=(k == 1))
            axm.set_ylabel(ylab, fontsize=6, labelpad=1)
            axm.grid(axis="y", color="0.9", lw=0.5)
            for s in ("top", "right"):
                axm.spines[s].set_visible(False)
            if k == 0:
                label(axm, "abcdef"[row * 3 + 2], f"{regime}, summary under both maps")
            if row == 1 and k == 1:
                axm.set_xlabel("exchange $t$", labelpad=1)
    handles = [Line2D([], [], **SCORER_STYLE["expert"], label="expert scores (c, f)"),
               Line2D([], [], **SCORER_STYLE["ensemble"], label="language-model ensemble (c, f)"),
               Line2D([], [], marker="o", ls="", ms=4, mfc="none", mec=ACCENT, mew=0.8, label="questioned category (heat maps)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.5, 0.0), ncol=1, frameon=False, fontsize=6.5)
    colourbar(fig, im, [0.1, 0.075, 0.3, 0.018])
    save(fig, path, meta)


def measurement(root, ref, path):
    """Progress and friction readouts of the same acquisition states. Values are read from released analysis
    outputs: v21/progress.json (progress, expected tie credit), reference/revision/detectors.json and
    reference/component_analysis.json (friction, primary operating points). Nothing is recomputed here."""
    P = json.loads((root / "v21" / "progress.json").read_text())
    mw = json.loads((ref / "study2_multiwoz.json").read_text())["result"]
    mt = json.loads((ref / "study2_maptask.json").read_text())["result"]
    rows = [("MultiWOZ, slot filled\nat next exchange", P["multiwoz"]["k=1"], mw["uniform"]),
            ("Map Task, landmark\nmentioned within 5", P["maptask"]["k=5"], mt["uniform"]),
            ("MiniGrid I1, gain\nwithin 5", P["minigrid"]["I1"]["k=5"], None),
            ("Crafter clean, gain\nwithin 5", P["crafter"]["clean"]["k=5"], None),
            ("MetaWorld clean, gain\nwithin 5", P["metaworld"]["clean"]["k=5"], None)]
    D = json.loads((ref / "revision" / "detectors.json").read_text())["study3"]
    C = json.loads((ref / "component_analysis.json").read_text())
    det = lambda name: (lambda cond, key: D[cond][name]["primary"][key])
    comp = lambda name: (lambda cond, key: C[name][cond][key])
    readouts = [(r"SI$^{\perp}$ (reference)", True, det("AST")),
                ("nearest-vector SI", True, comp("nearest")),
                ("no-gain counter, local mask", True, det("N_loc")),
                ("no-gain counter, global mask", True, det("N_glob")),
                (r"SI$^{\perp}$ without $1-\upsilon_i$", False, comp("no_volume")),
                ("recurrence only", False, det("R")),
                ("no-gain counter", False, det("N"))]
    fig = plt.figure(figsize=(6.3, 3.0))
    ax = fig.add_axes([0.165, 0.22, 0.29, 0.56])
    marks = [("pe", r"PE$^{\mathrm{B}}$ (reference)", "o"), ("residual", r"outstanding $1-\upsilon_i$", "s"),
             ("yield", "empirical yield", "^"), ("uniform", "uniform (analytical)", "|")]
    meta = {"progress": {}, "friction": {}}
    for y, (name, v, uni) in enumerate(rows):
        vals = {"pe": v["pe"], "residual": v["residual"], "yield": v["yield"],
                "uniform": uni if uni is not None else v["uniform_expected"]}
        meta["progress"][name.replace("\n", " ")] = vals
        ax.plot([min(vals.values()), max(vals.values())], [y, y], color="0.85", lw=0.8, zorder=0)
        for key, lab, m in marks:
            dy = {"pe": -0.2, "residual": 0.0, "yield": 0.2, "uniform": 0.0}[key]
            ax.scatter(vals[key], y + dy, marker=m, s=110 if m == "|" else 26, color=OKABE[key], zorder=2,
                       label=lab if y == 0 else None, linewidths=1.6 if m == "|" else 0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=6)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("conditional ranking accuracy\n(expected credit for ties)", labelpad=2)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=2, frameon=False, fontsize=6,
              handletextpad=0.3, columnspacing=0.8, borderaxespad=0)
    ax.text(-0.42, 1.2, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    panels = [("b", "loops before completion\n(ROC-AUC)", [("MiniGrid I1", "auc"), ("Crafter injected", "auc"), ("MetaWorld I1", "auc")], (0.35, 1.03)),
              ("c", "late or post-success\nloops (alarm rate)", [("MiniGrid I2", "recall"), ("MetaWorld I2", "recall")], (-0.04, 1.06))]
    shapes = {"MiniGrid I1": "o", "Crafter injected": "s", "MetaWorld I1": "^", "MiniGrid I2": "o", "MetaWorld I2": "^"}
    rects = [[0.655, 0.22, 0.155, 0.56], [0.845, 0.22, 0.135, 0.56]]
    for i, (letter, title, conds, xlim) in enumerate(panels):
        axf = fig.add_axes(rects[i])
        for y, (lab, uses, get) in enumerate(readouts):
            colour = OKABE["pe"] if uses else OKABE["yield"]
            for c_, (cond, key) in enumerate(conds):
                val = get(cond, key)
                dy = (c_ - (len(conds) - 1) / 2) * 0.24
                meta["friction"].setdefault(lab, {})[f"{cond} {key}"] = val
                axf.scatter(val, y + dy, marker=shapes[cond], s=24, facecolor=colour if "MiniGrid" in cond else "white",
                            edgecolor=colour, linewidths=0.9, zorder=2)
        axf.set_yticks(range(len(readouts)))
        axf.set_yticklabels([r[0] for r in readouts] if i == 0 else [], fontsize=6)
        for t_, (_, uses, _) in zip(axf.get_yticklabels(), readouts):
            t_.set_color(OKABE["pe"] if uses else "#9a6a00")
        axf.set_ylim(len(readouts) - 0.5, -0.5)
        axf.set_xlim(*xlim)
        axf.set_xticks([0.4, 0.6, 0.8, 1.0] if i == 0 else [0, 0.5, 1.0])
        axf.axhline(3.5, color="0.8", lw=0.6)
        axf.set_title(title, fontsize=6.5, loc="left")
        axf.text(-0.04 if i else -1.15, 1.2, letter, transform=axf.transAxes, fontsize=9, fontweight="bold")
        for s_ in ("top", "right"):
            axf.spines[s_].set_visible(False)
        handles = [Line2D([], [], marker=shapes[c], ls="", ms=4, mfc=INK if "MiniGrid" in c else "white", mec=INK, label=c)
                   for c, _ in conds]
        axf.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.05, -0.13), ncol=1, fontsize=5.5,
                   frameon=False, handletextpad=0.1, labelspacing=0.2)
    key = [Patch(fc=OKABE["pe"], ec="none", label="discounts resolved requirements"),
           Patch(fc=OKABE["yield"], ec="none", label="does not discount them")]
    fig.legend(handles=key, loc="lower left", bbox_to_anchor=(0.43, 0.0), ncol=1, fontsize=5.8, frameon=False,
               title="label and marker colour (b, c)", title_fontsize=5.8, handlelength=1.0, handletextpad=0.4)
    save(fig, path, meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--reference", default="reference")
    args = p.parse_args()
    root = Path(args.outputs)
    out = root / "figures_v21"
    out.mkdir(parents=True, exist_ok=True)
    acquisition(root, out / "fig_acquisition")
    semantic(root, out / "fig_semantic")
    measurement(root, Path(args.reference), out / "fig_measurement")


if __name__ == "__main__":
    main()
