"""Schematic figures of the formulation paper (release v2.1). No data are read.

fig_concept       Fig. 1, acquisition referenced to declared task requirements (illustrative strips and curves)
fig_architecture  Fig. 2, binding, causal acquisition state and measurement functions

Usage: python experiments/schematics_v21.py --out <folder>"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["FreeSans", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans", "font.size": 7.5, "pdf.fonttype": 42})
INK, GREY = "#222222", "#6e6e6e"
EDGE = {"proc": "#444444", "bind": "#c77c00", "state": "#0072b2", "meas": "#009e73", "task": "#222222", "use": "#222222"}
FILL = {"proc": "#e6e6e6", "bind": "#fde7bd", "state": "#d3e6f4", "meas": "#cfeee2", "task": "#ffffff", "use": "#ffffff"}
ACCENT, ACCENT_FILL = "#d55e00", "#f8d5bf"
BLUES = plt.get_cmap("Blues")


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, kind, lw=1.2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=FILL[kind], ec=EDGE[kind], lw=lw, ls=ls, zorder=2))
    return (x, y, w, h)


def arrow(ax, a, b, colour=INK, lw=1.1, ls="-", style="-|>", conn="arc3", ms=9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=colour, lw=lw, ls=ls,
                                 connectionstyle=conn, shrinkA=0, shrinkB=0, zorder=3))


def concept(path):
    W, H = 6.3, 2.85
    fig, ax = canvas(W, H)
    # ---------- panel a ----------
    ax.text(0.02, H - 0.08, "a", fontsize=10, fontweight="bold", va="top")
    ax.text(0.2, H - 0.09, "Acquisition referenced to declared task requirements", fontsize=8.5, fontweight="bold", va="top")
    heads = [(0.58, "Generating process", "no model needed"),
             (1.78, "Semantic binding", "one per process and task"),
             (3.2, "Acquisition state", "same form, own requirements")]
    for x, t, sub in heads:
        ax.text(x, H - 0.42, t, ha="center", fontweight="bold", fontsize=7.5)
        ax.text(x, H - 0.56, sub, ha="center", fontsize=6.5, color=GREY)
    rows = [(1.86, "Dialogue", "questions and answers", r"$\mathcal{B}_1$", "rubric score of each\nanswer per category",
             ["location", "time", "route", "contacts"],
             [[.15, .7, .7, .7, .7, .95, .95, .95, .95, .95, .95, .95], [.15, .15, .7, .7, .7, .7, .7, .7, .95, .95, .95, .95],
              [0, 0, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25], [0, 0, 0, 0, .45, .45, .7, .7, .7, .7, .7, .7]]),
            (1.21, "Exploration", "partial views of a building", r"$\mathcal{B}_2$", "fraction of each\nsector revealed",
             ["sector 1", "sector 2", "sector 3", "sector 4"],
             [[.15, .15, .45, .45, .45, .45, .7, .7, .7, .7, .7, .7], [0, 0, 0, .2, .2, .2, .2, .2, .45, .45, .45, .7],
              [0, 0, 0, 0, 0, 0, .2, .2, .2, .2, .2, .2], [0, 0, 0, 0, 0, 0, 0, 0, 0, .2, .2, .45]]),
            (0.56, "Manipulation", "joint and object states", r"$\mathcal{B}_3$", "milestone checks on\nsimulator state",
             ["reach", "grasp", "lift", "place"],
             [[0] + [1] * 11, [0] * 3 + [1] * 9, [0] * 5 + [1] * 7, [0] * 7 + [1] * 5])]
    sx, cw, rh = 2.82, 0.088, 0.105
    for yc, name, sub, b, bsub, labels, vals in rows:
        box(ax, 0.06, yc - 0.27, 1.04, 0.54, "proc")
        ax.text(0.58, yc + 0.08, name, ha="center", fontweight="bold", fontsize=7.5)
        ax.text(0.58, yc - 0.11, sub, ha="center", fontsize=6.5)
        box(ax, 1.33, yc - 0.27, 0.9, 0.54, "bind")
        ax.text(1.78, yc + 0.12, b, ha="center", fontsize=8.5)
        ax.text(1.78, yc - 0.1, bsub, ha="center", va="center", fontsize=6.3, linespacing=1.15)
        arrow(ax, (1.12, yc), (1.31, yc))
        ax.text(1.215, yc + 0.05, r"$y_t$", ha="center", fontsize=7)
        arrow(ax, (2.25, yc), (2.36, yc))
        ax.text(2.305, yc + 0.05, r"$b_t$", ha="center", fontsize=7)
        for k, (lab, row) in enumerate(zip(labels, vals)):
            y = yc + 0.21 - k * (rh + 0.022) - rh
            for j, v in enumerate(row):
                ax.add_patch(Rectangle((sx + j * cw, y), cw, rh, fc=BLUES(0.05 + 0.9 * v), ec="none", zorder=2))
            ax.add_patch(Rectangle((sx, y), 12 * cw, rh, fc="none", ec="#7a7a7a", lw=0.6, zorder=3))
            ax.text(sx - 0.04, y + rh / 2, lab, ha="right", va="center", fontsize=6.3)
    arrow(ax, (sx, 0.17), (sx + 12 * cw, 0.17), lw=0.8, ms=7)
    ax.text(sx + 6 * cw, 0.05, "exchange $t$", ha="center", fontsize=6.5)
    for k in range(6):
        ax.add_patch(Rectangle((1.45 + 0.12 * k, 0.1), 0.12, 0.08, fc=BLUES(0.05 + 0.18 * k), ec="none"))
    ax.add_patch(Rectangle((1.45, 0.1), 0.72, 0.08, fc="none", ec="#7a7a7a", lw=0.6))
    ax.text(1.42, 0.14, "0", ha="right", va="center", fontsize=6.3)
    ax.text(2.2, 0.14, "1", ha="left", va="center", fontsize=6.3)
    ax.text(1.81, 0.0, r"attained resolution $\upsilon_i(t)$", ha="center", va="bottom", fontsize=6.3)
    ax.text(0.06, 0.08, "Requirement coordinates belong\nto each binding.", fontsize=6.3, va="center", color=GREY)
    # ---------- panel b ----------
    x0 = 4.2
    ax.plot([x0 - 0.12, x0 - 0.12], [0.05, H - 0.05], color="#d0d0d0", lw=0.8)
    ax.text(x0, H - 0.08, "b", fontsize=10, fontweight="bold", va="top")
    ax.text(x0 + 0.18, H - 0.09, "Comparable activity,\ndifferent acquisition", fontsize=8.5, fontweight="bold", va="top", linespacing=1.1)
    ax.text(x0 + 0.18, H - 0.47, "schematic, not data", fontsize=6.5, color=GREY, va="top")
    t = np.arange(0, 13)
    curves = {"A": [0, .25, .45, .6, .72, .82, .9, 1, 1, 1, 1, 1, 1], "B": [0, .25, .4, .55, .58, .58, .58, .58, .58, .58, .58, .58, .58]}
    for k, (name, yb) in enumerate((("A", 1.36), ("B", 0.2))):
        ax_ = fig.add_axes([(x0 + 0.42) / W, yb / H, 1.6 / W, 0.5 / H])
        y = np.array(curves[name])
        ax_.fill_between(t, y, 1, step="post", color=ACCENT_FILL, lw=0)
        ax_.step(t, y, where="post", color=EDGE["state"], lw=1.8)
        ax_.axhline(1, color=GREY, lw=0.7, ls="--")
        ax_.set_xlim(0, 12)
        ax_.set_ylim(0, 1.05)
        ax_.set_yticks([0, 1])
        ax_.set_xticks([])
        ax_.tick_params(labelsize=6.5, length=2)
        for s in ("top", "right"):
            ax_.spines[s].set_visible(False)
        ax.text(x0 + 0.02, yb + 0.69, f"Process {name}", fontweight="bold", fontsize=7.5)
        ax.text(x0 + 0.37, yb + 0.6, "activity", ha="right", va="center", fontsize=6.5)
        for j in range(12):
            xx = x0 + 0.42 + (j + 0.5) * 1.6 / 12
            ax.plot([xx, xx], [yb + 0.55, yb + 0.65], color=INK, lw=1.4, solid_capstyle="butt")
        if name == "A":
            ax_.text(7.2, 0.55, r"mean $\bar{\upsilon}(t)$", color=EDGE["state"], fontsize=6.5)
            ax_.text(0.35, 0.6, r"$1-\bar{\upsilon}(t)$", color=ACCENT, fontsize=6.5)
            ax.text(x0 + 0.42, yb - 0.04, "requirements advance and are completed", fontsize=6.0, va="top")
        else:
            ax_.text(4.6, 0.76, r"outstanding $1-\bar{\upsilon}(t)$", color=ACCENT, fontsize=6.5)
            ax_.text(6.0, 0.3, r"mean $\bar{\upsilon}(t)$", color=EDGE["state"], fontsize=6.5)
            ax.text(x0 + 0.42, yb - 0.04, "activity continues, requirements stay open", fontsize=6.0, va="top")
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=300)
    plt.close(fig)
    print(f"wrote {path.with_suffix('.pdf')}")


def architecture(path):
    W, H = 6.3, 2.95
    fig, ax = canvas(W, H)
    # grouping frames
    ax.add_patch(FancyBboxPatch((1.27, 0.86), 2.98, 2.0, boxstyle="round,pad=0,rounding_size=0.06", fc="none",
                                ec="#9a9a9a", lw=0.8, ls=(0, (4, 3))))
    ax.text(1.32, 2.82, "representation", fontsize=6.5, color=GREY, va="top")
    ax.add_patch(FancyBboxPatch((4.5, 0.55), 1.76, 2.31, boxstyle="round,pad=0,rounding_size=0.06", fc="none",
                                ec="#9a9a9a", lw=0.8, ls=(0, (4, 3))))
    ax.text(4.55, 2.82, "measurement", fontsize=6.5, color=GREY, va="top")
    # boxes
    box(ax, 0.04, 1.0, 1.05, 1.15, "proc")
    ax.text(0.565, 1.93, "Generating\nprocess", ha="center", va="center", fontweight="bold", fontsize=8, linespacing=1.1)
    ax.text(0.565, 1.43, "dialogue, exploration,\nmanipulation,\ninference", ha="center", va="center", fontsize=6.5, linespacing=1.2)
    ax.text(0.565, 1.1, "dynamics need not\nbe modelled", ha="center", va="center", fontsize=6.3, color=GREY, linespacing=1.1)
    box(ax, 1.9, 2.3, 1.3, 0.45, "task")
    ax.text(2.55, 2.6, "Declared task", ha="center", fontweight="bold", fontsize=8)
    ax.text(2.55, 2.4, r"requirements $\mathcal{M}=\{1,\ldots,N\}$", ha="center", fontsize=6.8)
    box(ax, 1.37, 0.95, 1.25, 1.18, "bind")
    ax.text(1.995, 1.93, "Semantic binding", ha="center", fontweight="bold", fontsize=8)
    ax.text(1.995, 1.72, r"$b_t=\mathcal{B}(y_t)$", ha="center", fontsize=7.5)
    ax.text(1.995, 1.47, r"resolution scores $\mathbf{s}(t)$", ha="center", fontsize=6.8)
    ax.text(1.995, 1.27, "kept when a readout needs them", ha="center", fontsize=5.9, color=GREY)
    ax.text(1.995, 1.09, r"representation $\mathbf{r}^{(t)}$, attribution $i_t$", ha="center", fontsize=6.3)
    box(ax, 2.88, 0.95, 1.3, 1.18, "state")
    ax.text(3.53, 1.93, "Causal acquisition state", ha="center", fontweight="bold", fontsize=7.8)
    ax.text(3.53, 1.72, r"$\mathcal{A}_t=U(\mathcal{A}_{t-1},b_t)$", ha="center", fontsize=7.5)
    for k, line in enumerate([r"attained resolution $\upsilon_i(t)$", r"increment $\Delta\upsilon_i(t)$",
                              r"outstanding $1-\upsilon_i(t)$", r"bound history for readouts"]):
        ax.text(2.97, 1.5 - k * 0.15, line, fontsize=6.4)
    box(ax, 4.58, 1.85, 1.6, 0.68, "meas")
    ax.text(5.38, 2.36, "Progress", ha="center", fontweight="bold", fontsize=8)
    ax.text(5.38, 2.17, r"$\mathbf{P}(t)=\Psi_P(\mathcal{A}_t)$", ha="center", fontsize=7.3)
    ax.text(5.38, 1.95, "prospective assessment of later\nacquisition, one score per requirement", ha="center", va="center", fontsize=5.9, linespacing=1.1)
    ax.text(4.6, 1.75, r"examples: outstanding $1-\upsilon_i$, empirical", fontsize=5.9, color=GREY, va="center")
    ax.text(4.6, 1.63, r"yield, $\mathbf{PE}^{\mathrm{B}}$ (reference)", fontsize=5.9, color=GREY, va="center")
    box(ax, 4.58, 0.83, 1.6, 0.68, "meas")
    ax.text(5.38, 1.34, "Friction", ha="center", fontweight="bold", fontsize=8)
    ax.text(5.38, 1.15, r"$F(t)=\Psi_F(\mathcal{A}_t)$", ha="center", fontsize=7.3)
    ax.text(5.38, 0.93, "activity in relation to persistent\nnon-advancement, one value per exchange", ha="center", va="center", fontsize=5.9, linespacing=1.1)
    ax.text(4.6, 0.73, r"examples: no-gain counters, recurrence,", fontsize=5.9, color=GREY, va="center")
    ax.text(4.6, 0.61, r"SI$^{\perp}$ (reference)", fontsize=5.9, color=GREY, va="center")
    box(ax, 2.6, 0.08, 1.3, 0.48, "use")
    ax.text(3.25, 0.4, "Downstream use", ha="center", fontweight="bold", fontsize=8)
    ax.text(3.25, 0.19, "observation, reward, stopping", ha="center", fontsize=6.5)
    # arrows
    arrow(ax, (1.09, 1.54), (1.37, 1.54))
    ax.text(1.23, 1.59, r"$y_t$", ha="center", fontsize=7.5)
    arrow(ax, (1.995, 2.3), (1.995, 2.13))
    arrow(ax, (2.62, 1.54), (2.88, 1.54))
    ax.text(2.75, 1.59, r"$b_t$", ha="center", fontsize=7.5)
    ax.plot([4.18, 4.36, 4.36], [1.54, 1.54, 2.19], color=INK, lw=1.1)
    arrow(ax, (4.36, 2.19), (4.58, 2.19))
    ax.plot([4.36, 4.36], [1.54, 1.17], color=INK, lw=1.1)
    arrow(ax, (4.36, 1.17), (4.58, 1.17))
    ax.plot([3.2, 5.38, 5.38], [2.62, 2.62, 2.58], color="#9a9a9a", lw=0.9, ls=(0, (3, 2)))
    arrow(ax, (5.38, 2.62), (5.38, 2.53), colour="#9a9a9a", lw=0.9)
    ax.text(3.85, 2.66, "prerequisites, thresholds", fontsize=6.0, color=GREY, ha="center")
    ax.plot([5.38, 5.38], [0.55, 0.32], color=INK, lw=1.1)
    arrow(ax, (5.38, 0.32), (3.9, 0.32))
    ax.text(4.66, 0.37, r"telemetry $z_t=(\mathbf{P}(t),F(t))$", ha="center", fontsize=6.6)
    ax.plot([2.6, 0.565], [0.32, 0.32], color="#9a9a9a", lw=0.9, ls=(0, (3, 2)))
    arrow(ax, (0.565, 0.32), (0.565, 1.0), colour="#9a9a9a", lw=0.9)
    ax.text(1.58, 0.37, "actions change later evidence", fontsize=6.0, color=GREY, ha="center")
    ax.text(1.58, 0.2, r"rules $\mathcal{B}$ and $U$ stay fixed", fontsize=6.0, color=GREY, ha="center")
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=300)
    plt.close(fig)
    print(f"wrote {path.with_suffix('.pdf')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="outputs/figures_v21")
    out = Path(p.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    concept(out / "fig_concept")
    architecture(out / "fig_architecture")


if __name__ == "__main__":
    main()
