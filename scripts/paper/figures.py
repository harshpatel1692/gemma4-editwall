#!/usr/bin/env python3
"""Paper figures (static PNG for the Kaggle writeup) from paper/results/*.json.
Palette: reference categorical slots 1-3 (blue, orange, aqua; validated all-pairs, light mode); aqua is below 3:1
contrast on the surface, so every mark is direct-labelled (relief rule). Usage: .venv/bin/python -I scripts/paper/figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch  # noqa: F401
R = Path(__file__).resolve().parents[2]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "font.family": "DejaVu Sans"})
OUT = R / "paper/figures"; OUT.mkdir(parents=True, exist_ok=True)

def clean(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)

# Figure 1: where vs what (failed attempts that produced a patch, baseline agent)
ww = json.load(open(R / "paper/results/where_what.json"))
rows = [("E4B", ww["e4b_bf"]), ("E2B", ww["e2b_bf"])]
segs = [("right definition", "right definition", BLUE), ("right file, other def.", "right file, other definition", AQUA),
        ("wrong file", "wrong file", ORANGE)]
fig, ax = plt.subplots(figsize=(7.2, 2.2))
for y, (name, d) in enumerate(rows):
    n = d["failed_with_patch"]; left = 0
    for lab, key, col in segs:
        v = d.get(key, 0); w = 100 * v / n
        ax.barh(y, w - 0.4, left=left + 0.2, height=0.55, color=col, edgecolor=SURF, linewidth=0)
        if w >= 7:
            ax.text(left + w / 2, y, f"{v} ({w:.0f}%)", ha="center", va="center", color="white" if col != AQUA else INK, fontsize=9, fontweight="bold")
        left += w
    ax.text(101, y, f"n={n}", va="center", color=INK2, fontsize=9)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xlim(0, 108); ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
clean(ax)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in segs], labels=[s[0] for s in segs], ncol=3,
          loc="lower center", bbox_to_anchor=(0.47, 1.0), frameon=False, fontsize=9)
ax.set_title("Where the failed patch was applied (vs. the reference fix)", loc="left", color=INK, fontsize=10.5, pad=24)
fig.tight_layout(); fig.savefig(OUT / "fig1_where_what.png", dpi=200); plt.close(fig)

# Figure 2: ERS vs the agent alone, per model (resolved tasks on pool100)
er = json.load(open(R / "paper/results/ers_results.json"))
HEADLINE = {"e2b": "ers_e2b_v4", "e4b": "ers_e4b_v4"}  # the runs the text reports; keep in sync with the draft
def pick(m):
    d = er[HEADLINE[m]]
    # the pre-registered CodeT rule only: max(full, codet) would choose the rule with hidden-test results
    return d["n"], d["agent"], d["selected_codet"], d["oracle_any"]
fig, ax = plt.subplots(figsize=(7.2, 2.6))
bars = [("agent alone", 1, BLUE), ("ERS, test-time selection", 2, ORANGE), ("ERS, oracle selection", 3, AQUA)]
for y, m in enumerate(["e4b", "e2b"]):
    n, *vals = pick(m)
    for j, (lab, idx, col) in enumerate(bars):
        v = vals[idx - 1]; yy = y + (1 - j) * 0.24
        ax.barh(yy, v, height=0.2, color=col, linewidth=0)
        ax.text(v + 0.4, yy, f"{v}/{n}", va="center", color=INK, fontsize=9)
ax.set_yticks([0, 1], ["E4B", "E2B"]); clean(ax); ax.set_xlabel("tasks resolved (unmodified grader)")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in bars], labels=[b[0] for b in bars], ncol=3,
          loc="lower center", bbox_to_anchor=(0.47, 1.0), frameon=False, fontsize=9)
ax.set_title("Edit ReSampling at the agent's own location", loc="left", color=INK, fontsize=10.5, pad=24)
fig.tight_layout(); fig.savefig(OUT / "fig2_ers.png", dpi=200); plt.close(fig)
# Figure 1 of the writeup: error budget - where the 100 tasks go, and the same split by the structure of the reference
# fix. Numbers from paper/results/budget.json (scripts/paper/budget.py: richest pool per model, CodeT fixed in advance).
bd = json.load(open(R / "paper/results/budget.json"))["structure"]
GREY = "#d9d8d4"
segs = [("solved by the agent alone", "agent", BLUE, "white"), ("added by test-time selection", "added_by_selection", ORANGE, "white"),
        ("correct fix written, not picked", "written_not_picked", AQUA, INK), ("unwritten: no correct fix in any candidate", "never_written", GREY, INK)]
ROWS = [("all", "all 100 tasks", 0.60), ("single-site fix (one block, one file)", "single-site fix", 0.40), ("multi-site fix (several blocks or files)", "multi-site fix", 0.40)]
fig, ax = plt.subplots(figsize=(7.2, 3.7))
y = 0.0; ticks = []
for model in ("E2B", "E4B"):  # drawn bottom-up: E4B ends on top, as in the abstract
    for key, lab, h in reversed(ROWS):
        d = bd[model][key]; left = 0; small = []
        for _, k, col, tcol in segs:
            v = d[k]
            if v:
                ax.barh(y, v, left=left, height=h, color=col, edgecolor=SURF, linewidth=2)
                if v >= 3:
                    ax.text(left + v / 2, y, str(v), ha="center", va="center", color=tcol, fontsize=9.5 if key == "all" else 8.5, fontweight="bold")
                else:  # too narrow for an inside label: the count goes just above the segment
                    small.append([left + v / 2, v])
            left += v
        for j, (x, v) in enumerate(small):  # keep neighbouring small labels apart
            if j and x - small[j - 1][0] < 2.4:
                x = small[j - 1][0] + 2.4; small[j][0] = x
            ax.text(x, y + h / 2 + 0.03, str(v), ha="center", va="bottom", color=INK2, fontsize=7.5)
        ax.text(left + 1.2, y, f"n={d['tasks']}", va="center", color=INK2, fontsize=8.5)
        ticks.append((y, f"{model}   {lab}" if key == "all" else lab, key == "all"))
        y += 0.62 if key != "all" else 1.05
ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
for tl, t in zip(ax.get_yticklabels(), ticks):
    tl.set_fontweight("bold" if t[2] else "normal"); tl.set_color(INK if t[2] else INK2); tl.set_fontsize(10 if t[2] else 9)
ax.set_xlim(0, 108); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_ylim(-0.45, y - 0.55); clean(ax); ax.set_xlabel("tasks")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in segs], labels=[s_[0] for s_ in segs], ncol=2,
          loc="lower center", bbox_to_anchor=(0.42, 1.0), frameon=False, fontsize=9)
ax.set_title("Where 100 tasks go: picking loses some, writing multi-site fixes is the wall", loc="left", color=INK, fontsize=10.5, pad=38)
fig.tight_layout(); fig.savefig(OUT / "fig4_budget.png", dpi=200); plt.close(fig)
print("figures ->", OUT)
