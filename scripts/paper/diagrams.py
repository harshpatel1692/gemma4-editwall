#!/usr/bin/env python3
"""System diagrams (static PNG): ERS pipeline and testbed construction funnel. Numbers read from paper/results.
Usage: .venv-plot/bin/python -I scripts/paper/diagrams.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
R = Path(__file__).resolve().parents[2]; OUT = R / "paper/figures"
SURF, INK, INK2, LINE = "#fcfcfb", "#0b0b0b", "#52514e", "#b9b8b2"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURF})

def box(ax, x, y, w, h, title, body="", accent=LINE, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", linewidth=1.2,
                                edgecolor=accent, facecolor=fill))
    ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h - 0.42, body, ha="center", va="top", fontsize=8, color=INK2, linespacing=1.35)

def arrow(ax, x0, y0, x1, y1, label=""):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=INK2, linewidth=1.1))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.08, label, ha="center", va="bottom", fontsize=7.5, color=INK2)

# --- Figure 0: ERS pipeline
fig, ax = plt.subplots(figsize=(11, 3.0)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.0); ax.axis("off")
W, H, Y, GAP = 1.95, 1.3, 0.95, 0.25
xs = [0.1 + i * (W + GAP) for i in range(5)]
steps = [("Agent run", "small model, ≤8 min,\n≤28 tool calls\n(agent unchanged)", BLUE),
         ("1  Find once", "definition(s) the agent's\npatch edited\n(BM25 if no patch)", BLUE),
         ("2  Resample", "N SEARCH/REPLACE edits\n+ M reproduction tests\n(same model)", ORANGE),
         ("3  Check", "applies, compiles, breaks\nno related test; which\nvalid tests it passes", ORANGE),
         ("4  Pick   5  Grade", "CodeT agreement\n(no held-out tests);\nunmodified grader", AQUA)]
for x, (t, b_, c) in zip(xs, steps):
    box(ax, x, Y, W, H, t, b_, c)
for a_, b2 in zip(xs[:-1], xs[1:]):
    arrow(ax, a_ + W + 0.01, Y + H / 2, b2 - 0.01, Y + H / 2)
mid = xs[0] + (xs[-1] + W - xs[0]) / 2
ax.text(mid, 2.85, "Edit ReSampling (ERS): spend compute on the edit, not the search", ha="center", va="top", fontsize=11, color=INK, fontweight="bold")
T = json.load(open(R / "paper/results/budget.json"))["time"]["E4B"]  # mean seconds, scripts/paper/budget.py
T = round((T["edits8_tests4"] + T["second_round"]) / 10) * 10  # 24 edits + 8 tests, as quoted in Section 5.1
ax.text(mid, 0.72, f"Short single-turn prompts (issue + imports + region, ~1-2K tokens): 24 edits + 8 tests take about {T:.0f} s per task on E4B.",
        ha="center", va="top", fontsize=8, color=INK2)
ax.text(mid, 0.42, "The agent's patch stays in the pool; every candidate is also graded offline: a task is written if any candidate passes.",
        ha="center", va="top", fontsize=8, color=INK2)
fig.savefig(OUT / "fig0_ers_pipeline.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# --- Figure 3: testbed construction funnel
pf = json.load(open(R / "paper/results/pool_funnel.json"))["total"]
fig, ax = plt.subplots(figsize=(10, 2.7)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.7); ax.axis("off")
steps = [("Mine PRs", f"{pf['candidates_all']:,}", "16 repos, src+tests,\n≤5 files, ≤300 lines"),
         ("Snapshot", f"{pf['built']:,}", "history cut at the\nmerge base"),
         ("Per-repo wheels", "", "py3.13, own package\nremoved"),
         ("Verify (grader)", f"{pf['kept_stage4']}", "empty patch fails,\nreference passes twice"),
         ("Repair env.", f"{pf['kept_final']}", "build backends +\nmissing dependencies")]
x = 0.1
for i, (t, n, b) in enumerate(steps):
    acc = AQUA if i == len(steps) - 1 else BLUE
    box(ax, x, 0.65, 1.75, 1.3, t, (n + "\n" if n else "") + b, acc)
    if i:
        arrow(ax, x - 0.2, 1.32, x - 0.02, 1.32)
    x += 1.97
ax.text(5.0, 2.62, f"From {pf['candidates_all']:,} pull requests to {pf['kept_final']} verified tasks", ha="center", va="top", fontsize=11, fontweight="bold", color=INK)
ax.text(5.0, 0.38, "largest loss: the grader runs pytest -p no:anyio, so 326 snapshots with async tests can never pass; 90 pass with an empty patch", ha="center", va="top", fontsize=8, color=INK2)
fig.savefig(OUT / "fig3_testbed.png", dpi=200, bbox_inches="tight"); plt.close(fig)
print("diagrams ->", OUT)
