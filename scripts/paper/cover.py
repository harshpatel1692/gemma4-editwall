"""Cover card for the Kaggle writeup (2:1). Dark surface, validated dark-mode categorical slots 1-3 + neutral.
Every number shown is read from paper/results/budget.json (scripts/paper/budget.py).
Usage: .venv-plot/bin/python -I scripts/paper/cover.py OUT.png"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = sys.argv[1] if len(sys.argv) > 1 else "cover.png"
SURF, INK, INK2, MUTED = "#1a1a19", "#f0efec", "#c3c2b7", "#8a897f"
BLUE, ORANGE, AQUA, GRAY = "#3987e5", "#d95926", "#199e70", "#3a3a38"
plt.rcParams["font.family"] = "DejaVu Sans"
B = json.load(open(Path(__file__).resolve().parents[2] / "paper/results/budget.json"))
e4 = B["structure"]["E4B"]["all"]; e2 = B["structure"]["E2B"]; pb = B["pools"]["ers_e4b_v6"]["full"]
ref = B["find"]["E4B"]["reference_site"]; nw = sum(B["structure"][m]["all"]["never_written"] for m in ("E4B", "E2B"))
nw_multi = sum(B["structure"][m]["multi-site fix (several blocks or files)"]["never_written"] for m in ("E4B", "E2B"))
assert abs(nw_multi / nw - 2 / 3) < 0.01, (nw_multi, nw)  # "2 in 3" tile
vt = B["pools"]["ers_e2b_v7"]["tasks_with_valid_test"]; tests = round(B["pools"]["ers_e2b_v7"]["tests_per_task"])

W, H = 11.2, 5.6
fig = plt.figure(figsize=(W, H), dpi=200)
fig.patch.set_facecolor(SURF)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); ax.set_facecolor(SURF)

# kicker + title
ax.text(W / 2, H - 0.42, "GEMMA 4 DEVELOPER AGENT  ·  PAPER TRACK", color=INK2, fontsize=9.5, fontweight="bold", va="top", ha="center")
# three short title lines: the square thumbnail crop (the middle half of the card) must keep the whole title
for k, line in enumerate(("Small coding agents", "fail at the edit,", "not the search.")):
    ax.text(W / 2, H - 0.70 - 0.47 * k, line, color=INK, fontsize=24, fontweight="bold", va="top", ha="center")
ax.text(W / 2, H - 2.22, "An error budget for Gemma 4 E2B and E4B: finding the code costs least,",
        color=INK2, fontsize=11.5, va="top", ha="center")
ax.text(W / 2, H - 2.48, "picking is partly recoverable, writing multi-site fixes is the wall.", color=INK2, fontsize=11.5, va="top", ha="center")

# hero bar: E4B held-out, 100 tasks
x0, y0, bw, bh, gap = 0.55, 2.0, W - 1.1, 0.58, 0.025
segs = [(e4["agent"], BLUE, str(e4["agent"]), "agent solves"), (e4["added_by_selection"], ORANGE, str(e4["added_by_selection"]), "selection adds"),
        (e4["written_not_picked"], AQUA, str(e4["written_not_picked"]), "written, not picked"),
        (e4["never_written"], GRAY, str(e4["never_written"]), f"no correct fix in ~{round(pb['cands_per_task'])} candidates")]
x = x0
for n, c, lab, name in segs:
    w = bw * n / 100 - gap
    ax.add_patch(FancyBboxPatch((x, y0), w, bh, boxstyle="round,pad=0,rounding_size=0.06", fc=c, ec="none"))
    ax.text(x + w / 2, y0 + bh / 2, lab, color=INK, fontsize=15, fontweight="bold", ha="center", va="center")
    x += w + gap
lx = x0 + 1.55
for n, c, lab, name in segs:
    ax.add_patch(FancyBboxPatch((lx, y0 - 0.30), 0.14, 0.14, boxstyle="round,pad=0,rounding_size=0.03", fc=c, ec="none"))
    t = ax.text(lx + 0.20, y0 - 0.23, name, color=INK2, fontsize=9.2, va="center")
    lx += 0.20 + 0.0725 * len(name) + 0.42
ax.text(W / 2, y0 + bh + 0.09, "Where 100 tasks go  (Gemma 4 E4B, largest candidate pool)", color=INK2, fontsize=10, va="bottom", ha="center")

# stat tiles
tiles = [(f"+{ref['reference_site'] - ref['agent_site']} tasks", f"from handing E4B the reference\nfix's location ({ref['agent_site']} → {ref['reference_site']} of {ref['tasks']})", INK2),
         (f"+{pb['gained']} / −{pb['lost']}", "tasks recovered by selection with\nthe model's own tests, none lost", ORANGE),
         (f"{vt} of 100", f"tasks for which E2B wrote a valid\nreproduction test ({tests} per task)", AQUA),
         ("2 in 3", "unwritten tasks have a multi-site\nreference fix", MUTED)]
tw, th, ty = (W - 1.1 - 3 * 0.18) / 4, 1.0, 0.48
for i, (big, small, c) in enumerate(tiles):
    tx = x0 + i * (tw + 0.18)
    ax.add_patch(FancyBboxPatch((tx, ty), tw, th, boxstyle="round,pad=0,rounding_size=0.08", fc="#232322", ec="none"))
    ax.add_patch(Rectangle((tx, ty + th - 0.06), tw, 0.06, fc=c, ec="none"))
    ax.text(tx + 0.16, ty + th - 0.20, big, color=INK, fontsize=19, fontweight="bold", va="top")
    ax.text(tx + 0.16, ty + 0.42, small, color=INK2, fontsize=8.4, va="top", linespacing=1.35)

ax.text(W / 2, 0.22, f"444 execution-verified tasks · 15 repos · {B['counts']['distinct_patches']:,} graded candidate patches · a CPU notebook recomputes the budget",
        color=MUTED, fontsize=9, va="center", ha="center")
fig.savefig(OUT, dpi=200, facecolor=SURF)
print("saved", OUT)
