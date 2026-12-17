#!/usr/bin/env python3
"""Worked example (static PNG): one task where a correct fix is written and not picked, because none of the model's
own tests is valid. Counts are read from the graded-candidate record; the two edits shown are checked against it.
Usage: .venv-plot/bin/python -I scripts/paper/example_fig.py [--root runs/paper/grid]"""
import argparse, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper"))
import ers  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--root", default=str(R / "runs/paper/grid")); a = ap.parse_args()
RUN, IID = "ers_e2b_v7", "click_2680"
s = json.load(open(Path(a.root) / RUN / "sel" / f"{IID}.json")); g = json.load(open(Path(a.root) / RUN / "gen" / f"{IID}.json"))
cands = s["cands"]; n = len(cands); ok = sum(bool(c.get("resolved")) for c in cands)
base = s["base_repro_pass"]; tests = len(base)
vec = lambda c: (c.get("repro_vec") or [False] * tests)  # noqa: E731
valid = sum(1 for j in range(tests) if not base[j] and any(vec(c)[j] for c in ers._gated(s)))
res = lambda lab: bool(next(c for c in cands if c["label"] == lab).get("resolved"))  # noqa: E731
RULES = ("codet", "full", "combo", "kimi", "mbr")
picks = {r: ers.choose(s, r) for r in RULES}
assert picks["codet"] == "agent" and not any(res(l) for l in picks.values()) and valid == 0, (picks, valid)
assert "for callback in self._close_callbacks:" in g["agent_patch"]
assert res("f6") and "self.close()" in g["edits_file"][6] and "def exit(self, code: int = 0) -> t.NoReturn:" in g["edits_file"][6]

SURF, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
ADD = "#d8f1e7"  # light tint of the aqua slot; added lines also carry a +
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURF})
fig, ax = plt.subplots(figsize=(11, 3.45)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.45); ax.axis("off")


def box(x, w, title, accent, sub=""):
    ax.add_patch(FancyBboxPatch((x, 0.95), w, 1.8, boxstyle="round,pad=0.02,rounding_size=0.06", linewidth=1.2, edgecolor=accent, facecolor="#ffffff"))
    ax.text(x + 0.14, 2.6, title, ha="left", va="top", fontsize=8.7, fontweight="bold", color=INK)
    if sub:
        ax.text(x + 0.14, 2.32, sub, ha="left", va="top", fontsize=8.2, color=INK2)


def code(x, w, lines, y0):
    for k, (tag, txt) in enumerate(lines):
        y = y0 - k * 0.27
        if tag == "+":
            ax.add_patch(Rectangle((x + 0.1, y - 0.115), w - 0.2, 0.25, facecolor=ADD, edgecolor="none"))
        ax.text(x + 0.16, y, f"{tag} {txt}", ha="left", va="center", fontsize=8.0, family="DejaVu Sans Mono", color=INK)


ax.text(5.5, 3.33, f"One task, {n} candidates: the fix is written {ok} times and not picked", ha="center", va="top", fontsize=11, fontweight="bold", color=INK)
box(0.1, 2.45, "Issue  (click, E2B)", BLUE)
ax.text(0.24, 2.3, "ctx.exit() must close the\ncontext, so that callbacks\nregistered with\ncall_on_close() run when a\ncommand exits.", ha="left", va="top", fontsize=8.6, color=INK2, linespacing=1.4)
box(2.7, 3.85, "Picked: the agent's patch", ORANGE, "fails the held-out tests  ·  in Context.__exit__")
code(2.7, 3.85, [("+", "for callback in self._close_callbacks:"), ("+", "    callback()"), (" ", "self._depth -= 1")], 1.88)
box(6.7, 4.2, f"Written {ok} times, for example", AQUA, "passes the held-out tests  ·  in Context.exit")
code(6.7, 4.2, [(" ", "def exit(self, code: int = 0) -> t.NoReturn:"), ("+", "    self.close()")], 1.88)
ax.text(5.5, 0.7, f"The model also wrote {tests} reproduction tests: none fails on the original code and passes with a candidate that survives the checks.",
        ha="center", va="top", fontsize=8.6, color=INK2)
ax.text(5.5, 0.4, f"With no valid test the rule keeps the agent's patch; none of the four alternative rules picks one of the {ok} either.",
        ha="center", va="top", fontsize=8.6, color=INK, fontweight="bold")
fig.savefig(R / "paper/figures/fig5_example.png", dpi=200, bbox_inches="tight"); print("saved fig5_example.png", n, ok, tests, valid, picks)
