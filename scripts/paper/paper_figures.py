#!/usr/bin/env python3
"""The paper's four figures, drawn from the result files in one style (vector PDF for the paper, PNG for the site).

One palette for the paper and the site (validated for colour-vision deficiency with the dataviz palette checks), and
one meaning per colour everywhere:
  dark blue  = solved by the agent (its own patch / the agent run)
  light blue = solved by test-time selection (the pick step); blue = solved
  amber      = a correct fix was written but not picked (recoverable, missed)
  grey       = never written / neutral; slate = plain magnitudes
Text is in ink colours, never in the series colour. Font: Computer Modern (matplotlib's cmr10 family), matching the
paper's Latin Modern.

  fig_budget    error budget by model and by the structure of the reference fix   (paper/results/budget.json)
  fig_testbed   the task-pool funnel                                             (paper/results/pool_funnel.json)
  fig_ers       the Edit ReSampling pipeline                                     (diagram)
  fig_example   the worked example click_2680                                    (data/results/ers_runs/ers_e2b_v7)

Usage: python scripts/paper/paper_figures.py [--data data] [--out paper/figures] [--site docs/img]
"""
import argparse, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts/paper")); sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "tools"))

# palette (same values as docs/style.css --c-solved/--c-added/--c-written/--c-never)
AGENT, SELECT, WRITTEN, NEVER = "#1a56a8", "#4f93dc", "#d17a00", "#e7e2d7"
NEVER_EDGE, T_SELECT, T_WRITTEN = "#cfc8ba", "#0b1a2e", "#1b1a17"
SLATE = "#3b4757"
INK, INK2, MUTED, RULE, SURF = "#1b1a17", "#3c3a35", "#6f6a61", "#e4ded2", "#ffffff"
TINT_WRITTEN = "#fbe8cc"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 9, "axes.unicode_minus": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": RULE, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
})
BOLD = {"family": "serif", "fontname": "cmb10"}
MONO = {"family": "monospace", "fontname": "cmtt10"}


def save(fig, name, out, site):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    if site:
        site.mkdir(parents=True, exist_ok=True)
        fig.savefig(site / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------------------------------------------------- budget
def fig_budget(out, site):
    B = json.load(open(R / "paper/results/budget.json"))["structure"]
    rows = []  # (model, label, bins, bold)
    for m in ("E4B", "E2B"):
        for key, lab in (("all", "all 100 tasks"), ("single-site fix (one block, one file)", "single-site fix"),
                         ("multi-site fix (several blocks or files)", "multi-site fix")):
            rows.append((m, lab, B[m][key], key == "all"))
    cats = [("agent", "solved by the agent", AGENT, "#ffffff"), ("added_by_selection", "added by selection (CodeT)", SELECT, T_SELECT),
            ("written_not_picked", "written, not picked", WRITTEN, T_WRITTEN), ("never_written", "never written", NEVER, INK2)]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ys, y = [], 0.0
    for i, r in enumerate(rows):
        if i == 3:
            y += 0.55
        ys.append(y); y += 1.0 if r[3] else 0.9
    for (m, lab, b, bold), yy in zip(rows, ys):
        h = 0.62 if bold else 0.5
        x = 0.0
        for key, _, col, tcol in cats:
            v = b[key]
            if v <= 0:
                continue
            ax.add_patch(Rectangle((x + 0.25, yy - h / 2), v - 0.5, h, facecolor=col, edgecolor=NEVER_EDGE if col == NEVER else "none", lw=0.6))  # 0.5-task gap = surface spacer
            if v >= 3:
                ax.text(x + v / 2, yy, str(v), ha="center", va="center", fontsize=8.5 if bold else 8, color=tcol, **(BOLD if bold else {}))
            x += v
        ax.text(b["tasks"] + 1.2, yy, f"n = {b['tasks']}", ha="left", va="center", fontsize=7.5, color=MUTED)
        ax.text(-1.5, yy, lab, ha="right", va="center", fontsize=8.5 if bold else 8, color=INK if bold else INK2, **(BOLD if bold else {}))
        if bold:
            ax.text(-31, yy, m, ha="left", va="center", fontsize=10, color=INK, **BOLD)
    # E2B multi-site: segments too small to label inside
    m, lab, b, _ = rows[5]; yy = ys[5]
    small = [b[k] for k, _, _, _ in cats[:3]]
    ax.annotate(f"{small[0]} + {small[1]} + {small[2]}", xy=(sum(small) / 2, yy - 0.26), xytext=(9, yy - 0.47), fontsize=6.6, color=INK2,
                ha="left", va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=1))
    ax.set_xlim(-32, 108); ax.set_ylim(ys[-1] + 0.6, -0.75)
    ax.set_yticks([]); ax.set_xticks(range(0, 101, 20)); ax.tick_params(axis="x", length=0, labelsize=7.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 100)
    for t in range(20, 101, 20):
        ax.axvline(t, color=RULE, lw=0.6, zorder=0)
    ax.set_xlabel("tasks (of 100 test tasks)", fontsize=8, color=MUTED, labelpad=3)
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=NEVER_EDGE if c == NEVER else "none", lw=0.6) for _, _, c, _ in cats]
    ax.legend(handles, [l for _, l, _, _ in cats], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, frameon=False,
              fontsize=7.8, handlelength=1.1, handleheight=0.9, columnspacing=1.3, handletextpad=0.5, borderaxespad=0.2)
    save(fig, "fig_budget", out, site)


# --------------------------------------------------------------------------------------------------------- testbed
def fig_testbed(out, site):
    F = json.load(open(R / "paper/results/pool_funnel.json"))["funnel"]
    tot = lambda k: sum(v.get(k, 0) for v in F.values())  # noqa: E731
    mined, built, first, final = tot("candidates_all"), tot("built"), tot("kept_stage4"), tot("kept_final")
    assert (mined, built, first, final) == (1923, 1142, 406, 444), (mined, built, first, final)
    repos_mined = len(F); repos_final = sum(1 for v in F.values() if v.get("kept_final"))
    stages = [("pull requests mined", mined, f"{repos_mined} libraries; source + tests changed, $\\leq$5 files, $\\leq$300 lines"),
              ("snapshots built", built, "repository at the base commit, pinned wheels per repository"),
              ("verified, first pass", first, "fails with an empty patch, passes twice with the reference fix"),
              ("verified after one repair pass", final, f"build backends and missing dependencies added; {repos_final} libraries")]
    fig, ax = plt.subplots(figsize=(6.6, 1.9))
    for i, (lab, v, note) in enumerate(stages):
        col = SLATE if i == len(stages) - 1 else NEVER
        ax.add_patch(Rectangle((0, i - 0.3), v, 0.6, facecolor=col, edgecolor=NEVER_EDGE if col == NEVER else "none", lw=0.6))
        ax.text(v + 25, i, f"{v:,}", ha="left", va="center", fontsize=9, color=INK, **BOLD)
        ax.text(-40, i - 0.08, lab, ha="right", va="center", fontsize=8.5, color=INK)
        ax.text(-40, i + 0.28, note, ha="right", va="center", fontsize=6.8, color=MUTED)
    ax.set_xlim(-1250, 2150); ax.set_ylim(len(stages) - 0.4, -0.55); ax.axis("off")
    save(fig, "fig_testbed", out, site)


# ------------------------------------------------------------------------------------------------------------- ERS
def fig_ers(out, site):
    steps = [("Agent run", "small model;\n8 min, 28 calls max;\nagent unchanged", AGENT),
             ("1  Find once", "the region the\nagent's patch edited\n(BM25 if none)", None),
             ("2  Resample", "N edits of the\nregion + M repro-\nduction tests", None),
             ("3  Check", "applies, compiles,\nkeeps related tests;\nvalid tests passed", None),
             ("4  Pick", "CodeT agreement\nover valid tests;\nno held-out tests", SELECT),
             ("5  Grade", "unmodified grader,\nheld-out tests,\nevery candidate", SLATE)]
    fig, ax = plt.subplots(figsize=(6.8, 1.5)); ax.set_xlim(-0.03, 6.83); ax.set_ylim(0, 1.5); ax.axis("off")
    w, gap = 1.0, 0.16
    for i, (t, sub, col) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.12), w, 1.3, boxstyle="round,pad=0,rounding_size=0.05", lw=0.8, edgecolor=RULE if col is None else col,
                                    facecolor="#ffffff"))
        if col:
            ax.add_patch(Rectangle((x + 0.06, 1.33), w - 0.12, 0.045, facecolor=col, edgecolor="none"))
        ax.text(x + w / 2, 1.15, t, ha="center", va="center", fontsize=7.8, color=INK, **BOLD)
        ax.text(x + w / 2, 0.6, sub, ha="center", va="center", fontsize=6.0, color=INK2, linespacing=1.35)
        if i:
            ax.annotate("", xy=(x - 0.01, 0.77), xytext=(x - gap + 0.01, 0.77), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=7))
    save(fig, "fig_ers", out, site)


# --------------------------------------------------------------------------------------------------------- example
def fig_example(out, site, data):
    import ers
    RUN, IID = "ers_e2b_v7", "click_2680"
    s = json.load(open(Path(data) / "results/ers_runs" / RUN / "sel" / f"{IID}.json"))
    g = json.load(open(Path(data) / "results/ers_runs" / RUN / "gen" / f"{IID}.json"))
    cands = s["cands"]; n = len(cands); ok = sum(bool(c.get("resolved")) for c in cands)
    base = s["base_repro_pass"]; tests = len(base)
    vec = lambda c: (c.get("repro_vec") or [False] * tests)  # noqa: E731
    valid = sum(1 for j in range(tests) if not base[j] and any(vec(c)[j] for c in ers._gated(s)))
    res = lambda lab: bool(next(c for c in cands if c["label"] == lab).get("resolved"))  # noqa: E731
    picks = {r: ers.choose(s, r) for r in ("codet", "full", "combo", "kimi", "mbr")}
    assert picks["codet"] == "agent" and not any(res(l) for l in picks.values()) and valid == 0, (picks, valid)
    assert "for callback in self._close_callbacks:" in g["agent_patch"]
    assert res("f6") and "self.close()" in g["edits_file"][6]
    fig, ax = plt.subplots(figsize=(6.8, 1.75)); ax.set_xlim(-0.03, 6.83); ax.set_ylim(0.22, 1.95); ax.axis("off")
    TOP, H = 1.9, 1.62

    def card(x, w, title, col):
        ax.add_patch(FancyBboxPatch((x, TOP - H), w, H, boxstyle="round,pad=0,rounding_size=0.05", lw=0.8,
                                    edgecolor=RULE if col is None else col, facecolor="#ffffff"))
        if col:
            ax.add_patch(Rectangle((x + 0.06, TOP - 0.085), w - 0.12, 0.045, facecolor=col, edgecolor="none"))
        ax.text(x + 0.1, TOP - 0.22, title, ha="left", va="center", fontsize=8.4, color=INK, **BOLD)

    def meta(x, y, parts):  # mixed roman / monospace run of text on one line
        for txt, mono in parts:
            t = ax.text(x, y, txt, ha="left", va="center", fontsize=7, color=MUTED, **(MONO if mono else {}))
            fig.canvas.draw(); bb = t.get_window_extent().transformed(ax.transData.inverted()); x = bb.x1 + 0.03

    def code(x, y, w, line, added=False):
        if added:
            ax.add_patch(Rectangle((x, y - 0.075), w, 0.15, facecolor="#e9edf2", edgecolor="none"))
        ax.text(x + 0.04, y, line, ha="left", va="center", fontsize=5.85, color=INK, **MONO)

    card(0.0, 1.5, "Issue (click, E2B)", None)
    ax.text(0.1, TOP - 0.45, f"{n} candidates, {ok} correct", ha="left", va="center", fontsize=7, color=MUTED)
    ax.text(0.1, 0.92, "ctx.exit() must close\nthe context, so that\ncallbacks registered\nwith call_on_close()\nrun when a command\nexits.",
            ha="left", va="center", fontsize=6.2, color=INK2, linespacing=1.45, **MONO)
    card(1.58, 2.56, "Picked: the agent's patch", SLATE)
    meta(1.68, TOP - 0.45, [("fails the held-out tests", False)]); meta(1.68, TOP - 0.62, [("in", False), ("Context.__exit__", True)])
    code(1.64, 1.05, 2.44, "+ for callback in self._close_callbacks:", True)
    code(1.64, 0.88, 2.44, "+     callback()", True)
    code(1.64, 0.71, 2.44, "  self._depth -= 1")
    card(4.22, 2.6, f"Written {ok} times, never picked", WRITTEN)
    meta(4.32, TOP - 0.45, [("passes the held-out tests", False)]); meta(4.32, TOP - 0.62, [("in", False), ("Context.exit", True)])
    code(4.28, 1.05, 2.48, "  def exit(self, code: int = 0) -> t.NoReturn:")
    code(4.28, 0.88, 2.48, "+     self.close()", True)
    save(fig, "fig_example", out, site)


# ---------------------------------------------------------------------------------------------------- social card
def fig_social(out):
    """1200x600 card for link previews (docs/img/og.png via paper/figures/cover.png)."""
    B = json.load(open(R / "paper/results/budget.json"))["structure"]["E4B"]["all"]
    SP = json.load(open(R / "paper/results/site_split.json"))["E4B"]["all tasks"]
    BG = "#f6f4ee"
    fig = plt.figure(figsize=(12, 6), dpi=100); fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off"); ax.set_facecolor(BG)
    ax.text(0.7, 5.35, "Gemma 4 finds the bug. It can't write the fix.", fontsize=34, color=INK, ha="left", va="center", **BOLD)
    ax.text(0.7, 4.75, "Small Coding Agents Fail at the Edit, Not the Search.  An error budget for Gemma 4 E2B and E4B.", fontsize=16, color=INK2, ha="left", va="center")
    ax.text(0.7, 4.05, "Where 100 test tasks go (Gemma 4 E4B)", fontsize=13, color=MUTED, ha="left", va="center")
    x0, W, y, h = 0.7, 10.6, 3.2, 0.62
    x = x0
    for key, lab, col, tcol in (("agent", "solved by the agent", AGENT, "#ffffff"), ("added_by_selection", "added by selection", SELECT, T_SELECT),
                                ("written_not_picked", "written, not picked", WRITTEN, T_WRITTEN), ("never_written", "never written", NEVER, INK2)):
        v = B[key]; w = W * v / 100
        ax.add_patch(FancyBboxPatch((x + 0.03, y), w - 0.06, h, boxstyle="round,pad=0,rounding_size=0.06", facecolor=col, edgecolor="none"))
        ax.text(x + w / 2, y + h / 2, str(v), fontsize=18, color=tcol, ha="center", va="center", **BOLD)
        x += w
    lx = 0.7
    for lab, col in (("solved by the agent", AGENT), ("added by selection", SELECT), ("written, not picked", WRITTEN), ("never written", NEVER)):
        ax.add_patch(Rectangle((lx, y - 0.4), 0.22, 0.2, facecolor=col, edgecolor="none"))
        t = ax.text(lx + 0.32, y - 0.3, lab, fontsize=12, color=INK2, ha="left", va="center")
        fig.canvas.draw(); lx = t.get_window_extent().transformed(ax.transData.inverted()).x1 + 0.45
    tiles = [(f"{round(SP['all candidates']['single-site']['pct'])}% vs {round(SP['all candidates']['multi-site']['pct'])}%", "single-site vs multi-site fixes written", WRITTEN),
             (f"+{B['added_by_selection']} tasks", "added by selection, none lost", SELECT),
             (f"{round(SP['five agent runs only']['single-site']['pct'])}% vs {round(SP['five agent runs only']['multi-site']['pct'])}%", "the same split in the agents' own patches", AGENT)]
    for i, (big, small, col) in enumerate(tiles):
        tx = 0.7 + i * 3.6
        ax.add_patch(Rectangle((tx, 1.05), 3.35, 1.3, facecolor="#fffefb", edgecolor="#e4ded2", lw=1))
        ax.add_patch(Rectangle((tx, 2.31), 3.35, 0.05, facecolor=col, edgecolor="none"))
        ax.text(tx + 0.2, 1.88, big, fontsize=24, color=INK, ha="left", va="center", **BOLD)
        ax.text(tx + 0.2, 1.35, small, fontsize=11, color=INK2, ha="left", va="center")
    ax.text(0.7, 0.5, "gemma4-editwall.harshpatel.live     444 verified tasks,  13,829 graded candidate patches,  paper, code and data",
            fontsize=12, color=MUTED, ha="left", va="center")
    fig.savefig(out / "cover.png", dpi=200, facecolor=BG); plt.close(fig); print("wrote cover")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(R / "data")); ap.add_argument("--out", default=str(R / "paper/figures"))
    ap.add_argument("--site", default=str(R / "docs/img"))
    a = ap.parse_args()
    out, site = Path(a.out), (Path(a.site) if a.site else None)
    fig_budget(out, site); fig_testbed(out, site); fig_ers(out, site); fig_example(out, site, a.data); fig_social(out)


if __name__ == "__main__":
    main()
