#!/usr/bin/env python3
"""Check the website (docs/) against the paper's result files. Standard library only.

  1. docs/data/*.js agree with paper/results/budget.json and ft_mechanism.json, and the per-task cells and selection bits
     recount to the same totals (error budget, CodeT 30/16, oracle 37/31, single-/multi-site written shares, ...).
  2. The headline numbers the page's prose relies on still hold in the result files.
  3. Every number marked data-k="path" in docs/index.html equals the generated value at that path, the key ones are present,
     and the numbers that follow the model switch (data-m) resolve for both models.
  4. Local assets referenced by the page exist, CNAME is right, the page stays under 1 MB, and no local path or private note leaks.

Usage: python3 scripts/site/check_site.py     (exit status 1 on any failure)
"""
import json, re, sys
from html.parser import HTMLParser
from pathlib import Path

R = Path(__file__).resolve().parents[2]
DOCS, RES = R / "docs", R / "paper" / "results"
HOST = "gemma4-editwall.harshpatel.live"
FAIL = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def load_js(name):
    t = (DOCS / "data" / name).read_text(encoding="utf-8")
    return json.loads(t[t.index("= ") + 2:t.rstrip().rindex(";")])


def at(obj, path):
    for k in path.split("."):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


B = json.loads((RES / "budget.json").read_text())
FT = json.loads((RES / "ft_mechanism.json").read_text())
N, S, E = load_js("numbers.js"), load_js("select.js"), load_js("example.js")
POOLS = {"E4B": "ers_e4b_v6", "E2B": "ers_e2b_v7"}
SINGLE, MULTI = "single-site fix (one block, one file)", "multi-site fix (several blocks or files)"

# --- 2. the paper's headline numbers, as the page states them, still hold in the result files
EXPECT = {"E4B": dict(agent=23, added=7, wnp=7, never=63, codet=30, oracle=37, single=57, multi=18),
          "E2B": dict(agent=8, added=8, wnp=15, never=69, codet=16, oracle=31, single=53, multi=10)}
for m, x in EXPECT.items():
    s = B["structure"][m]; p = B["pools"][POOLS[m]]["full"]
    got = dict(agent=s["all"]["agent"], added=s["all"]["added_by_selection"], wnp=s["all"]["written_not_picked"], never=s["all"]["never_written"],
               codet=p["picked"], oracle=p["oracle"], single=round(100 * s[SINGLE]["written"] / s[SINGLE]["tasks"]),
               multi=round(100 * s[MULTI]["written"] / s[MULTI]["tasks"]))
    check(got == x, f"{m} budget {got['agent']}/+{got['added']}/{got['wnp']}/{got['never']}, CodeT {got['codet']}, oracle {got['oracle']}, "
          f"single {got['single']}% vs multi {got['multi']}% (budget.json)")
tr = B["train_reference_site"]
check((round(100 * tr[SINGLE]["written"] / tr[SINGLE]["tasks"]), round(100 * tr[MULTI]["written"] / tr[MULTI]["tasks"]), tr["all"]["tasks"]) == (62, 17, 344),
      "training split: single 62% vs multi 17% of 344 tasks (budget.json)")
check(B["find"]["E4B"]["site"]["overlaps the reference fix"] == 61 and B["find"]["E2B"]["site"]["overlaps the reference fix"] == 50,
      "resampling site overlaps the reference fix on 61 (E4B) / 50 (E2B) of 100 (budget.json)")

# --- 1. generated data vs the result files
for m, run in POOLS.items():
    b = N["budget"][m]; s = B["structure"][m]
    check((b["agent"], b["added"], b["written_not_picked"], b["never"]) == (s["all"]["agent"], s["all"]["added_by_selection"], s["all"]["written_not_picked"], s["all"]["never_written"]),
          f"numbers.js {m} budget matches budget.json")
    cats = [c["cat"] for c in b["cells"]]
    rec = (cats.count("solved") + cats.count("dropped"), cats.count("added") - cats.count("dropped"), cats.count("written") + cats.count("dropped"), cats.count("never"))
    check(len(cats) == 100 and rec == (b["agent"], b["added"], b["written_not_picked"], b["never"]), f"numbers.js {m}: 100 per-task cells recount to the budget {rec}")
    for k, name in (("single", SINGLE), ("multi", MULTI)):
        sub = [c for c in b["cells"] if c["single"] == (k == "single")]
        w = sum(c["cat"] != "never" for c in sub)
        check((len(sub), w, b["split"][k]["pct"]) == (s[name]["tasks"], s[name]["written"], round(100 * s[name]["written"] / s[name]["tasks"])),
              f"numbers.js {m} {k}-site: {w} of {len(sub)} written ({b['split'][k]['pct']}%)")
    P = S["pools"][m]
    for src, key in (("all", "full"), ("resampled", "resampled_only"), ("agentruns", "agent_runs_only")):
        ref = B["pools"][run][key]; row = P["src"][src]
        got = (row["agent"].count("1"), row["codet"].count("1"), row["oracle"].count("1"))
        check(got == (ref["agent"], ref["picked"], ref["oracle"]), f"select.js {m} {src}: agent/CodeT/oracle {got} match budget.json")
    for rule in ("full", "combo", "kimi", "mbr"):
        check(P["src"]["all"][rule].count("1") == B["rules"][m][rule]["picked"], f"select.js {m} rule {rule}: {B['rules'][m][rule]['picked']}")
    a, c = P["src"]["all"]["agent"], P["src"]["all"]["codet"]
    g = sum(x == "0" and y == "1" for x, y in zip(a, c)); l = sum(x == "1" and y == "0" for x, y in zip(a, c))
    check((g, l) == (B["pools"][run]["full"]["gained"], B["pools"][run]["full"]["lost"]), f"select.js {m}: CodeT +{g}/-{l} against the agent")
    f = B["find"][m]
    check((N["find"][m]["overlap"], N["find"][m]["agent_site"], N["find"][m]["reference_site"], N["find"][m]["tasks"]) ==
          (f["site"]["overlaps the reference fix"], f["reference_site"]["agent_site"], f["reference_site"]["reference_site"], f["reference_site"]["tasks"]), f"numbers.js {m} find matches budget.json")
runs = ["ers_e4b_ft_gold", "ers_e4b_ft_sd_nothink", "ers_e4b_ft_sd_think", "ers_e4b_ft_dpo"]
bases = ["ers_e4b_ft_base_nothink", "ers_e4b_ft_base_nothink", "ers_e4b_ft_base_think", "ers_e4b_ft_base_think"]
check([(x["share_base"], x["share_arm"]) for x in N["ft"]] == [(FT["runs"][b_]["correct_pct_of_sampled"], FT["runs"][r_]["correct_pct_of_sampled"]) for b_, r_ in zip(bases, runs)],
      "numbers.js fine-tuning shares match ft_mechanism.json")
check([(x["written_base"], x["written_arm"]) for x in N["ft"]] == [(27, 22), (27, 24), (30, 29), (30, 27)], "fine-tuning tasks written 27->22, 27->24, 30->29, 30->27 (records)")
check(N["counts"]["distinct_patches"] == B["counts"]["distinct_patches"] == 13829, "13,829 distinct graded patches")
check((E["id"], E["n_correct"] > 0, E["valid_tests"], E["picks"]["codet"]["ok"]) == ("click_2680", True, 0, False), "worked example: written, no valid test, CodeT misses")


# --- 3. numbers in the page
class Page(HTMLParser):
    def __init__(self):
        super().__init__(); self.k = []; self.m = []; self.stack = []; self.refs = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for x in ("src", "href"):
            if a.get(x):
                self.refs.append(a[x])
        if "data-k" in a:
            self.stack.append([a["data-k"], ""])
        if "data-m" in a:
            self.m.append((a.get("data-k"), a["data-m"]))

    def handle_data(self, d):
        for s in self.stack:
            s[1] += d

    def handle_endtag(self, tag):
        if self.stack and tag == "span":
            self.k.append(tuple(self.stack.pop()))


html = (DOCS / "index.html").read_text(encoding="utf-8")
pg = Page(); pg.feed(html)
bad = [(k, v, at(N, k)) for k, v in pg.k if float(v.replace(",", "")) != float(at(N, k))]
check(not bad, f"{len(pg.k)} data-k numbers in index.html equal the generated data" + (f": {bad}" if bad else ""))
# numbers that follow the model switch: data-m="a.$.b" must be the E4B path in data-k and must resolve for E2B too
badm = [(k, m) for k, m in pg.m if k != m.replace("$", "E4B") or not isinstance(at(N, m.replace("$", "E2B")), (int, float))]
check(not badm, f"{len(pg.m)} data-m numbers switch between E4B and E2B" + (f": {badm}" if badm else ""))
need = ["budget.$.agent", "budget.$.added", "budget.$.written_not_picked", "budget.$.never", "pools.$.codet", "pools.$.oracle",
        "budget.$.split.single.pct", "budget.$.split.multi.pct", "agentsplit.$.single.pct", "agentsplit.$.multi.pct",
        "find.$.overlap", "find.$.agent_site", "find.$.reference_site"]
have = {m for _, m in pg.m} | {k for k, _ in pg.k}
miss = [k for k in need + ["train.single.pct", "train.multi.pct", "counts.distinct_patches"] if k not in have]
check(not miss, "index.html marks every key number" + (f" (missing {miss})" if miss else ""))
# the write widget's "five agent runs only" view recounts to the paper's agent-run split (site_split.json)
for m_ in POOLS:
    P = S["pools"][m_]
    for key, bit in (("single", "1"), ("multi", "0")):
        idx = [i for i in range(100) if P["single"][i] == bit]; w = sum(P["src"]["agentruns"]["oracle"][i] == "1" for i in idx)
        check((w, len(idx)) == (N["agentsplit"][m_][key]["written"], N["agentsplit"][m_][key]["tasks"]), f"select.js {m_} agent runs, {key}-site: {w} of {len(idx)} written")
words = len(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|noscript|pre)[\s\S]*?</\1>", " ", html[html.index("<body>"):])).split())
check(words < 1000, f"the page stays a short summary: {words} words of static text (< 1000)")

# --- 4. assets, host, weight, leaks
local = sorted({re.split(r"[#?]", r)[0] for r in pg.refs if not re.match(r"^(https?:|mailto:|data:|#)", r) and re.split(r"[#?]", r)[0]})
missing = [r for r in local if not (DOCS / r).exists()]
check(missing in ([], ["paper.pdf"]), f"local assets exist: {local}" + (f" (missing {missing})" if missing else ""))
if missing == ["paper.pdf"]:
    print("note paper.pdf is linked but not yet copied into docs/")
check((DOCS / "CNAME").read_text().strip() == HOST, f"docs/CNAME is {HOST}")
weight = sum((DOCS / r).stat().st_size for r in local if (DOCS / r).exists() and r != "paper.pdf") + (DOCS / "index.html").stat().st_size
check(weight < 1_000_000, f"page weight without web fonts: {weight:,} bytes (< 1 MB)")
leaks = []
for f in DOCS.rglob("*"):
    if f.is_file() and f.suffix in (".html", ".js", ".css", ".txt", ".md", "") :
        t = f.read_text(encoding="utf-8", errors="ignore")
        for pat in (r"/mnt/", r"\b[A-Z]:\\[A-Za-z]", r"/home/", r"\baws\b", r"\bs3://", r"\bec2\b", r"\breviewer", r"\bjudge", r"main track"):
            if re.search(pat, t, re.I):
                leaks.append((f.name, pat))
check(not leaks, "no local paths, cloud or review notes in docs/" + (f": {leaks}" if leaks else ""))

print(f"\n{'FAILED: ' + str(len(FAIL)) + ' check(s)' if FAIL else 'all checks passed'}")
sys.exit(1 if FAIL else 0)
