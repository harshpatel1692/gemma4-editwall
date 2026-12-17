#!/usr/bin/env python3
"""Do ERS gains come from 'leaky' issue statements (text that restates the fix)? Flag a task if its problem statement
contains a non-trivial added line of the gold patch, or an identifier/literal that the gold patch introduces (absent from
the base code region). Compare agent vs ERS (CodeT) on flagged vs unflagged tasks, paired.
Usage: python3 -I scripts/paper/leak_check.py"""
import glob, json, math, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; G = R / "runs/paper/grid"
sys.path.insert(0, str(R / "scripts/paper")); import ers  # noqa: E402
rows = {json.loads(l)["instance_id"]: json.loads(l) for f in glob.glob(str(R / "tasks/pools/*/verified.jsonl")) for l in open(f)}
ids = (R / "infra/aws/paper/tasksets/pool100.txt").read_text().split()
STOP = set("self return import from None True False class def assert raise value values name names data type args kwargs result".split())
def leak(r):
    st = r["problem_statement"]
    added = [l[1:].strip() for l in r["patch"].splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = "\n".join(l[1:] for l in r["patch"].splitlines() if l.startswith("-") and not l.startswith("---"))
    for a in added:
        if len(a) >= 12 and a in st:
            return "added line in statement"
    toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]{3,}|\"[^\"]{4,}\"|'[^']{4,}'", "\n".join(added)))
    ticked = set(re.findall(r"`([^`]+)`", st))
    def code_like(t):  # plain English words ("before", "optional") are not evidence of a leaked fix
        b = t.strip(chr(34) + chr(39))
        return (t[:1] in "\"'" or "_" in b or "." in b.strip(".") or re.search(r"[a-z][A-Z]", b) is not None
                or any(b in x for x in ticked))
    new = {t for t in toks if t not in removed and t not in STOP and code_like(t)}
    hit = sorted(t for t in new if re.search(rf"(?<![A-Za-z0-9_]){re.escape(t.strip(chr(34)+chr(39)))}(?![A-Za-z0-9_])", st))
    return f"new token in statement: {hit[0]}" if hit else ""
def sign_p(b, c):
    n = b + c; k = min(b, c); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
flag = {i: leak(rows[i]) for i in ids}
print("leak-flagged:", sum(bool(v) for v in flag.values()), "/ 100")
out = {}
for m in ("e2b", "e4b"):
    S = {json.load(open(p))["instance_id"]: json.load(open(p)) for p in glob.glob(str(G / f"ers_{m}_v4/sel/*.json"))}
    for grp in ("flagged", "unflagged"):
        sub = [i for i in ids if i in S and (bool(flag[i]) == (grp == "flagged"))]
        a = [any(c["label"] == "agent" and c.get("resolved") for c in S[i]["cands"]) for i in sub]
        e = [next((c.get("resolved", False) for c in S[i]["cands"] if c["label"] == ers.choose(S[i], "codet")), False) for i in sub]
        lost = sum(x and not y for x, y in zip(a, e)); gain = sum(y and not x for x, y in zip(a, e))
        out[f"{m}_{grp}"] = dict(n=len(sub), agent=sum(a), ers=sum(e), lost=lost, gained=gain, p=round(sign_p(lost, gain), 4))
        print(f"{m} {grp:9s} n={len(sub):3d} agent {sum(a):2d} ({100*sum(a)/len(sub):.0f}%) -> ERS {sum(e):2d} ({100*sum(e)/len(sub):.0f}%) | gained {gain} lost {lost} p={sign_p(lost, gain):.3f}")
(R / "paper/results/leak_check.json").write_text(json.dumps({"flags": flag, "results": out}, indent=1))
