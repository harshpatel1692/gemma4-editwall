"""locate: rank the functions/classes of a Python repo against an issue text (BM25 over names, docstrings, code).

Offline and stdlib-only (ast, re, math, subprocess for `git ls-files`), so it runs inside the competition sandbox.
Usage in the sandbox:  locate "issue text or keywords"   [--tests] [--top N]
                       locate --file /tmp/issue.txt
Prints the top N definitions as `path:start-end  qualified.name  score`, then the top files.

Each indexed unit is a function/method (with its comments), a class header (signature, docstring, class-level
assignments) or a module's top-level code (constants, regexes, imports). Query terms come from the issue text;
identifiers written like code (snake_case, CamelCase, dotted, `backticked`) get extra weight, and quoted strings
(error messages) get an exact-substring bonus.
"""

from __future__ import annotations

import ast
import math
import os
import re
import subprocess
import sys
from collections import Counter

STOP = set("""
a an and are as at be been but by can could did do does doing done for from had has have having he her here his how
i if in into is it its itself just let like may me might more most must my no not now of on once only or other our out
over own same she should so some such than that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your also via using use used
get gets got set sets new old one two any all each both few many much make makes made way want wants need needs
issue issues bug bugs fix fixes fixed fixing error errors problem problems expected actual behavior behaviour work works
working case cases example examples test tests code version python please thanks currently instead return returns
self cls none true false def class import from pass raise lambda yield async await try except finally else elif
""".split())
TEST_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
SKIP_RE = re.compile(r"(^|/)(\.git|build|dist|site-packages|node_modules|\.tox|\.venv|venv)/")
WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Rarely where a fix goes: down-weighted (not excluded; docs examples are sometimes the target).
AUX_RE = re.compile(r"^(scripts?|examples?|benchmarks?|docs?|tools|\.github|bin)/")
AUX_WEIGHT = 0.4


def clean_issue(text: str) -> str:
    """Drop URLs (their words match scripts/examples that contain the same links) and markdown checkboxes."""
    text = URL_RE.sub(" ", text)
    text = re.sub(r"^\s*[-*]\s*\[[ xX]\].*$", " ", text, flags=re.M)
    return text


def split_ident(tok: str) -> list[str]:
    """`parse_HTTPHeader_v2` -> ['parse', 'http', 'header', 'v2'] (plus the whole lowercased identifier)."""
    parts = []
    for p in tok.split("_"):
        parts += re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+|[A-Z]+", p)
    out = [p.lower() for p in parts if len(p) >= 2]
    whole = tok.lower().strip("_")
    if ("_" in tok.strip("_") or len(out) > 1) and len(whole) >= 3:
        out.append(whole)
    return out


def tokens(text: str) -> list[str]:
    out = []
    for w in WORD_RE.findall(text):
        for t in split_ident(w):
            if t not in STOP and not t.isdigit():
                out.append(t)
    return out


def code_idents(text: str) -> set[str]:
    """Identifiers written like code in the issue: backticked, snake_case, CamelCase, dotted paths, calls."""
    found = set()
    for m in re.findall(r"`([^`]{2,80})`", text):
        found |= set(WORD_RE.findall(m))
    for w in WORD_RE.findall(text):
        if "_" in w.strip("_") or re.search(r"[a-z][A-Z]", w) or re.match(r"[A-Z][a-z]+[A-Z]", w):
            found.add(w)
    for m in re.findall(r"\b([A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)+)", text):
        found |= set(m.split("."))
    for m in re.findall(r"\b([A-Za-z_]\w*)\(", text):
        found.add(m)
    return {f for f in found if len(f) >= 3 and f.lower() not in STOP}


def quoted_strings(text: str) -> list[str]:
    qs = re.findall(r'"([^"\n]{12,120})"', text) + re.findall(r"'([^'\n]{12,120})'", text)
    return [q.strip() for q in qs if len(q.split()) >= 2]


class Unit:
    __slots__ = ("path", "qual", "start", "end", "kind", "name_toks", "body", "tf", "length", "raw")

    def __init__(self, path, qual, start, end, kind, name_toks, body_text, raw):
        self.path, self.qual, self.start, self.end, self.kind = path, qual, start, end, kind
        self.name_toks = name_toks
        body = tokens(body_text)
        # name and path tokens count three times: a function called `clear_meta` is about "meta"
        path_toks = tokens(path.replace("/", " ").replace(".py", ""))
        allt = body + name_toks * 3 + path_toks
        self.tf = Counter(allt)
        self.length = len(allt)
        self.raw = raw


def index_file(path: str, src: str) -> list[Unit]:
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    lines = src.splitlines()
    units: list[Unit] = []
    mod = path[:-3].replace("/", ".")

    def seg(a: int, b: int) -> str:
        return "\n".join(lines[a - 1:b])

    def visit(node, prefix: str, depth: int) -> None:
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = min([d.lineno for d in ch.decorator_list] + [ch.lineno])
                q = f"{prefix}.{ch.name}" if prefix else ch.name
                text = seg(start, ch.end_lineno)
                units.append(Unit(path, q, start, ch.end_lineno, "def", split_ident(ch.name), text, text))
                if depth < 3:
                    visit(ch, q, depth + 1)
            elif isinstance(ch, ast.ClassDef):
                start = min([d.lineno for d in ch.decorator_list] + [ch.lineno])
                q = f"{prefix}.{ch.name}" if prefix else ch.name
                # class unit: header + docstring + class-level statements that are not methods
                own = [seg(start, ch.body[0].lineno - 1 if ch.body else ch.end_lineno)]
                for st in ch.body:
                    if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        own.append(seg(st.lineno, st.end_lineno))
                text = "\n".join(own)
                units.append(Unit(path, q, start, ch.end_lineno, "class", split_ident(ch.name), text, text))
                if depth < 3:
                    visit(ch, q, depth + 1)

    visit(tree, "", 0)
    top = [st for st in tree.body if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if top:
        text = "\n".join(seg(st.lineno, st.end_lineno) for st in top)
        units.append(Unit(path, "<module>", top[0].lineno, top[-1].end_lineno, "module",
                          split_ident(os.path.basename(path)[:-3]), text, text))
    return units


def list_py(root: str, include_tests: bool) -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "*.py"], cwd=root, capture_output=True, text=True).stdout.split()
    except OSError:
        out = []
    if not out:
        out = []
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if not x.startswith(".")]
            out += [os.path.relpath(os.path.join(d, f), root) for f in files if f.endswith(".py")]
    return [p for p in out if not SKIP_RE.search(p) and (include_tests or not TEST_RE.search(p))]


def build_index(root: str, include_tests: bool = False, files: dict[str, str] | None = None) -> list[Unit]:
    units: list[Unit] = []
    if files is None:
        files = {}
        for p in list_py(root, include_tests):
            try:
                with open(os.path.join(root, p), encoding="utf-8", errors="replace") as f:
                    files[p] = f.read()
            except OSError:
                pass
    for p, src in files.items():
        if not include_tests and TEST_RE.search(p):
            continue
        units += index_file(p, src)
    return units


def rank(units: list[Unit], issue: str, k1: float = 1.2, b: float = 0.75) -> list[tuple[float, Unit]]:
    if not units:
        return []
    issue = clean_issue(issue)
    q = Counter(tokens(issue))
    idents = code_idents(issue)
    for ident in idents:  # code-like identifiers weigh double
        for t in split_ident(ident):
            if t not in STOP:
                q[t] += 1
    quotes = quoted_strings(issue)
    n = len(units)
    avg = sum(u.length for u in units) / n
    df = Counter()
    for u in units:
        df.update(u.tf.keys())
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in q if df[t]}
    ident_low = {i.lower() for i in idents}
    scored = []
    for u in units:
        s = 0.0
        for t, qw in q.items():
            f = u.tf.get(t)
            if f:
                s += idf[t] * (f * (k1 + 1)) / (f + k1 * (1 - b + b * u.length / avg)) * (1 + math.log(qw))
        if s <= 0:
            continue
        last = u.qual.split(".")[-1].lower()
        if last in ident_low:  # the issue names this definition
            s *= 1.6
        if any(qs in u.raw for qs in quotes):  # exact error message / string from the issue
            s *= 1.5
        if AUX_RE.search(u.path):
            s *= AUX_WEIGHT
        scored.append((s, u))
    scored.sort(key=lambda x: -x[0])
    return scored


def main(argv: list[str]) -> int:
    include_tests = "--tests" in argv
    top = 10
    args = [a for a in argv if a != "--tests"]
    if "--top" in args:
        i = args.index("--top")
        top = int(args[i + 1])
        del args[i:i + 2]
    if "--file" in args:
        i = args.index("--file")
        issue = open(args[i + 1], encoding="utf-8", errors="replace").read()
    else:
        issue = " ".join(args)
    if not issue.strip():
        print('usage: locate "issue text or keywords" [--tests] [--top N]   |   locate --file /tmp/issue.txt')
        return 1
    units = build_index(".", include_tests)
    res = rank(units, issue)
    if not res:
        print("no matching definitions; try other words from the issue")
        return 0
    print(f"top {min(top, len(res))} of {len(units)} definitions for the issue text:")
    for s, u in res[:top]:
        print(f"  {u.path}:{u.start}-{u.end}  {u.qual}  ({s:.1f})")
    files = Counter()
    for s, u in res[:40]:
        files[u.path] += s
    print("top files: " + ", ".join(p for p, _ in files.most_common(5)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
