#!/usr/bin/env python3
"""Make a bundle variant from a base bundle (default: the public Budget-Fit bundle) for small-model ablations.

Usage: python3 -I scripts/paper/make_variant.py BASE OUT --model gemma-4-e4b-it-qat-w4a16-ct
         [--thinking N] [--no-graph-tools] [--minutes M] [--calls C] [--temperature T] [--locate]
--locate adds a one-file skill exposing tools/locate.py (offline BM25 localization), run via run_skill_script.
"""
import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GRAPH_TOOLS = ("get_code_neighbors", "search_similar_code", "get_code_subgraph")

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("--model", required=True)
ap.add_argument("--thinking", type=int); ap.add_argument("--no-graph-tools", action="store_true")
ap.add_argument("--minutes", type=int); ap.add_argument("--calls", type=int); ap.add_argument("--temperature", type=float)
ap.add_argument("--locate", action="store_true")
a = ap.parse_args()
out = Path(a.out)
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(a.base, out, ignore=shutil.ignore_patterns("__pycache__"))
ag = (out / "agent.yaml").read_text()
ag = re.sub(r"^model: .*$", f"model: {a.model}", ag, flags=re.M)
if a.no_graph_tools:
    ag = "".join(l for l in ag.splitlines(True) if l.strip().lstrip("- ") not in GRAPH_TOOLS)
if a.locate:  # one-command skill: setup installs `locate` (tools/locate.py, stdlib BM25) next to the sandbox python
    sk = out / "skills" / "locate"
    (sk / "scripts").mkdir(parents=True, exist_ok=True)
    src = (ROOT / "tools" / "locate.py").read_text()
    (sk / "scripts" / "setup.py").write_text(
        "import os, stat, sys\nSRC = " + repr(src) + "\n"
        "b = os.path.dirname(sys.executable)\n"
        "b = b if os.access(b, os.W_OK) else os.path.join(os.environ.get('TMPDIR') or '/tmp', 'locate_bin')\n"
        "os.makedirs(b, exist_ok=True); p = os.path.join(b, 'locate')\n"
        "open(p, 'w').write('#!' + sys.executable + '\\n' + SRC)\n"
        "os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)\nprint('installed', p)\n")
    (sk / "SKILL.md").write_text(
        "---\nname: locate\ndescription: Offline BM25 code search that ranks the functions and classes most related "
        "to the issue. Run scripts/setup.py once at the start of the task.\n---\n\n# locate\n\n"
        "Run once, as your first action:\n\n    run_skill_script(skill_name=\"locate\", file_path=\"scripts/setup.py\")\n\n"
        "Then call it with run_command (it is a shell command, not a tool): `locate \"issue title and key identifiers\"` "
        "prints ranked file:lines for the most relevant definitions. Read the top hits before editing.\n")
    if "skills:" not in ag:
        ag += "skills:\n  - skills/locate\n"
    pr = out / "prompts" / "system.md"
    pr.write_text(pr.read_text() + "\n\nFirst action: run_skill_script(skill_name=\"locate\", file_path=\"scripts/setup.py\"); "
                  "then run `locate \"<issue keywords>\"` with run_command to find where to look.\n")
(out / "agent.yaml").write_text(ag)
samp = out / "configs" / "sampling.yaml"
s = samp.read_text()
if a.thinking is not None:
    s = re.sub(r"thinking_budget: \d+", f"thinking_budget: {a.thinking}", s)
    if a.thinking == 0:
        s = re.sub(r"include_thoughts: true", "include_thoughts: false", s)
if a.temperature is not None:
    s = re.sub(r"^temperature: .*$", f"temperature: {a.temperature}", s, flags=re.M)
samp.write_text(s)
ev = out / "eval_config.yaml"
e = ev.read_text()
if a.minutes:
    e = re.sub(r"max_time_minutes: \d+", f"max_time_minutes: {a.minutes}", e)
if a.calls:
    e = re.sub(r"max_tool_calls: \d+", f"max_tool_calls: {a.calls}", e)
ev.write_text(e)
print(f"variant {out}: model={a.model} thinking={a.thinking} graph_tools={not a.no_graph_tools} locate={a.locate}")
