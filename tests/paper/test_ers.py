"""Unit tests for the ERS pipeline (scripts/paper/ers.py): edit parsing/applying, patch generation (checked with real
`git apply`), pytest-output parsing, the related-test gate, selection rules (no hidden-test leakage) and candidate labels.
Run: .venv/bin/python -m pytest -q tests/paper"""
import copy
import random
import subprocess
import sys
from pathlib import Path

import pytest

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper"))
import ers  # noqa: E402


# ----------------------------------------------------------------------------------------------- git round trips
def git_apply(tmp_path, src: str, patch: str, path="pkg/m.py") -> str:
    """Apply `patch` to a repo holding `src` at `path` with real git; return the new file text."""
    repo = tmp_path / "repo"
    (repo / Path(path).parent).mkdir(parents=True, exist_ok=True)
    (repo / path).write_bytes(src.encode())
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (tmp_path / "p.patch").write_text(patch)
    r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(tmp_path / "p.patch")], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + "\n" + patch
    return (repo / path).read_bytes().decode()


SRC = "import os\n\n\ndef f(x):\n    if x:\n        return 1\n    return 2\n\n\ndef g():\n    return 3\n"


@pytest.mark.parametrize("src", [SRC, SRC.rstrip("\n"), SRC.rstrip("\n") + "\n\n"])
@pytest.mark.parametrize("start,end,new", [
    (4, 7, "def f(x):\n    if x:\n        return 10\n    return 2"),      # middle region
    (10, 11, "def g():\n    return 30"),                                 # region at EOF
    (11, 11, "    return 30"),                                           # last line only
    (1, 1, "import os\nimport sys"),                                     # first line, insertion
    (5, 6, ""),                                                          # deletion
])
def test_make_patch_applies_with_git(tmp_path, src, start, end, new):
    lines = ers.src_lines(src)
    if end > len(lines):
        pytest.skip("region beyond file")
    patch = ers.make_patch("pkg/m.py", src, start, end, new)
    got = git_apply(tmp_path, src, patch)
    want_lines = lines[: start - 1] + ers.src_lines(new) + lines[end:]
    assert ers.src_lines(got) == want_lines
    # the final-newline state of the file is preserved
    assert got.endswith("\n") == src.endswith("\n")


def test_make_patch_noop_is_empty():
    assert ers.make_patch("a.py", SRC, 4, 7, "\n".join(ers.src_lines(SRC)[3:7])) == ""


def test_src_lines_matches_git_not_splitlines():
    s = "a = 1\n\x0c\ndef h():\n    pass\n"
    assert ers.src_lines(s) == ["a = 1", "\x0c", "def h():", "    pass"]
    assert len(s.splitlines()) == 5  # the old behaviour: form feed starts an extra line and shifts numbers
    assert ers.src_lines("x") == ["x"] and ers.src_lines("x\n") == ["x"] and ers.src_lines("") == []


def test_make_patch_form_feed_file(tmp_path):
    src = "a = 1\n\x0c\ndef h():\n    return 1\n"
    patch = ers.make_patch("pkg/m.py", src, 3, 4, "def h():\n    return 2")
    assert git_apply(tmp_path, src, patch) == "a = 1\n\x0c\ndef h():\n    return 2\n"


# ------------------------------------------------------------------------------------------- parse / apply edits
def sr(old, new):
    return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE"


def test_parse_edits_variants():
    assert ers.parse_edits(sr("a", "b")) == [("a", "b")]
    assert ers.parse_edits(sr("a", "b") + "\n" + sr("c", "")) == [("a", "b"), ("c", "")]
    assert ers.parse_edits("<<<<<<<SEARCH\na\n=======\nb\n>>>>>>>REPLACE") == [("a", "b")]
    assert ers.parse_edits("no edits here") == []


REGION = "def f(x):\n    y = 1\n    x = 10\n    if x:\n        return y\n    return x"


def test_apply_exact():
    assert ers.apply_edits(REGION, [("    y = 1", "    y = 2")]) == REGION.replace("y = 1", "y = 2")


def test_apply_no_substring_inside_line():
    # "x = 1" must not match inside "x = 10" (old behaviour produced "x = 20")
    assert ers.apply_edits(REGION, [("x = 1", "x = 2")]) is None


def test_apply_missing_indent_is_rebased():
    assert ers.apply_edits(REGION, [("y = 1", "y = 2\nz = 3")]) == REGION.replace("    y = 1", "    y = 2\n    z = 3")


def test_apply_first_line_unindented_rest_indented():
    # model dropped the indentation of the first SEARCH line only; the majority offset is 0
    old = "y = 1\n    x = 10"
    new = "    y = 2\n    x = 11"
    assert ers.apply_edits(REGION, [(old, new)]) == REGION.replace("y = 1\n    x = 10", "y = 2\n    x = 11")


def test_apply_over_indented_search():
    old = "        if x:\n            return y"
    new = "        if x is not None:\n            return y"
    assert ers.apply_edits(REGION, [(old, new)]) == REGION.replace("    if x:", "    if x is not None:")


def test_apply_relative_indent_preserved():
    old = "if x:\n    return y"            # region has these at 4/8; model wrote 0/4
    new = "if x:\n    y += 1\n    return y\nreturn 0"
    got = ers.apply_edits(REGION, [(old, new)])
    assert got == "def f(x):\n    y = 1\n    x = 10\n    if x:\n        y += 1\n        return y\n    return 0\n    return x"
    compile(got, "r", "exec")


def test_apply_ambiguous_and_missing():
    r = "a = 1\nb = 2\na = 1"
    assert ers.apply_edits(r, [("a = 1", "a = 3")]) is None
    assert ers.apply_edits(r, [("c = 1", "c = 3")]) is None
    assert ers.apply_edits(r, [("", "c = 3")]) is None


def test_apply_deletion_and_blank_lines_inside():
    r = "def f():\n    a = 1\n\n    b = 2\n    return a"
    assert ers.apply_edits(r, [("    a = 1\n    b = 2", "    a = 1")]) == "def f():\n    a = 1\n    return a"
    assert ers.apply_edits(r, [("    b = 2", "")]) == "def f():\n    a = 1\n\n\n    return a"


def test_apply_tabs_vs_spaces_refused():
    r = "def f():\n\treturn 1"
    assert ers.apply_edits(r, [("    return 1", "    return 2")]) is None


def test_candidate_region_full_rewrite_and_garbage():
    region = "    def m(self):\n        return 1"
    raw = "```python\ndef m(self):\n    return 2\n```"
    assert ers.candidate_region(raw, region) == "    def m(self):\n        return 2"
    assert ers.candidate_region("```python\ndef other():\n    pass\n```", region) is None
    assert ers.candidate_region("I think the fix is...", region) is None


# ------------------------------------------------------------------------------------------- pytest output parsing
def test_pytest_counts():
    assert ers.pytest_counts("PASSED t.py::a\nFAILED t.py::b\n3 passed, 1 failed, 2 errors in 0.51s") == (3, 3)
    assert ers.pytest_counts("ERROR tests/test_m.py\n1 error in 0.30s") == (0, 1)
    assert ers.pytest_counts("PASSED a.py::test_x\n1 passed in 0.01s") == (1, 0)
    assert ers.pytest_counts("") == (0, 0)
    # a test id that contains "2 passed" must not be counted; only the final summary line is
    assert ers.pytest_counts("PASSED t.py::test_x[2 passed]\n1 passed in 0.1s") == (1, 0)


def test_parse_repro_files_and_collisions():
    out = "\n".join([
        "/tmp/ers/test_ers_2.py:5: AssertionError: nope",
        "PASSED ../tmp/ers/test_ers_0.py::test_ok",
        "PASSED ../tmp/ers/test_ers_11.py::test_ok",
        "FAILED ../tmp/ers/test_ers_2.py::test_f - AssertionError: nope",
        "ERROR ../tmp/ers/test_ers_1.py",
        "PASSED ../tmp/ers/test_ers_3.py::test_a",
        "FAILED ../tmp/ers/test_ers_3.py::test_b",
        "1 failed, 3 passed, 1 error in 0.3s"])
    r = ers.parse_repro(out, 12)
    assert [x[0] for x in r][:4] == [True, False, False, False]
    assert r[11][0] is True          # test_ers_11 passed; must not be confused with test_ers_1
    assert r[1][0] is False          # collection error
    assert r[5][0] is False          # never mentioned (not collected / killed): failed
    assert r[2][1].startswith("FAIL:") and "AssertionError" in r[2][1]


def test_parse_repro_real_pytest(tmp_path):
    """Run real pytest on a mix of passing, failing and uncollectable files with the production flags."""
    d = tmp_path / "ers"; d.mkdir()
    (d / "test_ers_0.py").write_text("def test_ok():\n    assert 1\n")
    (d / "test_ers_1.py").write_text("import nonexistent_mod_xyz\ndef test_x():\n    assert 1\n")
    (d / "test_ers_2.py").write_text("def test_f():\n    assert 0, 'nope'\n")
    (d / "test_ers_11.py").write_text("def test_ok():\n    assert 1\n")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rpfE", "--tb=line", "-p", "no:cacheprovider",
                          "--continue-on-collection-errors", str(d)], capture_output=True, text=True, cwd=tmp_path).stdout
    r = ers.parse_repro(out, 12)
    assert [x[0] for x in r[:3]] == [True, False, False] and r[11][0] is True
    assert ers.pytest_counts(out) == (2, 2)


def test_parse_repro_without_continue_flag_is_what_broke(tmp_path):
    """Documents the v1 bug: without --continue-on-collection-errors nothing runs and every file reads failed."""
    d = tmp_path / "ers"; d.mkdir()
    (d / "test_ers_0.py").write_text("def test_ok():\n    assert 1\n")
    (d / "test_ers_1.py").write_text("import nonexistent_mod_xyz\n")
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rpfE", "-p", "no:cacheprovider", str(d)],
                         capture_output=True, text=True, cwd=tmp_path).stdout
    assert ers.parse_repro(out, 2)[0][0] is False


def test_test_outcomes_and_rel_ok():
    base_out = "PASSED tests/t.py::a\nPASSED tests/t.py::b\nFAILED tests/t.py::c\n2 passed, 1 failed in 0.1s"
    res = {"base_related": ers.pytest_counts(base_out), "base_related_tests": ers.test_outcomes(base_out)}
    assert res["base_related"] == (2, 1)
    broken_import = "ERROR tests/t.py\n1 error in 0.1s"          # candidate breaks collection of the test file
    bt = res["base_related_tests"]
    def cand(out):
        to = ers.test_outcomes(out)
        return {"related": ers.pytest_counts(out),
                "p2p": [sum(1 for t, v in bt.items() if v and to.get(t, False)), sum(1 for v in bt.values() if v)]}
    assert ers.rel_ok(cand(broken_import), res) is False
    assert ers.rel_ok(cand("PASSED tests/t.py::a\nPASSED tests/t.py::b\nPASSED tests/t.py::c\n3 passed in 0.1s"), res) is True
    # same number of failures but a different, previously passing test now fails
    assert ers.rel_ok(cand("PASSED tests/t.py::a\nFAILED tests/t.py::b\nPASSED tests/t.py::c\n2 passed, 1 failed in 0.1s"), res) is False
    assert ers.rel_ok({"related": (0, 0)}, {"base_related": (0, 0)}) is True   # no related tests at all


# ---------------------------------------------------------------------------------------------- selection rules
def fake_res(seed):
    rng = random.Random(seed)
    n_tests = rng.randint(0, 6)
    base = [rng.random() < 0.3 for _ in range(n_tests)]
    cands = []
    labels = ["agent"] + [f"ers{k}" for k in range(rng.randint(1, 12))]
    for lab in labels:
        cands.append({"label": lab, "applies": rng.random() < 0.9, "compiles": rng.random() < 0.95,
                      "repro_vec": [rng.random() < 0.4 for _ in range(n_tests)],
                      "repro_sig": [rng.choice(["PASS", "FAIL:A", "FAIL:B"]) for _ in range(n_tests)],
                      "repro_flips": rng.randint(0, 3), "related": (rng.randint(0, 5), rng.randint(0, 2)),
                      "p2p": [rng.randint(0, 3), 3], "cluster": rng.randint(1, 4), "patch_len": rng.randint(1, 40),
                      "resolved": rng.random() < 0.3})
    return {"base_repro_pass": base, "base_related": (3, 1), "cands": cands}


RULES = ("agent", "related", "repro", "vote", "full", "full_agentfirst", "codet", "codet_round1", "mbr", "kimi", "combo")


@pytest.mark.parametrize("seed", range(200))
def test_rules_never_read_hidden_results(seed):
    res = fake_res(seed)
    flipped = copy.deepcopy(res)
    for c in flipped["cands"]:
        c["resolved"] = not c["resolved"]
    stripped = copy.deepcopy(res)
    for c in stripped["cands"]:
        del c["resolved"]
    for rule in RULES:
        assert ers.choose(res, rule) == ers.choose(flipped, rule) == ers.choose(stripped, rule), rule


@pytest.mark.parametrize("seed", range(200))
def test_rules_return_a_real_candidate(seed):
    res = fake_res(seed)
    labels = {c["label"] for c in res["cands"]}
    for rule in RULES:
        ch = ers.choose(res, rule)
        assert ch is None or ch in labels


def test_codet_picks_largest_agreeing_group():
    base = [False, False, True]
    mk = lambda lab, vec, cl=1: {"label": lab, "applies": True, "compiles": True, "related": (0, 0), "repro_vec": vec,
                                 "cluster": cl}
    res = {"base_repro_pass": base, "base_related": (0, 0), "cands": [
        mk("agent", [False, False, True]),
        mk("ers0", [True, False, True]), mk("ers1", [True, False, True]), mk("ers2", [True, False, True]),
        mk("ers3", [True, True, True])]}
    # groups over valid tests {0,1}: {0} x3 members = 3, {0,1} x1 = 2 -> pick from {0}
    assert ers.choose(res, "codet") in {"ers0", "ers1", "ers2"}


def test_codet_falls_back_to_agent_without_signal():
    mk = lambda lab: {"label": lab, "applies": True, "compiles": True, "related": (0, 0), "repro_vec": [False]}
    res = {"base_repro_pass": [False], "base_related": (0, 0), "cands": [mk("ers0"), mk("agent"), mk("ers1")]}
    assert ers.choose(res, "codet") == "agent"


def test_gate_excludes_import_breaking_candidate():
    good = {"label": "ers0", "applies": True, "compiles": True, "related": (2, 0), "p2p": [2, 2], "repro_vec": [True]}
    bad = {"label": "ers1", "applies": True, "compiles": True, "related": (0, 1), "p2p": [0, 2], "repro_vec": [True]}
    bad2 = dict(bad, label="ers2"); bad3 = dict(bad, label="ers3")
    res = {"base_repro_pass": [False], "base_related": (2, 0), "cands": [bad, bad2, bad3, good]}
    for rule in ("codet", "mbr", "kimi", "combo", "full"):
        assert ers.choose(res, rule) == "ers0", rule


# ------------------------------------------------------------------------------------------- candidate labels
def test_gen_candidates_labels_index_raw_edits():
    src = "def f(x):\n    return x + 1\n"
    reg = {"path": "m.py", "start": 1, "end": 2, "code": "def f(x):\n    return x + 1"}
    raws = [sr("    return x + 1", "    return x + 2"),   # 0 usable
            "garbage",                                       # 1 unusable
            sr("    return x + 1", "    return x + 1"),   # 2 no-op
            sr("    return x + 1", "    return x - 1")]   # 3 usable
    gen = {"agent_patch": "", "edits_raw": raws, "edits_think": [sr("    return x + 1", "    return 2 * x")]}
    cands, usable = ers.gen_candidates(gen, reg, src)
    labels = {c[0]: c for c in cands}
    assert set(labels) == {"ers0", "ers3", "t0"} and usable == 3
    assert "x + 2" in labels["ers0"][2] and "x - 1" in labels["ers3"][2] and "2 * x" in labels["t0"][2]
