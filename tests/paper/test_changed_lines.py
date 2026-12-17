"""changed_lines (scripts/eval_locate.py) against ground truth: random edits of real files, diffed by difflib (via
ers.make_patch) and by `git diff`; expected = removed pre-image lines + the old line before each insertion."""
import random
import subprocess
import sys
from pathlib import Path

import pytest

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "tools")); sys.path.insert(0, str(R / "scripts" / "paper"))
from eval_locate import changed_lines  # noqa: E402
import ers  # noqa: E402


def test_headers_are_not_changes():
    p = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -10,3 +10,3 @@\n a\n-b\n+c\n d\n"
    assert dict(changed_lines(p)) == {"x.py": {11}}


def test_multi_file_no_carry_over():
    p = ("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -500,2 +500,2 @@\n a\n-b\n+c\n"
         "diff --git a/y.py b/y.py\n--- a/y.py\n+++ b/y.py\n@@ -3,2 +3,2 @@\n p\n-q\n+r\n")
    assert dict(changed_lines(p)) == {"x.py": {501}, "y.py": {4}}


def test_body_lines_that_look_like_headers():
    # removed line "-- x" renders as "--- x"; added line "++ y" renders as "+++ y": both are body lines
    p = "diff --git a/s.py b/s.py\n--- a/s.py\n+++ b/s.py\n@@ -1,3 +1,3 @@\n a\n--- x\n+++ y\n c\n"
    assert dict(changed_lines(p)) == {"s.py": {2}}


def test_new_and_deleted_files():
    new = "diff --git a/n.py b/n.py\nnew file mode 100644\n--- /dev/null\n+++ b/n.py\n@@ -0,0 +1,2 @@\n+a\n+b\n"
    assert dict(changed_lines(new)) == {"n.py": set()}
    gone = "diff --git a/g.py b/g.py\ndeleted file mode 100644\n--- a/g.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-a\n-b\n"
    assert dict(changed_lines(gone)) == {"g.py": {1, 2}}


def test_pure_insertion_and_no_newline_marker():
    p = "diff --git a/i.py b/i.py\n--- a/i.py\n+++ b/i.py\n@@ -5,0 +6,2 @@\n+x\n+y\n"
    assert dict(changed_lines(p)) == {"i.py": {5}}
    q = "diff --git a/e.py b/e.py\n--- a/e.py\n+++ b/e.py\n@@ -2,2 +2,2 @@\n a\n-b\n\\ No newline at end of file\n+c\n\\ No newline at end of file\n"
    assert dict(changed_lines(q)) == {"e.py": {3}}


def real_files(n=12):
    import glob
    out = []
    for tgz in sorted(glob.glob(str(R / "tasks/pools/*/snapshots/*.tgz")))[:: 37][:n]:
        files = ers.read_files(Path(tgz))
        big = [s for p, s in sorted(files.items()) if 200 < len(ers.src_lines(s)) < 3000]
        if big:
            out.append(big[0])
    return out


FILES = real_files()


@pytest.mark.skipif(not FILES, reason="no local snapshots")
@pytest.mark.parametrize("seed", range(60))
def test_random_edits_match_ground_truth(tmp_path, seed):
    rng = random.Random(seed)
    src = FILES[seed % len(FILES)]
    lines = ers.src_lines(src)
    new, expect, i = [], set(), 0
    # edits >= 4 lines apart: adjacent "insert after N" + "delete N+1" is the same diff as "replace N+1" (ambiguous truth)
    # ... and only lines that differ from both neighbours (deleting one of two equal adjacent lines is also ambiguous)
    ok = [ln for ln in range(2, len(lines) - 1, 4) if lines[ln - 2] != lines[ln - 1] != lines[ln] and lines[ln - 1].strip()]
    edits = sorted(rng.sample(ok, min(len(ok), rng.randint(1, 6))))
    for ln in range(1, len(lines) + 1):
        if ln in edits:
            kind = rng.choice(["replace", "delete", "insert"])
            if kind == "replace":
                new.append(lines[ln - 1] + "  # changed"); expect.add(ln)
            elif kind == "delete":
                expect.add(ln)
            else:
                new.append(lines[ln - 1]); new.append("inserted = 1"); expect.add(ln)
        else:
            new.append(lines[ln - 1])
    p = ers.make_patch("m.py", src, 1, len(lines), "\n".join(new))
    assert changed_lines(p)["m.py"] == expect
    # the same edit diffed by git (different hunk boundaries / context)
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text(src); b.write_text("\n".join(new) + ("\n" if src.endswith("\n") else ""))
    g = subprocess.run(["git", "diff", "--no-index", "--no-color", str(a), str(b)], capture_output=True, text=True).stdout
    got = list(changed_lines(g).values())
    assert len(got) == 1 and got[0] == expect
