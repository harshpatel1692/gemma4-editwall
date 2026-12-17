"""Unit tests for the analysis helpers behind the writeup's budget tables (scripts/paper/budget.py, ft_mechanism.py,
kaggle_wordcount.py): reference-fix structure, resampling-site overlap, sign test, edit size, Kaggle word count."""
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
for p in ("scripts/paper", "scripts", "tools"):
    sys.path.insert(0, str(R / p))
import budget  # noqa: E402
import ft_mechanism  # noqa: E402
from kaggle_wordcount import kaggle_words, rendered_words  # noqa: E402


def patch(*files):
    """files: (path, [(old_start, removed_lines, added_lines), ...])"""
    out = []
    for path, hunks in files:
        out += [f"diff --git a/{path} b/{path}", f"--- a/{path}", f"+++ b/{path}"]
        for start, rem, add in hunks:
            out.append(f"@@ -{start},{len(rem) + 1} +{start},{len(add) + 1} @@")
            out.append(" context")
            out += ["-" + l for l in rem] + ["+" + l for l in add]
    return "\n".join(out) + "\n"


def test_single_site_fix():
    files, blocks, lines = budget.sites(patch(("src/pkg/a.py", [(10, ["x = 1"], ["x = 2"])])))
    assert (files, blocks, lines) == (1, 1, 2)


def test_two_blocks_far_apart_are_multi_site():
    files, blocks, _ = budget.sites(patch(("src/pkg/a.py", [(10, ["x = 1"], ["x = 2"]), (200, ["y = 1"], ["y = 2"])])))
    assert (files, blocks) == (1, 2)


def test_nearby_changes_are_one_block():
    _, blocks, _ = budget.sites(patch(("src/pkg/a.py", [(10, ["x = 1"], ["x = 2"]), (18, ["y = 1"], ["y = 2"])])))
    assert blocks == 1


def test_two_files_are_multi_site_and_tests_do_not_count():
    files, blocks, _ = budget.sites(patch(("src/pkg/a.py", [(10, ["x"], ["y"])]), ("src/pkg/b.py", [(5, ["x"], ["y"])]),
                                          ("tests/test_a.py", [(1, ["x"], ["y"])])))
    assert (files, blocks) == (2, 2)


def test_site_overlap():
    p = patch(("src/pkg/a.py", [(10, ["x = 1"], ["x = 2"])]))
    assert budget.site_overlap({"path": "src/pkg/a.py", "start": 5, "end": 40}, p) == "overlaps the reference fix"
    assert budget.site_overlap({"path": "src/pkg/a.py", "start": 100, "end": 140}, p) == "same file, elsewhere"
    assert budget.site_overlap({"path": "src/pkg/b.py", "start": 5, "end": 40}, p) == "other file"


def test_sign_test_values():
    assert abs(budget.sign_p(0, 7) - 0.015625) < 1e-12 and abs(budget.sign_p(0, 10) - 2 / 1024) < 1e-12
    assert abs(budget.sign_p(2, 11) - 2 * (1 + 13 + 78) / 8192) < 1e-12 and budget.sign_p(0, 0) == 1.0 and budget.sign_p(6, 6) == 1.0


def test_edit_size_counts_the_larger_side_per_block():
    old = "a\nb\nc\nd\ne\n"
    assert ft_mechanism.edit_size(old, "a\nB\nc\nd\ne\n") == 1          # one line replaced
    assert ft_mechanism.edit_size(old, "a\nB1\nB2\nB3\nc\nd\ne\n") == 3  # one line replaced by three
    assert ft_mechanism.edit_size(old, "a\nc\nd\nE\n") == 2             # one deleted, one replaced
    assert ft_mechanism.edit_size(old, old) == 0


def test_kaggle_word_count_rule():
    # counts recorded from the Kaggle writeup editor on 2026-11-11
    assert kaggle_words("alpha beta gamma delta") == 4
    assert kaggle_words("| alpha | beta |\n|---|---:|\n| gamma | delta |") == 11   # free-standing pipes count
    assert kaggle_words("|alpha |beta|\n|---|---:|\n|gamma |delta|") == 5           # attached pipes do not
    assert kaggle_words("## alpha beta") == 2 and kaggle_words("### 2.1 alpha beta") == 3 and kaggle_words("## 1. alpha beta") == 2
    assert kaggle_words("1. alpha beta\n2. gamma delta\n- epsilon") == 5
    assert kaggle_words("alpha → beta") == 3 and kaggle_words("![Figure 1](https://example.com/a.png)") == 2
    assert kaggle_words("*Table 1. Alpha beta.*") == 4


def test_rendered_word_count_ignores_markup():
    assert rendered_words("|alpha |beta|\n|---|---:|\n|gamma |delta|") == 4
    assert rendered_words("see the [notebook](https://example.com/x) now") == 4
    assert rendered_words("![Figure 1](https://example.com/a.png)\n*Figure 1. Caption text.*") == 4
