#!/usr/bin/env python3
"""Word count as the Kaggle writeup editor reports it (rule recovered by probing the editor on 2026-11-11):
whitespace-separated tokens, minus a heading marker (#, ##, ...) at the start of a line, minus a list marker
(`1.`, `-`, `*`, `+`) at the start of a line or right after a heading marker. Table pipes that stand alone count as
words, so table rows are written `|cell |cell|` (pipes attached to words): the count is then the words in the cells.
Also prints the count of the rendered text (markup and image links removed, heading/list numbers kept).
Usage: python3 -I scripts/paper/kaggle_wordcount.py paper/kaggle_writeup.md [more.md ...]"""
import re, sys
from pathlib import Path


def kaggle_words(text: str) -> int:
    n = 0
    for line in text.splitlines():
        toks = line.split()
        i = 1 if toks and re.fullmatch(r"#{1,6}", toks[0]) else 0
        if len(toks) > i and re.fullmatch(r"\d+\.|[-*+]", toks[i]):
            i += 1
        n += len(toks) - i
    return n


def rendered_words(text: str) -> int:
    """Words a reader sees: no table pipes/separator rows, no image markdown, link targets dropped."""
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    t = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", r"\1", t)
    out = 0
    for line in t.splitlines():
        if re.fullmatch(r"\s*\|?[-:| ]+\|?\s*", line) and "-" in line:
            continue
        line = re.sub(r"^\s*#{1,6}\s+", "", line)
        line = line.replace("\\|", "\x00").replace("|", " ").replace("\x00", "|")
        out += len([w for w in line.split() if re.search(r"\w", w)])
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        t = Path(f).read_text(encoding="utf-8")
        print(f"{f}: kaggle {kaggle_words(t)} | rendered {rendered_words(t)} | wc {len(t.split())}")
