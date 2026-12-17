#!/usr/bin/env bash
# Build the arXiv source bundle: paper/arxiv.tar.gz (main.tex, main.bbl, references.bib, the four figures).
# arXiv compiles with pdflatex and uses the committed main.bbl. Test: unpack into a temp dir and run tectonic there.
set -euo pipefail
cd "$(dirname "$0")"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/figures"
cp main.bbl references.bib "$T/"
# drop full-line comments (internal notes) from the published source
python3 -c 'import re,sys; s=open("main.tex").read(); open(sys.argv[1],"w").write("".join(l for l in s.splitlines(True) if not re.match(r"\s*%", l)))' "$T/main.tex"
grep -n "TODO" "$T/main.tex" && { echo "TODO left in source"; exit 1; } || true
grep -oE '\\includegraphics(\[[^]]*\])?\{[^}]+\}' main.tex | sed 's/.*{//; s/}//' | sort -u | while read -r f; do cp "$f" "$T/$f"; done
tar -C "$T" -czf arxiv.tar.gz .
echo "arxiv.tar.gz: $(tar -tzf arxiv.tar.gz | grep -vc '/$') files, $(du -h arxiv.tar.gz | cut -f1)"
