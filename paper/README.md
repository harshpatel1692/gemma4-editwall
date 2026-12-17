# Paper: Small Coding Agents Fail at the Edit, Not the Search

LaTeX sources of the arXiv version (`main.tex`, `references.bib`, `figures/`), the generated bibliography
(`main.bbl`, kept so arXiv does not need to run BibTeX) and the built `main.pdf`.

## Build

The paper compiles with [Tectonic](https://tectonic-typesetting.github.io/) (it fetches the LaTeX packages it needs):

```
cd paper
tectonic -X compile --keep-intermediates main.tex   # runs BibTeX and writes main.pdf and main.bbl
```

Any TeX Live with `pdflatex` and `bibtex` also works: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
For an arXiv upload, include `main.tex`, `main.bbl`, `references.bib` and the `figures/` PNGs.

## Checking the numbers

```
python3 -I paper/check_paper.py
```

checks every number group stated in `main.tex` against the result files: `results/*.json` and `tables/*` (written by
the analysis scripts in `scripts/paper/`), `evidence/sanity/` (train/serve and overfit checks) and the repository's
`FINETUNING.md`. Standard library only.

A few numbers need the per-run files of the released dataset (agent-run repeats, edit shares with graph context and
for revisions, the share of issue-based statements). They are stored in `results/run_stats.json`; recompute and compare
them with

```
python3 -I paper/make_run_stats.py --release <dataset root> --check
```

where `<dataset root>` is a download of https://huggingface.co/datasets/harshpatel2898/sound-swe-tasks (it holds
`tasks.jsonl` and `results/agent_runs/`, `results/ers_runs/`).

## Layout

| path | what |
|---|---|
| `main.tex`, `references.bib`, `main.bbl` | paper sources |
| `figures/` | Figures 1-4 as vector PDF (used by the paper) and PNG: `fig_budget`, `fig_testbed`, `fig_ers`, `fig_example`, drawn by `scripts/paper/paper_figures.py` from the result files; `cover.png` is the social card |
| `results/`, `tables/` | the JSON and tables behind every number |
| `evidence/sanity/` | train/serve log-likelihood check and overfit test |
| `check_paper.py`, `make_run_stats.py` | number checks |

Lines starting with `% TODO-EPLUS:` in `main.tex` mark where planned follow-up experiments would go; they contain no
results.
