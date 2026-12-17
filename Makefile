PY ?= python3
DATA ?= data

.PHONY: data snapshots reproduce test benchmark check figures paper site serve all

data:            ## download the released data (650 MB) into ./data
	$(PY) scripts/download_data.py --out $(DATA)

snapshots:       ## download the 444 repository snapshots (15 GB) into ./data/snapshots
	$(PY) scripts/download_data.py --out $(DATA) --snapshots

reproduce:       ## recompute every table and number of the paper on CPU
	DATA=$(DATA) $(PY) scripts/reproduce.py

test:            ## unit tests (CPU; GPU/model/snapshot tests skip)
	$(PY) -m pytest -q -p no:cacheprovider tests/paper

benchmark:       ## score the built-in selection rules on the graded candidates
	DATA=$(DATA) $(PY) benchmark/score.py --run ers_e4b_v6 --run ers_e2b_v7

check:           ## every number stated in the paper and on the site matches the result files
	$(PY) paper/check_paper.py
	$(PY) scripts/site/check_site.py

figures:         ## redraw Figures 1-4 (PDF + PNG) from the result files and ./data
	$(PY) scripts/paper/paper_figures.py --data $(DATA)

paper:           ## build paper/main.pdf (tectonic)
	cd paper && tectonic -X compile main.tex

site:            ## regenerate the site's data files from the results
	$(PY) scripts/site/build_site_data.py

serve:           ## serve the site locally at http://localhost:8000
	$(PY) -m http.server -d docs 8000

all: data reproduce test benchmark check
