# Small models on pool100 (one 24 GB GPU, vLLM 0.19.1 scorer flags, concurrency 2)

| run | config | n | resolved | patch fails tests | empty patch | no submit, no patch | context overflow (32K) | time limit | tool-call cap | median calls | median s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e2b_bf | baseline (Budget-Fit, no graph tools) | 100 | 8 | 60 | 14 | 0 | 17 | 1 | 0 | 7 | 132 |
| e2b_loc | + BM25 locate skill | 100 | 12 | 46 | 12 | 0 | 29 | 1 | 0 | 8 | 174 |
| e2b_nothink | thinking off | 100 | 7 | 28 | 31 | 7 | 24 | 0 | 3 | 8 | 86 |
| e2b_t1 | temperature 1.0 (model card) | 100 | 11 | 61 | 19 | 7 | 1 | 1 | 0 | 8 | 79 |
| e2b_long | 2x budget (16 min, 56 calls) | 100 | 12 | 51 | 13 | 2 | 22 | 0 | 0 | 8 | 100 |
| e4b_bf | baseline (Budget-Fit, no graph tools) | 100 | 24 | 55 | 7 | 3 | 10 | 0 | 1 | 11 | 121 |
| e4b_loc | + BM25 locate skill | 100 | 22 | 58 | 4 | 0 | 11 | 5 | 0 | 12 | 166 |
| e4b_nothink | thinking off | 100 | 19 | 61 | 7 | 0 | 7 | 5 | 1 | 14 | 182 |
| e4b_t1 | temperature 1.0 (model card) | 100 | 28 | 61 | 5 | 2 | 4 | 0 | 0 | 10 | 115 |
| e4b_long | 2x budget (16 min, 56 calls) | 100 | 27 | 52 | 8 | 1 | 12 | 0 | 0 | 12 | 102 |

## Paired vs the same model's baseline (tasks done by both)

| run | n common | baseline | run | only baseline | only run | sign-test p |
|---|---|---|---|---|---|---|
| e2b_loc | 100 | 8 | 12 | 1 | 5 | 0.22 |
| e2b_nothink | 100 | 8 | 7 | 4 | 3 | 1.00 |
| e2b_t1 | 100 | 8 | 11 | 3 | 6 | 0.51 |
| e2b_long | 100 | 8 | 12 | 0 | 4 | 0.12 |
| e4b_loc | 100 | 24 | 22 | 6 | 4 | 0.75 |
| e4b_nothink | 100 | 24 | 19 | 9 | 4 | 0.27 |
| e4b_t1 | 100 | 24 | 28 | 5 | 9 | 0.42 |
| e4b_long | 100 | 24 | 27 | 5 | 8 | 0.58 |

## Resolved by any configuration (per model)

- e2b: 17 distinct tasks resolved across 5 configs
- e4b: 34 distinct tasks resolved across 5 configs

## Baseline resolved per repository

| repo | n | e2b_bf | e4b_bf |
|---|---|---|---|
| textual | 4 | 0 | 0 |
| anyio | 2 | 1 | 2 |
| starlette | 1 | 1 | 1 |
| markdown-it-py | 1 | 0 | 0 |
| typer | 7 | 0 | 1 |
| structlog | 4 | 0 | 0 |
| tenacity | 8 | 0 | 3 |
| marshmallow | 8 | 0 | 3 |
| click | 23 | 1 | 3 |
| jinja | 2 | 0 | 2 |
| werkzeug | 10 | 2 | 4 |
| pygments | 4 | 2 | 2 |
| attrs | 8 | 0 | 0 |
| jsonschema | 2 | 0 | 1 |
| tomlkit | 16 | 1 | 2 |

GPU time (sum of task durations / concurrency 2): 20.8 h, about $9 at $0.45/h spot.
