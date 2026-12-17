# Pool funnel (16 repos)

| repo | mined | built | kept stage 4 | kept after repair | passes w/o fix | gold fails | flaky |
|---|---|---|---|---|---|---|---|
| textual | 604 | 120 | 19 | **19** | 5 | 96 | 0 |
| anyio | 207 | 190 | 1 | **3** | 0 | 187 | 0 |
| httpcore | 23 | 7 | 0 | **0** | 0 | 7 | 0 |
| starlette | 237 | 176 | 6 | **6** | 2 | 168 | 0 |
| markdown-it-py | 16 | 10 | 7 | **7** | 0 | 3 | 0 |
| typer | 70 | 60 | 32 | **32** | 1 | 27 | 0 |
| structlog | 70 | 54 | 15 | **20** | 5 | 29 | 0 |
| tenacity | 48 | 42 | 9 | **34** | 8 | 0 | 0 |
| marshmallow | 74 | 63 | 31 | **36** | 22 | 5 | 0 |
| click | 158 | 137 | 103 | **104** | 12 | 21 | 0 |
| jinja | 25 | 12 | 9 | **9** | 1 | 2 | 0 |
| werkzeug | 140 | 88 | 46 | **46** | 13 | 29 | 0 |
| pygments | 30 | 20 | 16 | **16** | 3 | 1 | 0 |
| attrs | 83 | 53 | 36 | **36** | 9 | 8 | 0 |
| jsonschema | 11 | 6 | 3 | **3** | 1 | 2 | 0 |
| tomlkit | 127 | 104 | 73 | **73** | 8 | 23 | 0 |
| **total** | 1923 | 1142 | 406 | **444** | 90 | 608 | 0 |

## Why the gold patch still fails (after repair)

| cause | tasks |
|---|---|
| async plugin disabled by grader (-p no:anyio) | 326 |
| other | 67 |
| fixture / plugin missing | 54 |
| assertion failure (behaviour differs) | 43 |
| missing module | 37 |
| no tests collected | 29 |
| missing repo file / submodule | 27 |
| dependency version drift (import/attr/type errors) | 15 |
| test timeout | 10 |
