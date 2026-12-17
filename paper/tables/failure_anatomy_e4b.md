# Failure anatomy, E4B on pool100 (best over all attempts)

Outcome: {'picked': 29, 'never solved': 61, 'solved, not picked': 10}

| subset | tasks | ever solved | ever-solved rate |
|---|---|---|---|
| all tasks | 100 | 39 | 39% |
| single file, single hunk | 49 | 30 | 61% |
| single file, 2+ hunks | 25 | 4 | 16% |
| 2+ files | 26 | 5 | 19% |
| ERS region covers all gold hunks | 28 | 20 | 71% |
| ERS region misses some gold hunk | 72 | 19 | 26% |
| tests need a name absent from code+issue | 5 | 0 | 0% |
| gold <= 10 changed lines | 41 | 29 | 71% |
| gold 11-40 changed lines | 33 | 7 | 21% |
| gold > 40 changed lines | 26 | 3 | 12% |

## Never-solved tasks

| task | files | hunks | lines | region covers gold | unguessable names |
|---|---|---|---|---|---|
| attrs_1203 | 1 | 1 | 9 | True |  |
| attrs_1264 | 1 | 1 | 33 | False |  |
| attrs_1319 | 1 | 1 | 12 | False |  |
| attrs_1323 | 3 | 13 | 50 | False |  |
| attrs_1372 | 1 | 2 | 22 | False |  |
| attrs_1380 | 1 | 2 | 26 | True |  |
| attrs_1509 | 1 | 11 | 53 | False |  |
| attrs_1529 | 1 | 1 | 15 | True |  |
| click_2727 | 2 | 8 | 32 | False |  |
| click_2775 | 1 | 1 | 48 | False |  |
| click_3008 | 4 | 6 | 42 | False |  |
| click_3114 | 3 | 12 | 99 | False |  |
| click_3159 | 1 | 1 | 9 | False |  |
| click_3211 | 1 | 1 | 15 | True |  |
| click_3240 | 1 | 4 | 36 | False |  |
| click_3244 | 1 | 3 | 65 | False |  |
| click_3364 | 1 | 1 | 5 | False |  |
| click_3420 | 2 | 2 | 147 | False |  |
| click_3504 | 1 | 2 | 26 | False |  |
| click_3645 | 3 | 15 | 99 | False | packages_distributions |
| click_3653 | 1 | 2 | 14 | False |  |
| click_3681 | 1 | 1 | 6 | True |  |
| click_3728 | 1 | 1 | 15 | True |  |
| click_3777 | 1 | 5 | 61 | False |  |
| click_3866 | 1 | 6 | 94 | False |  |
| click_3877 | 1 | 10 | 133 | False |  |
| click_3878 | 1 | 2 | 38 | False |  |
| jsonschema_1390 | 2 | 3 | 9 | False |  |
| marshmallow_2654 | 2 | 2 | 101 | False |  |
| marshmallow_2732 | 3 | 9 | 55 | False |  |
| marshmallow_2937 | 1 | 4 | 32 | False |  |
| pygments_2654 | 1 | 4 | 251 | False | hex_to_rtf_color |
| structlog_680 | 4 | 7 | 59 | False |  |
| structlog_717 | 1 | 2 | 62 | False |  |
| structlog_720 | 1 | 5 | 47 | False |  |
| structlog_739 | 1 | 3 | 13 | False |  |
| tenacity_406 | 2 | 2 | 4 | False |  |
| tenacity_463 | 1 | 1 | 17 | True | trio |
| tenacity_597 | 5 | 6 | 41 | False | get_fn_name |
| tenacity_629 | 1 | 2 | 23 | False |  |
| tenacity_640 | 1 | 1 | 8 | False |  |
| textual_5970 | 2 | 2 | 52 | False |  |
| textual_6038 | 2 | 4 | 14 | False |  |
| tomlkit_500 | 1 | 2 | 39 | False |  |
| tomlkit_526 | 1 | 1 | 35 | False |  |
| tomlkit_533 | 1 | 1 | 9 | False |  |
| tomlkit_537 | 1 | 1 | 2 | False |  |
| tomlkit_539 | 1 | 3 | 18 | False |  |
| tomlkit_545 | 1 | 1 | 13 | False |  |
| tomlkit_610 | 1 | 2 | 28 | False |  |
| tomlkit_664 | 1 | 1 | 3 | False |  |
| tomlkit_699 | 1 | 1 | 15 | False |  |
| tomlkit_705 | 3 | 6 | 19 | False |  |
| typer_1039 | 1 | 1 | 4 | True |  |
| typer_1069 | 3 | 8 | 42 | False |  |
| typer_1356 | 1 | 3 | 10 | False |  |
| typer_987 | 5 | 10 | 22 | False |  |
| werkzeug_2979 | 3 | 11 | 77 | False |  |
| werkzeug_3082 | 3 | 5 | 173 | False | SecFetchMode, SecFetchSite |
| werkzeug_3292 | 2 | 4 | 174 | False |  |
| werkzeug_3327 | 3 | 6 | 40 | False |  |
