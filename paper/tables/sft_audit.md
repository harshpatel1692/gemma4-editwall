# SFT audit: first-round edits on 100 matched test tasks (8 per task, thinking off)

| model | format % | applies % | no-op | distinct/prompt | median changed lines | correct % | failed edits introducing a new identifier % | correct edits introducing a new identifier % |
|---|---|---|---|---|---|---|---|---|
| base | 99.4 | 91.2 | 44 | 5.36 | 4.0 | 20.8 | 69.3 | 39.2 |
| SFT gentle | 99.8 | 87.0 | 49 | 5.74 | 4.0 | 16.6 | 66.1 | 38.3 |
| SFT strong | 100.0 | 81.8 | 34 | 5.78 | 5.0 | 13.5 | 82.4 | 37.0 |
| SFT strong, changed-lines loss | 10.4 | 12.0 | 0 | 0.95 | 42.5 | 2.0 | 90.0 | 68.8 |
