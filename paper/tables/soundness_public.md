# Soundness funnel, 129 public tasks (Docker backend unless noted)

| stage | change | kept | gold fails | passes without fix |
|---|---|---|---|---|
| V1 stale wheel cache | public wheels; swegemma's name-keyed unpacked-wheel tar reused from another wheels dir | 39 | 86 | 4 |
| V2 public wheels, fresh cache | repo's own released package in wheels/ shadows the editable workspace | 12 | 81 | 36 |
| V3 per-repo wheels | own distribution + starlette 1.x removed, test extras added | 93 | 34 | 2 |
| V4 targeted repair of 25 failures | python-multipart; Flask/Werkzeug pins | +11 | 14 | 0 |

Final: Docker-sound 104; subprocess-backend (Kaggle) sound 101 (kept 101, gold fails 24, passes without fix 3); overlap 97.

Agent (31B, harness v1) on 24 tasks graded in the unrepaired subprocess env: 3/24 resolved; its patches re-graded in the repaired env: 7/22 sound tasks.
