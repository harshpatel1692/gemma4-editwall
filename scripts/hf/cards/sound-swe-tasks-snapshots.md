---
license: other
license_name: per-repository
license_link: https://huggingface.co/datasets/harshpatel2898/sound-swe-tasks-snapshots/blob/main/LICENSES.md
pretty_name: "Sound SWE Tasks: repository snapshots"
tags:
- arxiv:2612.30224
- code
- software-engineering
- swe-bench
---

# Sound SWE Tasks: repository snapshots

The repository snapshots for the 444 tasks of
[harshpatel2898/sound-swe-tasks](https://huggingface.co/datasets/harshpatel2898/sound-swe-tasks), released with the
paper *[Small Coding Agents Fail at the Edit, Not the Search](https://arxiv.org/abs/2612.30224)*
([code](https://github.com/harshpatel1692/gemma4-editwall)). Also on Kaggle:
[harshpatel1692/sound-swe-tasks-snapshots](https://www.kaggle.com/datasets/harshpatel1692/sound-swe-tasks-snapshots).

One `snapshots/<instance_id>.tgz` per task: the repository at the task's base commit, history cut at the merge base, in
the format the Gemma 4 Developer Agent competition's harness reads. They are needed only to re-grade candidate fixes,
regenerate edits, or rebuild repository-level statistics; every number in the paper except those recomputes without them.

```bash
hf download harshpatel2898/sound-swe-tasks-snapshots --repo-type dataset --local-dir data/snapshots
# or one task
hf download harshpatel2898/sound-swe-tasks-snapshots snapshots/click_2680.tgz --repo-type dataset --local-dir data/snapshots
```

## Licenses

Each archive contains the repository's own license file at its root; the code inside is under that license. See
`LICENSES.md` (BSD-3-Clause, MIT, Apache-2.0, BSD-2-Clause; 15 repositories).
