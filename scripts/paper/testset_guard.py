"""Keep the test set (pool100) out of training data by ID AND by issue text: distinct task IDs can share an issue
(e.g. click_3764 / click_3739 resolve the same issue), which an ID-only exclusion lets through."""
import glob
import json
import re
from pathlib import Path

R = Path(__file__).resolve().parents[2]


def _key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()[:400]


def load_rows() -> dict:
    return {json.loads(l)["instance_id"]: json.loads(l) for f in glob.glob(str(R / "tasks/pools/*/verified.jsonl")) for l in open(f)}


def excluded_ids(test_ids_file: Path = R / "infra/aws/paper/tasksets/pool100.txt", rows: dict | None = None) -> set:
    """Test IDs plus every task whose issue text (normalised, first 400 chars) equals a test task's."""
    rows = rows if rows is not None else load_rows()
    test = set(Path(test_ids_file).read_text().split())
    keys = {_key(rows[t]["problem_statement"]) for t in test if t in rows}
    return test | {i for i, r in rows.items() if _key(r.get("problem_statement")) in keys}


if __name__ == "__main__":
    ex = excluded_ids(); t = set((R / "infra/aws/paper/tasksets/pool100.txt").read_text().split())
    print(len(t), "test ids;", len(ex - t), "extra tasks share a test issue:", sorted(ex - t))
