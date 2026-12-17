"""Training-side checks with the real Gemma 4 tokenizer: encoding boundaries, loss masks, task-level splits,
preference encodings, and test-set exclusion of the data builders."""
import json
import os
import sys
from pathlib import Path

import pytest

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper"))
# the competition's E4B checkpoint (tokenizer): GEMMA_E4B_DIR, or ../models/ next to the repository
MODEL = Path(os.environ.get("GEMMA_E4B_DIR", R.parent / "models" / "gemma-4-e4b-it-qat-w4a16-ct"))
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="tokenizer not available")
pytest.importorskip("transformers")
pytest.importorskip("torch")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODEL))


def rows(name, k=60):
    p = R / "runs/paper/sft" / name
    return [json.loads(l) for l in open(p)][:k] if p.exists() else []


@pytest.mark.parametrize("name", ["edit_sft.jsonl", "selfdistill.jsonl", "selfdistill_nothink.jsonl"])
def test_encode_prefix_and_completion(tok, name):
    import edit_sft_train as T
    T.MASK_CHANGED = False
    for r in rows(name):
        e = T.encode(tok, r, 16384)
        assert e is not None
        ptxt = tok.apply_chat_template(r["messages"], add_generation_prompt=True, tokenize=False)
        assert e["ids"][: e["p"]] == tok(ptxt, add_special_tokens=False)["input_ids"]
        comp = tok.decode(e["ids"][e["p"]:])
        assert comp.startswith(r["target"][:20]) and comp.rstrip().endswith("<turn|>")
        assert e["ids"].count(tok.convert_tokens_to_ids("<bos>")) == 1
        if r.get("raw_target"):
            assert comp.startswith("<|channel>thought\n")


def test_mask_changed_weights_structure_and_changes(tok):
    import edit_sft_train as T
    T.MASK_CHANGED = True
    try:
        r = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
             "target": "<<<<<<< SEARCH\n    a = 1\n    b = 2\n=======\n    a = 1\n    b = 3\n>>>>>>> REPLACE"}
        e = T.encode(tok, r, 4096)
        ids, w = e["ids"][e["p"]:], e["w"]
        on = "".join(tok.decode([i]) for i, x in zip(ids, w) if x)
        off = "".join(tok.decode([i]) for i, x in zip(ids, w) if not x)
        assert "b = 3" in on
        assert "SEARCH" in on and "=======" in on and "REPLACE" in on and "<turn|>" in on
        assert "a = 1" not in on and "b = 2" not in on   # copied SEARCH lines and unchanged lines stay unweighted
    finally:
        T.MASK_CHANGED = False


def test_split_by_task():
    import edit_sft_train as T
    enc = [{"task": t} for t in ["a", "a", "b", "c", "c", "c", "d", None]]
    val, train = T.split_by_task(enc, 3)
    vt, tt = {e["task"] for e in val}, {e["task"] for e in train}
    assert not (vt & tt) and len(val) >= 3 and len(val) + len(train) == len(enc)


def test_pref_score_modes(tok):
    import edit_pref_train as P
    msgs = [{"role": "system", "content": "<|think|>S"}, {"role": "user", "content": "U"}]
    tgt = "<|channel>thought\nreasoning here\n<channel|><<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE"
    P.SCORE = "answer"; ea = P.enc_pair(tok, msgs, tgt, 4096)
    P.SCORE = "full"; ef = P.enc_pair(tok, msgs, tgt, 4096)
    assert ea["ids"] == ef["ids"] and ef["a0"] < ea["a0"]
    assert tok.decode(ea["ids"][ea["a0"]:]).startswith("<<<<<<< SEARCH")
    assert tok.decode(ef["ids"][ef["a0"]:]).startswith("<|channel>thought")


def test_testset_guard_and_builders():
    import testset_guard
    ex = testset_guard.excluded_ids()
    test = set((R / "infra/aws/paper/tasksets/pool100.txt").read_text().split())
    assert test <= ex and "click_3764" in ex
    # the training files themselves (repository layout, then release layout) hold no test-split task
    for d in (R / "runs/paper/sft", R.parent / "results/training_data"):
        for name in ("edit_sft_v2", "selfdistill_v2", "selfdistill_nothink_v2", "pref_dpo_v2"):
            out = d / f"{name}.jsonl"
            if out.exists():
                ids = {json.loads(l)["instance_id"] for l in open(out)}
                assert not (ids & ex), name
