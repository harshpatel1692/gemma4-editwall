"""The trainer's attention must compute the same function as the reference implementation (and as vLLM): sliding
window on sliding layers, causal on global layers incl. the query-chunked path for >256-dim heads, KV sharing.
Tiny random Gemma 4 text model on CPU."""
import json
import os
import sys
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper"))
# the competition's E4B checkpoint: GEMMA_E4B_DIR, or ../models/ next to the repository
CFG = Path(os.environ.get("GEMMA_E4B_DIR", R.parent / "models" / "gemma-4-e4b-it-qat-w4a16-ct")) / "config.json"
pytestmark = pytest.mark.skipif(not CFG.exists(), reason="model config not available")


def tiny(window):
    from transformers import Gemma4TextConfig
    raw = json.loads(CFG.read_text())["text_config"]
    raw.update(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=2, num_key_value_heads=1,
               head_dim=16, global_head_dim=288, sliding_window=window, num_kv_shared_layers=2, vocab_size=300,
               vocab_size_per_layer_input=300, hidden_size_per_layer_input=8,
               layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2)
    cfg = Gemma4TextConfig(**raw); cfg.use_cache = False
    return cfg


def logits(cfg, impl, ids):
    from transformers import Gemma4ForCausalLM
    torch.manual_seed(0)
    cfg._attn_implementation = impl
    m = Gemma4ForCausalLM(cfg).eval()
    with torch.no_grad():
        return m(input_ids=ids, use_cache=False).logits


@pytest.mark.parametrize("window,L", [(4, 300), (64, 300), (512, 200)])
def test_g4chunk_matches_sdpa(window, L):
    import edit_sft_train as T
    T.register_attention()
    ids = torch.randint(0, 300, (1, L), generator=torch.Generator().manual_seed(1))
    a = logits(tiny(window), "sdpa", ids)
    b = logits(tiny(window), "g4chunk", ids)
    assert (a - b).abs().max().item() < 2e-4


def test_old_registration_ignored_the_window():
    """Documents the bug: attention registered without a mask builder -> sliding layers attend to everything."""
    import edit_sft_train as T
    from transformers import AttentionInterface
    AttentionInterface.register("g4old", T.chunked_attention)
    ids = torch.randint(0, 300, (1, 40), generator=torch.Generator().manual_seed(1))
    a = logits(tiny(4), "sdpa", ids)
    b = logits(tiny(4), "g4old", ids)
    d = (a - b).abs().amax(-1)[0]
    assert d[:4].max() < 2e-4 and d[4:].max() > 1e-2   # identical inside the window, different beyond it
