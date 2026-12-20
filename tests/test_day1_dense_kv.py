"""Gate 1: step_dense_kv must reproduce model.generate() exactly (greedy)."""
import pytest
import torch
from transformers import AutoTokenizer

from nano_serve.model_wrapper import MODEL_ID, load, unwrap
from nano_serve.kv_dense import allocate_kv_cache, step_dense_kv

N_NEW = 64
PROMPT = "The capital of France is Paris. The history of the city"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def reference(model, tok, ids, mask):
    """HF's own greedy generation: the oracle."""
    out = model.generate(
        ids, attention_mask=mask,
        max_new_tokens=N_NEW, min_new_tokens=N_NEW,   # always exactly 64 tokens
        do_sample=False,                              # greedy
        return_dict_in_generate=True, output_logits=True,
        pad_token_id=tok.eos_token_id,
    )
    tokens = out.sequences[0, ids.shape[1]:]          # only the new tokens   [64]
    logits = torch.stack(out.logits, dim=1)[0]        # raw logits per step   [64, vocab]
    return tokens, logits


def mine(model, config, ids, dtype):
    """Your engine: one prefill call, then 63 single-token decode calls."""
    P = ids.shape[1]
    w = unwrap(model, config, max_pos=P + N_NEW)
    cache = allocate_kv_cache(w, max_batch=1, max_seq=P + N_NEW, dtype=dtype, device=DEVICE)

    # prefill: whole prompt at positions 0..P-1, keep only the last token's logits
    pos = torch.arange(P, device=DEVICE)[None]
    logits = step_dense_kv(w, cache, ids, pos, start_pos=0)[:, -1]

    tokens, all_logits = [], []
    for step in range(N_NEW):
        nxt = logits.argmax(-1, keepdim=True)          # greedy pick   [1, 1]
        tokens.append(nxt.item())
        all_logits.append(logits[0])
        if step == N_NEW - 1:
            break
        p = P + step                                   # absolute position of `nxt`
        logits = step_dense_kv(w, cache, nxt, torch.tensor([[p]], device=DEVICE), start_pos=p)[:, -1]

    return torch.tensor(tokens, device=DEVICE), torch.stack(all_logits)


@pytest.mark.parametrize("dtype,logit_atol", [
    (torch.float32, 1e-3),     # strict numeric check
    (torch.float16, None),     # fp16: tokens must match; logits differ by rounding (~0.1)
])
def test_dense_kv_matches_generate(dtype, logit_atol):
    if dtype == torch.float16 and DEVICE == "cpu":
        pytest.skip("fp16 needs a GPU")

    model, config = load(dtype=dtype, device=DEVICE)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    enc = tok(PROMPT, return_tensors="pt").to(DEVICE)

    ref_tokens, ref_logits = reference(model, tok, enc.input_ids, enc.attention_mask)
    my_tokens, my_logits = mine(model, config, enc.input_ids, dtype)

    # 1. tokens: 100% identical
    mismatch = (my_tokens != ref_tokens).nonzero()
    assert mismatch.numel() == 0, (
        f"first mismatch at generated step {mismatch[0].item()}: "
        f"mine={my_tokens[mismatch[0]].item()} ref={ref_tokens[mismatch[0]].item()}"
    )

    # 2. logits: close
    diff = (my_logits.float() - ref_logits.float()).abs().max().item()
    print(f"{dtype}: max logit diff = {diff:.2e}")
    if logit_atol is not None:
        assert diff < logit_atol, f"max logit diff {diff:.2e} >= {logit_atol}"