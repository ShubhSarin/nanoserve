"""Gate 2: Paged KV, prefix caching, continuous batching, preemption, and KV waste."""
import pytest
import torch
from transformers import AutoTokenizer

from nano_serve.model_wrapper import MODEL_ID, load, unwrap
from nano_serve.kv_dense import allocate_kv_cache, step_dense_kv
from nano_serve.block_manager import BlockManager
from nano_serve.paged_attention import allocate_paged_kv_pool, step_paged_kv
from nano_serve.scheduler import Scheduler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
BLOCK_SIZE = 16


def dense_greedy(w, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
    P = len(prompt_ids)
    cache = allocate_kv_cache(w, max_batch=1, max_seq=P + max_new_tokens, dtype=DTYPE, device=DEVICE)
    pos = torch.arange(P, device=DEVICE)[None]
    logits = step_dense_kv(w, cache, ids, pos, start_pos=0)[:, -1]

    out = []
    for step in range(max_new_tokens):
        nxt = logits.argmax(-1, keepdim=True)
        out.append(nxt.item())
        if step == max_new_tokens - 1:
            break
        p = P + step
        logits = step_dense_kv(w, cache, nxt, torch.tensor([[p]], device=DEVICE), start_pos=p)[:, -1]
    return out


def run_paged_engine(w, prompts: list[list[int]], max_new_tokens: int, num_blocks: int, max_batch_size: int = 8):
    bm = BlockManager(num_blocks=num_blocks, block_size=BLOCK_SIZE)
    kv_pool = allocate_paged_kv_pool(w, num_blocks=num_blocks, block_size=BLOCK_SIZE, dtype=DTYPE, device=DEVICE)
    sched = Scheduler(bm, max_batch_size=max_batch_size, eos_token_id=None)

    seqs = [sched.add_request(p, max_new_tokens=max_new_tokens) for p in prompts]
    prefix_hits = 0
    seen_running = set()

    while sched.has_unfinished():
        batch = sched.schedule()

        for s in sched.running:
            if s.seq_id not in seen_running:
                seen_running.add(s.seq_id)
                prefix_hits += s.cached_tokens

        logits = step_paged_kv(w, kv_pool, batch, block_size=BLOCK_SIZE, last_token_only=True)
        next_tokens = logits.argmax(-1).tolist()
        sched.update(next_tokens)

    assert len(bm.free_blocks) == num_blocks, "KV block leak detected!"
    return [s.output_ids for s in seqs], prefix_hits, sched.num_preemptions


def test_block_manager_and_kv_waste():
    bm = BlockManager(num_blocks=6, block_size=4)
    c0 = bm.allocate_seq(0, [1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert c0 == 0 and len(bm.block_tables[0]) == 3 and len(bm.free_blocks) == 3

    c1 = bm.allocate_seq(1, [1, 2, 3, 4, 5, 6, 7, 8, 99])
    assert c1 == 8
    assert bm.block_tables[1][:2] == bm.block_tables[0][:2]
    assert bm.ref_counts[bm.block_tables[0][0]] == 2

    bm.free_seq(0)
    assert bm.ref_counts[bm.block_tables[1][0]] == 1
    bm.free_seq(1)
    assert len(bm.free_blocks) == 6

    c2 = bm.allocate_seq(2, [1, 2, 3, 4, 5, 6, 7, 8, 77])
    assert c2 == 8 and len(bm.free_blocks) == 3
    bm.append_slot(2, 13)
    assert len(bm.block_tables[2]) == 4
    bm.free_seq(2)
    assert len(bm.free_blocks) == 6

    seq_lengths = [73, 141, 205, 269, 333, 401, 519, 777, 1031, 2048]
    max_seq = 2048
    total_tokens = sum(seq_lengths)

    dense_slots = len(seq_lengths) * max_seq
    dense_waste = (dense_slots - total_tokens) / dense_slots

    paged_slots = sum(((n + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE for n in seq_lengths)
    paged_waste = (paged_slots - total_tokens) / paged_slots

    assert dense_waste > 0.60, f"expected dense waste > 60%, got {dense_waste:.1%}"
    assert paged_waste < 0.04, f"expected paged waste < 4%, got {paged_waste:.1%}"


@pytest.fixture(scope="module")
def model_and_tok():
    model, config = load(dtype=DTYPE, device=DEVICE)
    w = unwrap(model, config, max_pos=512)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    return w, tok


def test_paged_prefix_cache_matches_dense(model_and_tok):
    w, tok = model_and_tok
    shared_sys = (
        "You are a helpful systems engineering assistant. "
        "Always explain concepts clearly, concisely, and from first principles. "
        "Focus on memory layout, throughput, and latency trade-offs. "
    )
    prompts = [
        tok.encode(shared_sys + "What is PagedAttention?"),
        tok.encode(shared_sys + "What is continuous batching?"),
    ]
    n_new = 24

    expected = [dense_greedy(w, p, n_new) for p in prompts]
    got, prefix_hits, _ = run_paged_engine(w, prompts, max_new_tokens=n_new, num_blocks=32)

    assert prefix_hits >= BLOCK_SIZE, f"expected prefix cache hit >= {BLOCK_SIZE}, got {prefix_hits}"
    assert got == expected


def test_preemption_matches_dense(model_and_tok):
    w, tok = model_and_tok
    prompts = [
        tok.encode("The capital of France is Paris. Its history began"),
        tok.encode("In computer architecture, a CPU cache is a hardware"),
        tok.encode("Quantum mechanics describes the physical properties of nature"),
    ]
    n_new = 20

    expected = [dense_greedy(w, p, n_new) for p in prompts]
    got, _, preemptions = run_paged_engine(w, prompts, max_new_tokens=n_new, num_blocks=5, max_batch_size=3)

    assert preemptions > 0, "expected tight block pool to trigger at least one preemption"
    assert got == expected
