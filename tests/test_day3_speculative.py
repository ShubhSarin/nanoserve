"""Gate 3 — rejection sampling, paged rollback and Qwen equivalence."""
from dataclasses import replace

import pytest
import torch
from transformers import AutoTokenizer

from nano_serve.block_manager import BlockManager
from nano_serve.kv_dense import allocate_kv_cache, step_dense_kv
from nano_serve.model_wrapper import MODEL_ID, load, unwrap
from nano_serve.speculative import SpeculativeEngine, rejection_sample


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


@pytest.fixture(scope="module")
def qwen():
    model, config = load()
    return unwrap(model, config, max_pos=128), AutoTokenizer.from_pretrained(MODEL_ID)


def assert_free(bm):
    assert not bm.block_tables and not any(bm.ref_counts)
    assert sorted(bm.free_blocks) == list(range(bm.num_blocks))


def empirical_kl(p, q, samples=20_000, bins=None):
    proposals = torch.multinomial(q, samples, replacement=True)
    draws, accepted = rejection_sample(p, q, proposals)
    assert accepted.float().mean().item() == pytest.approx(torch.minimum(p, q).sum().item(), abs=0.015)
    if bins is None:
        bins = torch.arange(len(p))
    expected = torch.zeros(int(bins.max()) + 1).scatter_add_(0, bins, p)
    observed = torch.bincount(bins[draws], minlength=len(expected)) / samples
    return torch.nn.functional.kl_div(expected.log(), observed, reduction="sum").item()


def test_rejection_and_rollback():
    p = torch.tensor([0.1, 0.2, 0.3, 0.4])
    q = torch.tensor([0.6, 0.3, 0.1, 0.0])
    assert empirical_kl(p, q) < 0.01
    bm = BlockManager(4, block_size=2)
    bm.allocate_seq(0, [1, 2, 3])
    bm.append_slot(0, 8)
    bm.truncate_seq(0, 3)
    assert len(bm.block_tables[0]) == len(bm.free_blocks) == 2
    bm.append_slot(0, 8)
    bm.free_seq(0)
    assert_free(bm)


def dense_logits(w, ids, count=1):
    cache = allocate_kv_cache(w, 1, len(ids) + count)
    start = 0
    for _ in range(count):
        positions = torch.arange(start, start + len(ids))[None]
        logits = step_dense_kv(w, cache, torch.tensor([ids]), positions, start)[0, -1]
        yield logits
        start += len(ids)
        ids = [logits.argmax().item()]


def dense_greedy(w, ids, count):
    return [row.argmax().item() for row in dense_logits(w, ids, count)]


def test_greedy_equivalence(qwen, monkeypatch):
    w, tokenizer = qwen
    ids = tokenizer.encode("The capital of France is")
    freed = []
    free = BlockManager.free_seq

    def track(manager, seq_id):
        free(manager, seq_id)
        freed.append(manager)

    monkeypatch.setattr(BlockManager, "free_seq", track)
    engine = SpeculativeEngine(w, w, block_size=2)
    result = engine.generate(ids, 7)
    assert result.output_ids == dense_greedy(w, ids, 7)
    assert result.token_sources == ["draft"] * 4 + ["target", "draft", "draft"]
    assert result.acceptance_rate == 1.0
    assert result.total_draft_tokens == result.total_accepted_draft_tokens == 6
    assert len(freed) == 2
    for manager in freed:
        assert_free(manager)

    draft = replace(w, lm_heads=lambda h: w.lm_heads(h).roll(1, -1))
    stream = SpeculativeEngine(draft, w, block_size=2).stream_generate(ids, 3)
    assert list(stream) == [(token, "target") for token in result.output_ids[:3]]
    assert len(freed) == 4
    for manager in freed:
        assert_free(manager)


def test_real_distributions_and_acceptance(qwen):
    w, tokenizer = qwen
    draft = replace(w, lm_heads=lambda h: w.lm_heads(h) * 0.8)
    engine = SpeculativeEngine(draft, w, block_size=2)
    for prompt in ('{"items": [1, 2, 3,', "Once upon a time in a quiet village"):
        ids = tokenizer.encode(prompt)
        logits = next(dense_logits(w, ids))
        p, q = logits.softmax(-1), (logits * 0.8).softmax(-1)
        # Sample the full vocabulary, then group the sparse tail for the KL estimate.
        bins = torch.full_like(p, 32, dtype=torch.long)
        bins[p.topk(32).indices] = torch.arange(32)
        assert empirical_kl(p, q, bins=bins) < 0.01
        result = engine.generate(ids, 6, temperature=1.0)
        accepted = result.token_sources.count("draft")
        assert len(result.output_ids) == len(result.token_sources) == 6
        assert result.total_accepted_draft_tokens == accepted
        assert 4 <= result.total_draft_tokens <= 18
        assert result.acceptance_rate == accepted / result.total_draft_tokens
