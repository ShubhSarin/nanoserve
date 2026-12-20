from dataclasses import dataclass, field
from typing import Iterator, Literal

import torch

from nano_serve.block_manager import BlockManager
from nano_serve.model_wrapper import UnwrappedModel
from nano_serve.paged_attention import PagedSeqInput, allocate_paged_kv_pool, step_paged_kv

Source = Literal["draft", "target"]


@dataclass
class SpeculativeResult:
    output_ids: list[int] = field(default_factory=list)
    token_sources: list[Source] = field(default_factory=list)
    total_draft_tokens: int = 0
    total_accepted_draft_tokens: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted_draft_tokens / self.total_draft_tokens if self.total_draft_tokens else 0.0


def rejection_sample(p: torch.Tensor, q: torch.Tensor, proposals: torch.Tensor):
    """Verify one or more independent draws from the same draft distribution."""
    accepted = torch.rand(proposals.shape, device=p.device) < p[proposals] / q[proposals]
    tokens = proposals.clone()
    count = int((~accepted).sum())
    if count:
        residual = (p - q).clamp_min_(0)
        tokens[~accepted] = torch.multinomial(residual / residual.sum(), count, replacement=True)
    return tokens, accepted


class _Cache:
    def __init__(self, model, capacity, block_size, *, manager=None, pool=None, seq_id=0):
        self.model = model
        self.seq_id = seq_id
        self.cached_tokens = 0
        if manager is not None:
            self.manager, self.pool = manager, pool
            return
        blocks = (capacity + block_size - 1) // block_size
        self.manager = BlockManager(blocks, block_size)
        self.manager.allocate_seq(seq_id, [])
        weight = model.embed_tokens.weight
        self.pool = allocate_paged_kv_pool(model, blocks, block_size, weight.dtype, weight.device)

    def append(self, ids, temperature, verify=False):
        bm = self.manager
        end = self.cached_tokens + len(ids)
        bm.append_slot(self.seq_id, end)
        seq = PagedSeqInput(ids, self.cached_tokens, bm.block_tables[self.seq_id])
        logits = step_paged_kv(self.model, self.pool, [seq], bm.block_size, last_token_only=not verify)
        self.cached_tokens = end
        return (logits.float() / temperature).softmax(-1) if temperature else logits

    def truncate(self, length):
        self.manager.truncate_seq(self.seq_id, length)
        self.cached_tokens = length


class SpeculativeEngine:
    def __init__(self, draft: UnwrappedModel, target: UnwrappedModel, block_size: int = 16):
        self.draft = draft
        self.target = target
        self.block_size = block_size

    def generate(self, prompt_ids, max_new_tokens, temperature=0.0, gamma=4) -> SpeculativeResult:
        result = SpeculativeResult()
        for token, source in self._decode(prompt_ids, max_new_tokens, temperature, gamma, result):
            result.output_ids.append(token)
            result.token_sources.append(source)
        return result

    def stream_generate(self, prompt_ids, max_new_tokens, temperature=0.0, gamma=4, *, target_cache=None, stats=None) -> Iterator[tuple[int, Source]]:
        yield from self._decode(prompt_ids, max_new_tokens, temperature, gamma, stats or SpeculativeResult(), target_cache)

    def _decode(self, prompt_ids, remaining, temperature, gamma, stats, target_cache=None):
        if not prompt_ids or remaining < 0 or temperature < 0 or gamma < 1:
            raise ValueError("Expected a nonempty prompt, nonnegative budget and temperature, and positive gamma")
        if not remaining:
            return

        def sample(scores):
            return torch.multinomial(scores, 1).item() if temperature else scores.argmax().item()

        capacity = len(prompt_ids) + remaining
        draft = _Cache(self.draft, capacity, self.block_size)
        target = target_cache or _Cache(self.target, capacity, self.block_size)
        try:
            if len(prompt_ids) > 1:
                for cache in (draft, target):
                    if cache.cached_tokens < len(prompt_ids) - 1:
                        cache.append(prompt_ids[cache.cached_tokens:-1], 0.0)
            pending = prompt_ids[-1]
            while remaining:
                # Both caches exclude the pending token at the start of a round.
                window = [pending]
                qs = []
                for _ in range(min(gamma, remaining)):
                    q = draft.append(window[-1:], temperature)[0]
                    qs.append(q)
                    window.append(sample(q))
                stats.total_draft_tokens += len(qs)
                base = target.cached_tokens + 1
                ps = target.append(window, temperature, verify=True)
                for i, (x, q) in enumerate(zip(window[1:], qs)):
                    if temperature:
                        draws, mask = rejection_sample(ps[i], q.to(ps.device), ps.new_tensor([x], dtype=torch.long))
                        token, accepted = draws.item(), mask.item()
                    else:
                        token = sample(ps[i])
                        accepted = token == x
                    if not accepted:
                        draft.truncate(base + i)
                        target.truncate(base + i)
                        pending = token
                        break
                    stats.total_accepted_draft_tokens += 1
                    remaining -= 1
                    yield x, "draft"
                    if not remaining:
                        return
                else:
                    pending = sample(ps[-1])
                    if remaining > 1:
                        draft.append(window[-1:], 0.0)
                remaining -= 1
                yield pending, "target"
        finally:
            draft.manager.free_seq(0)
            if target_cache is None:
                target.manager.free_seq(0)
