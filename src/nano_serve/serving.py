import itertools
import math
import time
from threading import Lock

from .block_manager import BlockManager


class Runtime:
    def __init__(self, mock):
        self.mock = mock
        self.manager = BlockManager(128)
        self.lock = Lock()
        self.ids = itertools.count(1)
        self.lengths = {}
        self.reserved = {}
        self.hits = self.lookups = 0
        if not mock:
            import torch
            from transformers import AutoTokenizer
            from .model_wrapper import load, unwrap
            from .paged_attention import allocate_paged_kv_pool
            from .speculative import SpeculativeEngine

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32

            def weights(size):
                return unwrap(*load(f"Qwen/Qwen2.5-{size}-Instruct", dtype, device))

            self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
            self.engine = SpeculativeEngine(weights("0.5B"), weights("3B"))
            self.pool = allocate_paged_kv_pool(self.engine.target, self.manager.num_blocks,
                                               self.manager.block_size, dtype, device)

    def encode(self, messages):
        if self.mock:
            return list("\n".join(f"{m['role']}: {m['content']}" for m in messages).encode())
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                  tokenize=True, return_dict=False)

    def reserve(self, length):
        bm = self.manager
        count = math.ceil(length / bm.block_size)
        with self.lock:
            if sum(self.reserved.values()) + count > bm.num_blocks:
                return None
            sid = next(self.ids)
            self.reserved[sid] = count
            return sid

    def release(self, sid, tokens):
        with self.lock:
            tokens.close()
            self.manager.free_seq(sid)
            self.lengths.pop(sid, None)
            self.reserved.pop(sid, None)

    def snapshot(self):
        with self.lock:
            bm = self.manager
            owners = [[] for _ in bm.ref_counts]
            for sid, table in bm.block_tables.items():
                for bid in table:
                    owners[bid].append(sid)
            blocks = []
            for bid, refs in enumerate(bm.ref_counts):
                status = "shared" if refs > 1 else "active" if refs else (
                    "warm" if bm.block_hashes[bid] is not None else "free")
                blocks.append(dict(id=bid, ref_count=refs, status=status, seq_ids=owners[bid]))
            used = bm.num_blocks - len(bm.free_blocks)
            waste = sum(-length % bm.block_size for length in self.lengths.values())
            return dict(num_blocks=bm.num_blocks, block_size=bm.block_size, mock=self.mock,
                        free_count=len(bm.free_blocks), used_count=used, blocks=blocks,
                        shared_count=sum(r > 1 for r in bm.ref_counts), num_preemptions=0,
                        prefix_cache_size=len(bm.prefix_cache), prefix_hits=self.hits,
                        prefix_lookups=self.lookups, waste_pct=100 * waste / max(1, used * bm.block_size))

    def generate(self, sid, prompt, request):
        bm = self.manager
        spec = request.use_speculative
        initial = prompt[:-1] if spec and not self.mock else prompt
        with self.lock:
            start = bm.allocate_seq(sid, initial)
            self.hits += start // bm.block_size
            self.lookups += max(0, (len(initial) - 1) // bm.block_size)
            self.lengths[sid] = len(initial)
            try:
                if self.mock:
                    stream = self.simulate(sid, prompt, request)
                else:
                    stream = self.infer(sid, prompt, start, request)
                item = next(stream, None)
            except Exception:
                for bid in bm.block_tables[sid][start // bm.block_size:]:
                    if bm.block_hashes[bid] is not None:
                        bm.prefix_cache.pop(bm.block_hashes[bid])
                        bm.block_hashes[bid] = None
                raise
        try:
            while item is not None:
                if self.mock:
                    time.sleep(0.085)
                yield item
                with self.lock:
                    item = next(stream, None)
        finally:
            stream.close()

    def simulate(self, sid, prompt, request):
        answers = [
            "Paged attention divides a sequence into fixed-size blocks. A lookup table maps each logical position to physical memory. As the sequence grows, the allocator adds a block only when the last one fills up.",
            "A small draft model proposes several tokens at once. The target model verifies them in one forward pass. Accepted tokens stay in the sequence, and a correction replaces the first rejected proposal before the next round.",
            "Requests with the same opening tokens can read the same cached keys and values. Each new reader increases the reference count. When the last reader leaves, the block stays warm until another allocation needs its space."
        ]
        question = request.messages[-1].content.lower()
        index = 1 if "specul" in question else 2 if "prefix" in question else 0
        accepted = 0
        for i, word in enumerate(answers[index].split()[:request.max_tokens]):
            self.lengths[sid] = len(prompt) + i
            self.manager.append_slot(sid, len(prompt) + i)
            source = "target" if (i + sid) % 5 == 0 else "draft"
            accepted += source == "draft"
            yield (" " if i else "") + word, source if request.use_speculative else "paged", accepted / (i + 1)

    def infer(self, sid, prompt, start, request):
        from .speculative import _Cache, SpeculativeResult

        bm = self.manager
        cache = _Cache(self.engine.target, 0, bm.block_size, manager=bm, pool=self.pool, seq_id=sid)
        cache.cached_tokens = start
        stats = SpeculativeResult()
        temp = request.temperature

        def paged():
            ids = prompt[start:]
            for _ in range(request.max_tokens):
                scores = cache.append(ids, temp)[0]
                token = (scores.multinomial(1) if temp else scores.argmax()).item()
                yield token, "paged"
                ids = [token]

        stream = (self.engine.stream_generate(prompt, request.max_tokens, temp, target_cache=cache,
                                              stats=stats) if request.use_speculative else paged())
        pending = []
        try:
            for token, source in stream:
                self.lengths[sid] = cache.cached_tokens
                if token == self.tokenizer.eos_token_id:
                    break
                pending.append(token)
                text = self.tokenizer.decode(pending, skip_special_tokens=True)
                if text.endswith("\ufffd"):
                    text = ""
                else:
                    pending.clear()
                yield text, source, stats.acceptance_rate
        finally:
            stream.close()
