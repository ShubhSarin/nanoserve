from dataclasses import dataclass, field
from nano_serve.block_manager import BlockManager
from nano_serve.paged_attention import PagedSeqInput

@dataclass
class Sequence:
    seq_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)
    status: str = "waiting"
    cached_tokens: int = 0
    
    @property
    def all_tokens(self) -> list[int]:
        return self.prompt_ids + self.output_ids
    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

class Scheduler:
    def __init__(self, block_manager: BlockManager, max_batch_size: int = 8, eos_token_id: int | None = None):
        self.block_manager = block_manager
        self.max_batch_size = max_batch_size
        self.eos_token_id = eos_token_id
        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self.preempted: list[Sequence] = []
        self._next_seq_id: int = 0
        self.num_preemptions: int = 0
    
    def add_request(self, prompt_ids: list[int], max_new_tokens: int) -> Sequence:
        seq = Sequence(seq_id=self._next_seq_id, prompt_ids=list(prompt_ids), max_new_tokens=max_new_tokens)
        self._next_seq_id += 1
        self.waiting.append(seq)
        return seq
    
    def _preempt_last(self) -> Sequence:
        seq = self.running.pop()
        self.block_manager.free_seq(seq.seq_id)
        seq.cached_tokens = 0
        seq.status = "preempted"
        self.preempted.insert(0, seq)
        self.num_preemptions += 1
        return seq
    
    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running or self.preempted)

    def schedule(self) -> list[PagedSeqInput]:
        bm = self.block_manager

        i = 0
        while i < len(self.running):
            seq = self.running[i]
            needs_block = len(bm.block_tables[seq.seq_id]) * bm.block_size < seq.num_tokens
            while needs_block and not bm.free_blocks:
                victim = self._preempt_last()
                if victim is seq:
                    break
            if seq.status == "running":
                bm.append_slot(seq.seq_id, seq.num_tokens)
                i += 1

        while len(self.running) < self.max_batch_size:
            queue = self.preempted if self.preempted else self.waiting
            if not queue:
                break
            seq = queue[0]
            if not bm.can_allocate(seq.num_tokens):
                break
            queue.pop(0)
            seq.cached_tokens = bm.allocate_seq(seq.seq_id, seq.all_tokens)
            seq.status = "running"
            self.running.append(seq)

        return [
            PagedSeqInput(
                token_ids=seq.all_tokens[seq.cached_tokens:],
                start_pos=seq.cached_tokens,
                block_table=bm.block_tables[seq.seq_id],
            )
            for seq in self.running
        ]

    def update(self, next_token_ids: list[int]) -> list[Sequence]:
        finished: list[Sequence] = []
        still_running: list[Sequence] = []

        for seq, tok in zip(self.running, next_token_ids):
            seq.cached_tokens = seq.num_tokens
            seq.output_ids.append(tok)
            hit_eos = self.eos_token_id is not None and tok == self.eos_token_id
            if len(seq.output_ids) >= seq.max_new_tokens or hit_eos:
                seq.status = "finished"
                self.block_manager.free_seq(seq.seq_id)
                finished.append(seq)
            else:
                still_running.append(seq)

        self.running = still_running
        return finished
