
class BlockManager:
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: list[int] = list(range(num_blocks))
        self.ref_counts: list[int] = [0] * num_blocks
        self.block_tables: dict[int, list[int]] = {}
        self.prefix_cache: dict[int, int] = {}
        self.block_hashes: list[int | None] = [None] * num_blocks
        
    def _alloc_block(self) -> int:
        bid = self.free_blocks.pop(0)
        if self.block_hashes[bid] is not None:
            self.prefix_cache.pop(self.block_hashes[bid], None)
            self.block_hashes[bid] = None
        self.ref_counts[bid] = 1
        return bid
    
    def _free_block(self, bid: int) -> None:
        self.ref_counts[bid] -= 1
        if self.ref_counts[bid] == 0:
            self.free_blocks.append(bid)
    
    def free_seq(self, seq_id: int)->None:
        seq_block_list = self.block_tables.pop(seq_id, [])
        for bid in seq_block_list:
            self._free_block(bid)
    
    def can_allocate(self, num_tokens: int)->bool:
        needed = (num_tokens + self.block_size - 1) // self.block_size
        return len(self.free_blocks) >= needed
    
    def append_slot(self, seq_id: int, new_num_tokens: int) -> None:
        table = self.block_tables[seq_id]
        needed = (new_num_tokens + self.block_size - 1) // self.block_size
        while len(table) < needed:
            block = self._alloc_block()
            table.append(block)
    
    @staticmethod
    def _hash_block(parent_hash: int, tokens: list[int]) -> int:
        return hash((parent_hash, tuple(tokens)))
    
    def allocate_seq(self, seq_id: int, token_ids: list[int]) -> int:
        table = []
        parent_hash = 0
        cached_tokens = 0
        prefix_hit = True
        for start in range(0, len(token_ids), self.block_size):
            chunk = token_ids[start : start + self.block_size]
            is_full = (len(chunk) == self.block_size)
            can_reuse = is_full and (start + self.block_size < len(token_ids))
            if prefix_hit and can_reuse:
                h = self._hash_block(parent_hash, chunk)
                if h in self.prefix_cache:
                    bid = self.prefix_cache[h]
                    if self.ref_counts[bid] == 0:
                        self.free_blocks.remove(bid)
                    self.ref_counts[bid] += 1
                    table.append(bid)
                    parent_hash = h
                    cached_tokens += self.block_size
                    continue
                else:
                    prefix_hit = False
            bid = self._alloc_block()
            table.append(bid)
            if is_full:
                h = self._hash_block(parent_hash, chunk)
                if h not in self.prefix_cache:
                    self.prefix_cache[h] = bid
                    self.block_hashes[bid] = h
                parent_hash = h
        
        self.block_tables[seq_id] = table
        return cached_tokens

    def truncate_seq(self, seq_id: int, new_num_tokens: int) -> None:
        table = self.block_tables[seq_id]
        needed = (new_num_tokens + self.block_size - 1) // self.block_size
        while len(table) > needed:
            self._free_block(table.pop())
            