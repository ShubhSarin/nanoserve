# Part 1: Key Concepts in LLM Serving

## Welcome

When you call `model.generate()` in HuggingFace, a prompt goes in and text comes out. Serving that model to many users at once turns out to be less about neural networks and more about operating systems: memory allocation, page tables, caches and schedulers.

NanoServe is a small inference engine that makes this visible. It runs Qwen2.5-0.5B in plain PyTorch, with no custom GPU kernels, and re-implements the ideas behind production systems such as vLLM. This page walks through those ideas in the order you need them.

By the end you should be able to explain:

- why generating text is slow in a different way from reading a prompt,
- what the KV cache stores, and why a naive one wastes most of its memory,
- how paging removes that waste, and how a block table works,
- how requests of different lengths share one GPU step (continuous batching),
- how identical prompt prefixes get computed only once (prefix caching).

You do not need CUDA experience. You do need to be comfortable reading matrix shapes. Code excerpts come from the NanoServe source.

---

## Key Concepts and Terminology

### 1. One Model, Two Jobs

The model runs the same layers in two very different situations.

**Prefill** reads the user's prompt. If the prompt has $P$ tokens, all $P$ go through the network together as one matrix $X$ of shape $[P, d]$, where $d = 896$ is the hidden size of Qwen2.5-0.5B. Every linear layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, the MLP) is a matrix times matrix multiply.

**Decode** writes the answer. Each pass handles exactly one new token per sequence, shape $[1, d]$, and the answer is produced one token per pass.

![Prefill vs. decode](images/prefill_vs_decode.jpg)

*Figure 1. Prefill pushes many tokens through each weight matrix at once. Decode pushes one token through the same weights, then waits for memory.*

The difference shows up when you count arithmetic against memory traffic. Take one weight matrix $W \in \mathbb{R}^{d \times d'}$ stored in fp16 (2 bytes per number), applied to $n$ tokens:

$$
\text{arithmetic intensity} = \frac{\text{FLOPs}}{\text{bytes moved}} \approx \frac{2\,n\,d\,d'}{2\,d\,d'} = n
$$

The weights have to travel from VRAM to the compute units once per pass, no matter how many tokens use them. So the intensity equals $n$, the number of tokens that share that one trip.

A Colab T4 does roughly 65 TFLOP/s in fp16 and moves roughly 320 GB/s from memory<sup>[1](#fn1)</sup>. To keep its math units busy it needs about 200 FLOPs for every byte it reads.

| | Prefill | Decode |
|---|---|---|
| Tokens per pass ($n$) | $P$ (hundreds to thousands) | 1 per sequence |
| Intensity | High, above the ~200 line | About 1, far below it |
| Limited by | **Compute** (compute-bound) | **Memory bandwidth** (memory-bound) |
| Shape of the work | matrix × matrix | vector × matrix |

> **You Should Know**
>
> *Compute-bound* means the math units are the bottleneck. *Memory-bound* means they sit idle waiting for data. Decode is memory-bound: each weight is read from VRAM, used for a single multiply-add, and dropped.
>
> This is the reason batching helps. If 8 sequences decode in the same pass, $n = 8$ and the same weight read now serves 8 tokens.

The rest of the project is about exploiting this one fact. Day 2 raises $n$ by packing sequences together. Day 3 raises it by verifying several guessed tokens per pass.

### 2. Attention in One Picture

Each layer turns $X$ into three matrices with learned weights:

$$
Q = XW_q, \qquad K = XW_k, \qquad V = XW_v
$$

Think of $Q$ as what each token is looking for, $K$ as what each token offers to be matched against, and $V$ as the content it hands over when matched. Attention scores every query against every key, then mixes the values:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right)V,
\qquad
M_{ij} = \begin{cases} -\infty & j > i \\ 0 & j \le i \end{cases}
$$

Here $d_k = 64$ is the head dimension. The matrix $M$ is the **causal mask**. During text generation, token $i$ may only look at tokens $0 \dots i$. Looking ahead would mean peeking at the answer.

Qwen2.5-0.5B has 14 query heads but only 2 key/value heads, a layout called grouped-query attention<sup>[2](#fn2)</sup>. That makes $K$ and $V$ much smaller than $Q$, which will matter when we size the cache.

Here is the score matrix for a four-token prompt, `The cat sat on`, followed by the first decode step:

```text
 PREFILL  (4 tokens at once)                 DECODE  (1 new token: "the")

          keys                                       keys
          The   cat   sat   on                       The  cat  sat  on  the
   The   [ ok   -inf  -inf  -inf ]            the  [ ok   ok   ok   ok  ok ]
   cat   [ ok   ok    -inf  -inf ]                    └ one row, nothing masked
   sat   [ ok   ok    ok    -inf ]
   on    [ ok   ok    ok    ok   ]

   4 x 4 = 16 scores, upper triangle masked     1 x 5 = 5 scores
```

*Figure 2. Prefill scores every token against every earlier token. Decode scores one token against everything so far.*

In code this is one line, and it works for both phases. A key is blocked when its position is later than the query's position:

```python
mask = k_pos > q_pos          # True = "this key is in the future, block it"
```

On prefill this produces the triangle. On decode, $q$ is the newest position, so nothing is in its future and the mask is all `False`.

> **You Should Know**
>
> The score matrix has shape $[P, P]$. Going from a 500-token prompt to a 2,000-token prompt makes it 16 times larger, not 4 times. Long prompts get expensive quickly.

### 3. The KV Cache

Look at what decode needs. To produce token 5, the new token's query must be matched against the keys and values of tokens 1 to 4. Those were already computed during prefill. Recomputing them at every step would turn each decode step into a prefill over the whole history.

So we store each token's $K$ and $V$ rows the first time they are computed. This stored collection is the **KV cache**. A decode step then computes one new row of each and appends it:

```text
 K cache before        new row         K cache after
 ┌───────────┐       ┌───────┐        ┌───────────┐
 │ k0   The  │       │       │        │ k0        │
 │ k1   cat  │   +   │ k4    │   =    │ k1        │
 │ k2   sat  │       └───────┘        │ k2        │
 │ k3   on   │                        │ k3        │
 └───────────┘                        │ k4   <- new
                                      └───────────┘
 (the V cache grows the same way)
```

*Figure 3. A decode step appends one row to the cache. It never recomputes old rows.*

The first NanoServe cache is a single pre-allocated tensor (`src/nano_serve/kv_dense.py`):

```python
# [layers, batch, K/V, kv_heads, positions, head_dim]
shape = (24, max_batch, 2, 2, max_seq, 64)
cache = torch.zeros(shape)        # allocated ONCE, never resized
```

New rows are written in place with slice assignment (`cache[i, :B, 0, :, start_pos:end_pos] = k`), not with `torch.cat`. Concatenating would allocate a new tensor and copy the entire history at every step.

`max_batch` is the number of sequences that can run at once. Each one owns a slot in the second axis.

#### What it costs

The size of one slot is

$$
\text{bytes} = L \times 2 \times H_{kv} \times T_{\max} \times d_k \times b
$$

With $L = 24$ layers, $H_{kv} = 2$, $T_{\max} = 2048$, $d_k = 64$ and $b = 2$ bytes (fp16), that is $25{,}165{,}824$ bytes, about **25 MB per slot**.

The trouble is that you do not know in advance whether a reply will be 40 tokens or 2,000, so every slot reserves the worst case:

```text
 max_seq = 2048, the chat is actually 140 tokens long

 [██ used: 140 ██][░░░░░░░░░ reserved but empty: 1908 ░░░░░░░░░]
                   └────────────── 93% wasted ──────────────┘
```

Nobody else can use that space. With mixed lengths between 73 and 2,048 tokens, a dense cache wastes more than 60% of its memory.

> **You Should Know**
>
> Positions are 0-indexed. The $N$-th token sits at position $N - 1$. Mixing up "token number" and "position" is the classic off-by-one bug in this kind of code.

Two more costs are worth knowing about:

- **No sharing.** Ten users with the same 500-token system prompt each compute and store the same 500 rows.
- **Static batches stall.** In a fixed batch of 4, a user who finishes after 12 tokens leaves their slot idle until the slowest user is done.

### 4. Paging: Virtual Memory for the KV Cache

Operating systems solved the same problem for RAM decades ago. They stopped giving each program one huge contiguous region and started handing out small fixed-size pages on demand.

NanoServe cuts the KV memory into **blocks** of 16 token slots. A sequence takes a new block only when it crosses a 16-token boundary. At most 15 slots can ever be empty per sequence, in the last block.

![Dense vs. paged KV cache](images/dense_vs_paged_kv.jpg)

*Figure 4. Left: dense slots reserve the maximum for everyone. Right: each sequence holds a list of block ids pointing into a shared pool.*

The sequence still thinks its tokens sit at positions 0, 1, 2, and so on. A small list called the **block table** translates a logical position into a physical location:

$$
\text{block} = \text{table}\left[\left\lfloor \frac{p}{16} \right\rfloor\right],
\qquad
\text{slot} = p \bmod 16
$$

```text
 Sequence with 37 tokens needs ceil(37/16) = 3 blocks

   logical block:      0           1           2
   block_table:      [ 7,          2,          9 ]
                       │           │           │
   physical pool:  [0][1][2*][3][4][5][6][7*][8][9*]      (* = used)

 Token at position 21:   21 // 16 = 1   ->  table[1] = 2
                         21 %  16 = 5   ->  slot 5
                         => physical block 2, slot 5
```

*Figure 5. The physical blocks do not need to be neighbors. Any free block will do.*

Waste drops from 60 to 80 percent down to under 4 percent, because the only empty slots left are the tail of each sequence's last block.

#### The block manager

`BlockManager` (`src/nano_serve/block_manager.py`) never touches a GPU tensor. It is plain bookkeeping with three main fields:

| Field | Meaning |
|---|---|
| `free_blocks` | block ids nobody is using |
| `block_tables` | for each sequence, its list of block ids |
| `ref_counts` | how many sequences currently use each block (used for sharing in section 6) |

When a sequence outgrows its last block, `append_slot` grabs one more:

```python
needed = (new_num_tokens + block_size - 1) // block_size     # ceil division
while len(table) < needed:
    table.append(self._alloc_block())
```

When a sequence finishes, `free_seq` returns its blocks to the pool for the next request.

#### Writing and reading scattered blocks

The pool tensor has the shape `(layers, num_blocks, 2, kv_heads, 16, head_dim)`. Its second axis is a block id, not a user slot.

To **write**, every new token gets its own `(block, slot)` pair from the formula above, and one indexed assignment stores them all at once (`src/nano_serve/paged_attention.py`):

```python
write_blocks.append(s.block_table[pos // 16])   # which physical block
write_offsets.append(pos % 16)                  # which slot inside it

kv_pool[i, wb_t, 0, :, wo_t] = k                # every token's K in one scatter
kv_pool[i, wb_t, 1, :, wo_t] = v
```

Entry $t$ of `wb_t` and entry $t$ of `wo_t` together say where token $t$ goes, so this is equivalent to a loop over tokens but launches one GPU operation instead of many.

To **read**, a sequence gathers its blocks into one contiguous strip and trims the unused tail:

```python
k_all = kv_pool[i, bids, 0].permute(1, 0, 2, 3).reshape(H_kv, num_used * 16, D)[:, :end_pos]
```

After that, the attention math is identical to the dense version. Paging changes where $K$ and $V$ come from and leaves the math alone.

> **You Should Know**
>
> The gather makes a temporary copy of the sequence's blocks in VRAM at every layer. A production kernel such as vLLM's PagedAttention reads the scattered blocks directly, with no copy. NanoServe accepts the copy to stay readable.

### 5. Ragged Batching and Continuous Batching

With paging in place, different sequences can sit in different phases within the same forward pass: one prefilling 23 tokens, one decoding a single token, one recomputing 18 tokens.

Padding them all to the same length would waste compute. Instead, `step_paged_kv` glues every sequence's new tokens end to end into one flat strip:

![Ragged continuous batching](images/ragged_continuous_batch.jpg)

*Figure 6. Three sequences in three different phases become one 42-token strip with no padding. The bottom panel shows what happens when the pool runs out of blocks.*

```text
 flat strip:  [ seq 0: 23 tokens ][ seq 1: 1 ][ seq 2: 18 tokens ]     total = 42
 every weight matmul runs once on [42, 896]
```

All the weight multiplications (`q_proj`, `k_proj`, `v_proj`, `o_proj`, the MLP) run once on this strip. That is where the efficiency comes from: seq 1's single decode token shares the weight read with seq 0's prefill, which raises $n$ in the intensity formula.

Attention is the exception. It loops over sequences, because a token may only look at its own sequence's cache, and each sequence has its own blocks and its own length. Tokens from different sequences must never attend to each other.

By default the function keeps only the last token's logits per sequence (`last_token_only=True`), since only that position predicts the next token. Slicing before the large $[896, 151936]$ vocabulary matrix saves compute. Day 3 turns this off to get logits for every position.

#### Continuous batching

A static batch waits for its slowest member. The `Scheduler` (`src/nano_serve/scheduler.py`) instead re-packs the batch after **every token**. When a sequence hits `eos` or `max_new_tokens`, its blocks are freed, and on the very next step a waiting request takes its place. This is also called iteration-level batching.

### 6. Prefix Caching

If ten requests start with the same system prompt, why compute those rows ten times? Blocks that hold identical content can be shared. The question is how to recognize identical content.

Hashing each 16-token chunk on its own is wrong. Attention is causal, so the $K$ and $V$ rows of tokens 16 to 31 depend on everything in tokens 0 to 15. The same words after a different opening ("You are a pirate" versus "You are a lawyer") give different rows.

So each block's hash includes its parent's hash:

$$
h_k = H\big(h_{k-1},\ (t_{16k}, \dots, t_{16k+15})\big), \qquad h_{-1} = 0
$$

Block $k$ is a cache hit if and only if the entire prefix from token 0 through block $k$ matches. In code:

```python
h = hash((parent_hash, tuple(chunk)))
```

![Prefix caching with warm-block resurrection](images/prefix_cache_merkle.jpg)

*Figure 7. Top: chained hashes let two sequences share their common prefix blocks (`ref_count = 2`). Bottom: freed blocks stay in the free list with their hash intact, so a later request can pull them back.*

#### Warm blocks

When a sequence finishes, its blocks are freed but their hashes are deliberately left in `prefix_cache`. They are added to the back of `free_blocks`. New allocations pop from the front, so the **oldest** freed block is evicted first and only then loses its hash.

If a new request with the same prompt arrives while those blocks are still waiting, `allocate_seq` finds the hash, removes the block from the free list, sets `ref_counts[bid]` back to 1, and skips prefilling those tokens. This is why prefix caching works even when requests arrive one after another.

> **You Should Know**
>
> There is an edge case. If a prompt is exactly 32 tokens and both blocks are cached, skipping both would feed 0 tokens to the model, leaving no logits to pick the first answer token. So the code only reuses a block when `start + block_size < len(token_ids)`. The last block is always recomputed, which also guarantees the model never writes into a shared block.

### 7. Running Out of Memory

What if every running sequence keeps growing until `free_blocks` is empty? The scheduler uses **evict and recompute**:

1. Pick the newest running sequence (LIFO), so the oldest ones can finish and release memory sooner.
2. Free all of its blocks and set `cached_tokens = 0`. Keep every token it already generated in `output_ids`.
3. Park it at the front of the `preempted` queue. It resumes before any brand-new request once blocks free up.

On resume, its whole history (prompt plus generated tokens) is recomputed in one parallel prefill pass. Prefill is compute-bound and fast, so recomputing a short sequence is often cheaper than copying its blocks to CPU memory and back over PCIe.

### 8. One Formula, Four Behaviors

The scheduler builds each sequence's input for a step with this expression:

```python
PagedSeqInput(
    token_ids=seq.all_tokens[seq.cached_tokens:],
    start_pos=seq.cached_tokens,
    block_table=bm.block_tables[seq.seq_id],
)
```

Everything that has been discussed falls out of one slice:

| Situation | `cached_tokens` | What gets fed to the model |
|---|---|---|
| Fresh prompt | 0 | the whole prompt (prefill) |
| Prefix cache hit | 32 | only the tokens after the first 32 |
| Normal decode | `num_tokens - 1` | just the newest token |
| Resumed after eviction | 0, with `all_tokens = prompt + output_ids` | everything again, in one pass |

---

## How We Know It Works

A hand-written engine is only useful if it produces the same text as the reference. Each stage is tested against the previous one.

```text
 HF generate()  ═══  Day 1 dense KV  ═══  Day 2 paged + scheduler  ═══  Day 3 speculative
        (each ═══ is a test that the output must match exactly)
```

**Gate 1** (`tests/test_day1_dense_kv.py`) runs the same prompt through HuggingFace's `generate(do_sample=False)` and through the hand-built prefill-plus-decode loop for 64 tokens. It asserts that all tokens are identical and, in fp32, that the largest logit difference is below `1e-3`. Checking logits as well as tokens matters: a subtle RoPE bug would still produce readable English, but it would shift the logits.

Greedy decoding is used so that "identical" has a precise meaning. With random sampling, two correct runs would still differ.

**Gate 2** (`tests/test_day2_paged_sched.py`) asserts three things against live Qwen2.5-0.5B weights:

- on mixed lengths from 73 to 2,048 tokens, dense KV wastes over 60% of memory and paged KV under 4%,
- two prompts sharing a system prompt hit the prefix cache, share physical blocks (`ref_counts == 2`) and generate tokens identical to Day 1,
- three sequences forced through a tiny 5-block pool trigger real preemptions, still match Day 1 token for token, and leak no blocks.

---

## Where NanoServe Simplifies Reality

Every design here trades something for readability. These are the main gaps to a production engine:

1. **Single process.** Python randomizes `hash()` per process, so prefix hashes only match inside one server process. Sharing across workers needs a deterministic hash such as xxHash or BLAKE2.
2. **Gather copies.** Attention copies each sequence's blocks into a temporary tensor. Fused kernels avoid it.
3. **No chunked prefill.** A 2,048-token prompt admitted next to decoding users runs in a single step, which makes those users' next tokens arrive late.
4. **Conservative admission.** The scheduler checks free blocks before looking for prefix hits, so a prompt that would reuse 90% of its blocks may wait one turn longer than needed.
5. **Linear list operations.** `free_blocks.pop(0)` and `.remove(bid)` are $O(N)$. Fine for thousands of blocks, but at 100k+ blocks you would switch to an insertion-ordered `dict`.
6. **No single-sequence limit check.** A prompt larger than the whole pool would sit in `preempted` forever.

---

## What Comes Next

Decode is memory-bound, which means the weight read is the expensive part and the math is almost free. That suggests a trick. If one pass over the weights can verify 5 tokens for roughly the cost of 1, we only need a cheap way to guess 4 of them.

**Speculative decoding** does exactly that. A small draft model proposes 4 tokens. The large target model checks all of them in a single batched forward pass, which is the reason `last_token_only=False` exists. Accepted tokens are kept, the first rejected token is replaced with a corrected one, and the rejected tokens' cache entries are rolled back with `BlockManager.truncate_seq`. With the right acceptance rule the output distribution is identical to sampling from the target model alone.

In the intensity formula from section 1, this raises $n$ from 1 to 5 without adding users.

---

## Footnotes

<a id="fn1"></a>**[1]** Approximate datasheet figures for an NVIDIA T4. Real kernels reach a fraction of the peak, but the ratio of roughly 200 FLOPs per byte is the useful part. Decode sits about two orders of magnitude below it.

<a id="fn2"></a>**[2]** With grouped-query attention, 7 query heads share each key/value head, so the cache is 7 times smaller than it would be with 14 separate KV heads. Before attention, `repeat_interleave(7, dim=1)` expands the 2 KV heads to 14 so that query head $h$ pairs with KV head $\lfloor h / 7 \rfloor$.
