# Inside NanoServe (Days 1 & 2): How We Turned a Black-Box `model.generate()` Into a Tiny GPU Operating System

When you call `model.generate()` in HuggingFace, it feels like magic: prompt goes in, poem comes out.

Underneath, though, serving an LLM fast has almost nothing to do with "deep learning" and almost everything to do with **operating systems** — virtual memory, page tables, cache eviction, and scheduling. If you don't manage VRAM like an OS kernel, your shiny GPU spends 95% of its life twiddling its thumbs waiting on memory reads while wasting 70% of its RAM on empty air.

Here's the story of everything we built in **Day 1** and **Day 2** of NanoServe — what's actually happening to the tensors under the hood, why we made every design call, and the exact shortcuts/assumptions we knowingly took.

---

## 0. The Plot Twist of LLM Inference: One Model, Two Totally Different Jobs

Before touching a single line of code, you need one mental model that explains *everything* in LLM serving: **Prefill and Decode are practically different species.**

1. **Prefill (reading the user's prompt — say, $P$ tokens at once):**
   - All $P$ tokens march through the Transformer **together** as a big matrix $[B \cdot P, d]$.
   - Every linear layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `mlp`) is a juicy **matrix × matrix** multiply.
   - The GPU's Tensor Cores are finally earning their rent → **compute-bound**.

2. **Decode (spitting out the answer, 1 token at a time):**
   - Now you only have **1 new token** per sequence ($[B, d]$).
   - To produce that *one* token, the GPU still has to drag **every single weight** of the model + **the entire KV cache** across memory bandwidth from VRAM into the compute units.
   - Your Tensor Cores finish the math in a blink and then sit there staring at the memory bus → **memory-bandwidth-bound**.

![LLM Inference Regimes: Prefill vs. Decode](images/prefill_vs_decode.jpg)

Keep that picture in your head.
- **Day 1** is about taking off the HuggingFace training wheels and running raw prefill + decode with an explicit KV cache.
- **Day 2** is about packing as many sequences as possible onto the GPU at once (so that memory read of the model weights gets amortized across 8+ tokens instead of 1!) without blowing up VRAM.

---

## 1. Day 1: Popping the Hood & Building a Bare-Metal Transformer

### 1.1 Unwrapping HuggingFace (`src/nano_serve/model_wrapper.py`)

HuggingFace's `Qwen2ForCausalLM` is great for quick experiments, but it hides the engine under layers of `DynamicCache`, attention dispatchers, and flag checks. In `unwrap()`, we rip off the plastic cover and lay the parts out on the workbench:

```text
UnwrappedModel
├── embed_tokens   (token ID -> 896-dim vector)
├── layers[0..23]  (each just 7 raw modules: norm, q/k/v/o_proj, norm, mlp)
├── norm           (final RMSNorm)
├── lm_heads       (896 -> vocab logits; shares the exact same memory as embed_tokens!)
└── rope_cos, rope_sin  (precomputed [max_pos, 64] rotation tables)
```

Two nice hygiene choices we made right away:
- **Zero hardcoded magic numbers**: We read `num_heads` (14), `num_kv_heads` (2), `head_dim` (64), and `rope_theta` straight from `config`. That immediately tells us Qwen2.5-0.5B uses **Grouped-Query Attention (GQA)**: 7 query heads share each KV head (7× smaller KV cache right out of the box!).
- **Trust, but verify RoPE**: `sanity_check()` compares our hand-rolled `build_rope()` cosine/sine tables against HuggingFace's own `rotary_emb` (`atol=1e-5`). RoPE bugs are notoriously sneaky (the model still outputs English, just slightly dumber!), so catching them at line 1 saves hours.

### 1.2 The Pre-Allocated Static KV Cache (`src/nano_serve/kv_dense.py`)

If you naively do `past_k = torch.cat([past_k, new_k], dim=2)` every token, PyTorch allocates a brand-new buffer and copies the entire history over and over ($O(T^2)$ memory traffic). Instead, we carve out **one giant slab** before generation even starts:

```text
cache.shape = [24 layers, max_batch, 2 (K & V), 2 kv_heads, max_seq, 64 head_dim]
```

Then `step_dense_kv()` runs the **exact same 8-step loop** for both prefill ($T = P$) and decode ($T = 1$):

1. **Pre-attention RMSNorm** — normalize a copy `x`, leaving `hidden` clean for the residual highway.
2. **Project & split heads** — Q becomes `[B, T, 14, 64]`, K and V become `[B, T, 2, 64]`.
3. **Rotate Q and K (never V!)** — RoPE encodes *where* a token sits by rotating Q and K using their **absolute** `position_ids`. V carries *what* the token means, so rotating V would scramble content.
4. **In-place cache write** — `cache[i, :B, 0, :, start_pos:end_pos] = k.transpose(1, 2)`. No `torch.cat`, no new allocation — just drop the new K/V right into its slot.
5. **Read back `[0, end_pos)`** — grab all keys/values from token 0 up through the ones we just wrote.
6. **GQA fan-out** — `repeat_interleave(7, dim=1)` stretches the 2 KV heads into 14 so head `h` pairs with KV head `h // 7`.
7. **One causal mask to rule them all**:
   ```python
   mask = k_pos > q_pos   # True = "this key is in the future, block it!"
   ```
   - On **prefill** (`start_pos=0, T=P`), this automatically forms the classic upper-triangular causal triangle.
   - On **decode** (`start_pos=p, T=1`), `q_pos` is `p` and `k_pos` is `0..p`, so nothing is in the future (`mask` is all `False`) and the new token attends to the whole past!
   - We cast `scores` to `float32` before `softmax` (and cast back after) so `fp16` doesn't overflow/underflow into `NaN`s.
8. **Residuals + MLP** — add `o_proj(out)` back to `hidden`, then run `post_attention_layernorm` → `mlp` → add back to `hidden`.

### 1.3 Gate 1: The Reality Check (`tests/test_day1_dense_kv.py`)

Before getting fancy, we pitted our raw loop against `model.generate(do_sample=False)` for 64 tokens. **Result:** 64/64 bit-exact identical tokens and max logit drift `< 1e-3` in `fp32`. That gave us a rock-solid ground-truth oracle for Day 2.

### 1.4 So... What's Wrong With Day 1?

Day 1 works great for **1 user on a laptop**. Put it on a server and it falls apart in three ways:
1. **60–80% of your VRAM is literal empty air**: Because you don't know if a user's reply will be 40 tokens or 2,000 tokens, you have to reserve `max_seq = 2048` up front for *every* slot. A 140-token chat wastes >93% of its KV memory!
2. **Zero memory sharing**: Ten users hitting the same 500-token system prompt? Day 1 happily computes and stores the exact same 500 KV vectors ten separate times.
3. **The "Convoy Effect" (Static Batching)**: In a static batch of 4 users, if User A finishes in 12 tokens and User D writes a 600-token essay, User A's GPU slot sits completely idle for 588 steps waiting for the batch to finish.

---

## 2. Day 2: Virtual Memory for Attention, Prefix Sharing & Continuous Batching

Day 2 steals one of the best ideas in computer science history — **OS Virtual Memory Paging** — and applies it directly to the KV cache.

![Static Dense KV Cache vs. Paged KV Cache](images/dense_vs_paged_kv.jpg)

Instead of giving every sequence one giant contiguous slab of 2,048 slots, we chop the GPU's KV VRAM into small, fixed **16-token physical blocks** (`0, 1, 2, ...`). A sequence thinks its tokens live at contiguous positions `0, 1, 2, ...`, while a tiny **block table** (just a Python list of ints!) maps logical chunks to wherever free blocks happen to sit in VRAM:

```text
Token at position `pos`  ──►  physical block = block_table[pos // 16],  slot = pos % 16
```

Now a sequence only grabs a new 16-token block right when it crosses a 16-token boundary. What's the worst-case wasted VRAM per sequence? At most **15 empty slots** in its very last block — cutting KV waste from **60–80%** down to **<4%**!

---

### 2.1 The Page Table & Prefix Cache (`src/nano_serve/block_manager.py`)

`BlockManager` doesn't even know PyTorch exists — it's pure bookkeeping (`free_blocks`, `ref_counts`, `block_tables`, `prefix_cache`, `block_hashes`). Yet it pulls off two killer tricks:

#### Trick 1: Merkle-Chained Prefix Hashing
*"Wait — why not just hash each 16-token chunk by itself?"*

Because attention is **causal**! The KV vectors for tokens `16..31` depend on every token in `0..15`. If Prompt A starts with `"You are a pirate..."` and Prompt B starts with `"You are a lawyer..."`, even if tokens `16..31` happen to be the exact same words, their KV vectors at `16..31` are mathematically different.

So we chain each block's hash to its parent:
```python
h = hash((parent_hash, tuple(chunk)))
```
Now block `k` gets a cache hit **if and only if** the *entire* prefix from token 0 through block `k` matches!

#### Trick 2: Warm-Block Resurrection (Why Free Blocks Aren't Immediately Wiped)
Here's the sneaky part that makes prefix caching work even when requests arrive *one after another* instead of simultaneously:

![Parent-Hashed Prefix Caching & Warm-Block Resurrection](images/prefix_cache_merkle.jpg)

- When Seq A finishes, `free_seq` decrements `ref_counts[bid]`. When a block hits `0`, we push it to the **back** of `free_blocks` — **and deliberately leave its hash sitting in `prefix_cache`!**
- When someone needs a brand-new block, `_alloc_block()` pops from the **front** (`pop(0)`) — evicting the *oldest* freed block first and only *then* wiping its old hash.
- If Seq B arrives with the same system prompt while Seq A's blocks are still chilling at the back of `free_blocks`, `allocate_seq` sees `h in prefix_cache`, yanks `bid` straight back out of `free_blocks` (`remove(bid)`), bumps `ref_counts[bid]` back to `1`, and skips prefilling all those tokens!

> **The sneaky edge case we caught:** What if a prompt is an *exact* multiple of 16 tokens (say, 32 tokens) and *both* blocks are already cached? If we skipped all 32 tokens, we'd feed **0 tokens** into the model — and have no logits to sample the first answer token! That's why `can_reuse` checks `start + block_size < len(token_ids)`: we never skip the final block, guaranteeing the model always runs ≥1 token and never overwrites a shared block.

---

### 2.2 Ragged Batching & Scatter/Gather (`src/nano_serve/paged_attention.py`)

Now that KV blocks are scattered across VRAM, how do we actually run attention — *especially* when Seq 0 is prefilling 23 uncached tokens, Seq 1 is decoding 1 token, and Seq 2 is recomputing 18 tokens in the **same** forward pass?

![Ragged Continuous Batching & Evict-and-Recompute](images/ragged_continuous_batch.jpg)

Look at how clean `step_paged_kv()` is:
1. **Glue everyone end-to-end (zero padding!)**: Instead of padding a 1-token decode up to 23 tokens with fake zeros, we flatten every active sequence's new tokens into one 1D strip of length `total_tokens` (e.g., `23 + 1 + 18 = 42` tokens).
2. **One big matmul**: Every linear layer (`q/k/v_proj`, RoPE, `o_proj`, `mlp`) runs on `[42, 896]` in one shot. Zero wasted FLOPs!
3. **Vectorized scatter write**:
   ```python
   kv_pool[i, wb_t, 0, :, wo_t] = k   # drops all 42 tokens straight into their physical slots
   kv_pool[i, wb_t, 1, :, wo_t] = v
   ```
4. **Per-sequence gather attention**: For each sequence in the batch, we gather its non-contiguous blocks `kv_pool[i, bids]` back into a `[H_kv, end_pos, D]` view, apply GQA + the ragged causal mask `k_pos > q_pos`, and write the result back into that sequence's slice of `attn_out`.
5. **`last_token_only=True` shortcut**: During normal prefill/decode we only care about logits for each sequence's *final* token, so we slice `hidden[last_indices]` before multiplying by the huge `[896, 151936]` vocab matrix. Leaving `last_token_only=False` keeps full-sequence logits ready for **Day 3 speculative verification**!

---

### 2.3 Continuous Batching & Evict-and-Recompute (`src/nano_serve/scheduler.py`)

Static batching waits for the slowest kid in class. `Scheduler` runs **iteration-level batching** — it re-packs the batch on *every single token*:
- The instant Seq A hits `eos` or `max_new_tokens`, `update()` frees its KV blocks and kicks it out of `running`.
- On the very next step, `schedule()` admits a `waiting` request right into the vacated slot.

**And what if all running sequences keep growing until `free_blocks` hits 0?**
Welcome to **Evict-and-Recompute**:
1. `_preempt_last()` picks the **newest** running sequence (LIFO — protect the oldest ones so they finish and free memory fast!).
2. Frees all its physical KV blocks, resets `seq.cached_tokens = 0` (while keeping every token it already generated safely in `seq.output_ids`!), and parks it at the **front** of `preempted`.
3. As soon as blocks free up, `schedule()` resumes `preempted` requests *before* touching `waiting`.

**My favorite 3 lines in the entire repo** — inside `Scheduler.schedule()`:
```python
PagedSeqInput(
    token_ids=seq.all_tokens[seq.cached_tokens:],
    start_pos=seq.cached_tokens,
    block_table=bm.block_tables[seq.seq_id],
)
```
One formula, four behaviors:
- **Fresh prompt** (`cached_tokens = 0`) → prefills the whole prompt.
- **Prefix hit** (`cached_tokens = 32`) → skips the first 32 tokens, prefills only the suffix.
- **Normal decode** (`cached_tokens = num_tokens - 1`) → feeds just the 1 newest token.
- **Preempted resume** (`cached_tokens = 0`, `all_tokens = prompt + output_ids`) → recomputes its lost KV states in one fast parallel prefill pass and continues right where it left off!

---

## 3. Design Decisions & Trade-Offs (NanoServe vs. Production vLLM/SGLang)

Every engineering project is a pile of intentional trade-offs. Here are the ones we made on purpose:

| Decision | What We Built | What vLLM / SGLang Does | Why We Chose Ours |
| :--- | :--- | :--- | :--- |
| **Paged Attention** | Pure PyTorch gather (`kv_pool[i, bids]`) + matmul | Custom CUDA / Triton / FlashInfer fused kernel | Keeps the whole engine readable and <1,500 LOC with zero CUDA compiler headaches, while preserving exact paged semantics. |
| **Preemption** | **Evict-and-recompute** | **Swap to CPU RAM** (or recompute) | Prefill is compute-bound and super fast on modern GPUs — recomputing a short sequence often beats shipping blocks back and forth over PCIe, and avoids a second CPU allocator. |
| **Who gets evicted?** | **LIFO** (newest running seq) | SLA / priority / shortest-work-lost | Stops livelock by letting the oldest sequences finish and release their blocks quickly. |
| **Warm-block eviction** | **FIFO** (`pop(0)` / `append`) | True **LRU** / Radix Tree (SGLang) | 2 lines of Python gets you ~90% of LRU's hit rate without doubly-linked-list pointer soup. |
| **Prefix hash** | Python `hash((parent, tuple))` | Deterministic SHA-256 / xxHash64 | Zero dependencies and fast inside a single process. |
| **Prefill + Decode** | One ragged batch | **Chunked prefill** or disaggregated nodes | Simple and kills the static-batching convoy effect without adding token-budget chunking yet. |
| **Block size** | `16` tokens | `16` or `32` tokens | The vLLM sweet spot: <4% tail waste without giant page tables. |

---

## 4. Explicit Assumptions (Where Reality Would Bite at Scale)

If you ever got grilled about NanoServe in a systems interview, **these 7 assumptions** are the exact places where our clean educational engine differs from a multi-node production cluster:

1. **Single-process only**: Python salts `hash()` randomly on every process startup (`PYTHONHASHSEED`), so our prefix hashes only work inside one server process. Multi-worker prefix sharing needs a deterministic hash like `xxhash` or `blake2b`.
2. **Temporary gather copy in VRAM**: `kv_pool[i, bids]` copies a sequence's scattered blocks into a temporary contiguous tensor during each layer's attention. A real fused PagedAttention CUDA kernel reads scattered blocks directly into on-chip SRAM with zero temporary VRAM copy.
3. **Conservative admission (`can_allocate`)**: `schedule()` checks if we have enough free blocks for the *entire* sequence *before* checking prefix-cache hits. Under super tight memory, a prompt that would actually reuse 90% of its blocks might wait a turn longer than strictly necessary.
4. **No single-sequence OOM check**: We assume any *single* sequence fits inside `num_blocks * 16`. If one monster prompt is bigger than the entire GPU pool, preempting it would leave it stuck in `preempted` forever.
5. **No chunked prefill**: Admitting a 2,048-token prompt alongside active decode users runs all 2,048 tokens in one step — causing a brief stutter (TPOT spike) for the decoding users during that single iteration.
6. **Greedy decoding so far**: Gates 1 & 2 use `argmax` so we can demand **100% bit-exact token equivalence**. Temperature sampling and exact rejection sampling land in **Day 3**.
7. **`O(N)` list ops on `free_blocks`**: `free_blocks.pop(0)` and `free_blocks.remove(bid)` are linear scans in C. For hundreds or a few thousand blocks (like a 16GB T4), that's microseconds; at 100k+ blocks, swap `free_blocks` for a `dict[int, None]` (insertion-ordered in Python 3.7+ → $O(1)$ pop-front, append-back, and delete-by-key!).

---

## 5. What Gate 2 Actually Proved (`tests/test_day2_paged_sched.py`)

We didn't just hope it worked — all 3 tests in Gate 2 passed against live **Qwen2.5-0.5B** weights in 14 seconds:
- **KV waste test**: On mixed sequence lengths (`73..2048`), Day 1 dense KV wasted **>60%** of memory; Day 2 paged KV wasted **<4%**.
- **Prefix cache equivalence**: Two prompts sharing a system prompt hit the prefix cache (`cached_tokens >= 16`), shared physical blocks (`ref_counts == 2`), and generated **100% identical tokens** to Day 1 dense KV.
- **Preemption under fire**: Three concurrent sequences jammed into a tiny **5-block pool** forced real evict-and-recompute preemptions — and *still* generated **100% identical tokens** to independent Day 1 runs, with **0 leaked blocks** at the end.

Next up (**Day 3**): making the memory-bandwidth-bound Decode phase 2–3× faster with **Speculative Decoding** — letting a tiny 0.5B draft model guess 4 tokens ahead while the big target model verifies all 5 in a single batched pass!

---

## 6. Day 3: Breaking the Memory-Bandwidth Wall With Speculative Decoding (`src/nano_serve/speculative.py`)

Remember the villain from Section 0? During **Decode**, your GPU has to read the entire 3B-parameter target model from VRAM just to compute **1 token**. Your Tensor Cores are basically asleep.

Now ask yourself a sneaky question: *what if, during that exact same VRAM read of the 3B model weights, we fed it **5 tokens** instead of 1?*

Because the bottleneck is loading the weights (not doing the math), verifying **5 tokens in parallel** on the 3B model takes almost the **exact same wall-clock time** as generating 1 token! We just need someone cheap to guess the next 4 tokens first.

Enter **Speculative Decoding**:

![Speculative Decoding: Draft, Verify & KV Rollback](images/speculative_decoding.jpg)

### 6.1 How One Speculative Round Works

At the start of each round, both the **Draft** model (Qwen2.5-0.5B) and **Target** model (Qwen2.5-1.5B/3B) have identical KV histories up to `pending` (the last accepted token, not yet cached).

1. **Fast Draft ($\gamma = 4$ steps on 0.5B)**:
   - Run 4 tiny single-token decode steps on the 0.5B draft model.
   - Each step appends 1 token into the draft paged KV cache and saves its probability vector $q_i$ and sampled guess $x_i$.
   - We now have a 5-token window: `window = [pending, d1, d2, d3, d4]`.

2. **One Batched Verify Pass (Target 3B)**:
   - Remember why we added `last_token_only=False` to `step_paged_kv()` on Day 2? **This is the payoff!**
   - We feed all 5 tokens `window` into the Target model in **one** forward pass, getting back all 5 target probability distributions $p_0, p_1, p_2, p_3, p_4$ in a single memory read.

3. **Exact Rejection Sampling (Zero Quality Loss!)**:
   - *"Wait — doesn't letting a dumber 0.5B model guess tokens ruin the 3B model's output quality?"*
   - **No — mathematically ZERO degradation!** For each draft token $x_i$ ($i = 0 \dots 3$):
     - **Greedy ($T = 0$)**: Accept $x_i$ iff $\arg\max(p_i) == x_i$.
     - **Stochastic ($T > 0$)**: Draw $u \sim \text{Uniform}(0, 1)$ and accept if:
       $$u < \min\!\left(1,\; \frac{p_i(x_i)}{q_i(x_i)}\right)$$
     - **On the first rejection at index $k$**: Throw away $x_k \dots x_3$, and sample one corrective token from the **normalized residual distribution**:
       $$p_{\text{res}} = \frac{\max(0,\; p_k - q_k)}{\sum \max(0,\; p_k - q_k)}$$
       Why does that magic formula work? Because any token the draft model *over-predicted* ($q_k > p_k$) gets rejected with probability $1 - p_k/q_k$, and the residual $\max(0, p_k - q_k)$ redistributes that exact leftover probability mass to the tokens the draft model *under-predicted*. Summed together, the output distribution is **provably identical** to sampling straight from $p_k$ (KL divergence $\to 0$)!
     - **Jackpot (all 4 accepted)**: We also get a **free 5th bonus token** sampled from $p_4$ — **5 target-quality tokens for the cost of 1 target forward pass!**

4. **KV Block Rollback (`BlockManager.truncate_seq`)**:
   - During the verify pass, both draft and target models optimistically wrote K/V states for all 4 drafted tokens into their paged KV pools.
   - If token $d_3$ gets rejected, slots for $d_3$ and $d_4$ are now garbage.
   - `draft.truncate(base + k)` and `target.truncate(base + k)` call `BlockManager.truncate_seq(seq_id, new_len)` — freeing any trailing 16-token physical blocks that are no longer needed and rewinding `cached_tokens` to `base + k`. Any leftover slots inside the current partial block simply get overwritten cleanly on the next round!

---

## 7. Live Serving: Async FastAPI SSE + Physical KV Block Grid (`src/nano_serve/server.py`, `serving.py`, `static/index.html`)

An inference engine isn't real until you can watch it stream live and *see* VRAM blocks lighting up in real time.

![NanoServe Live Serving: Async SSE + Physical KV Grid](images/server_sse_kv_grid.jpg)

1. **OpenAI-compatible Streaming (`POST /v1/chat/completions`)**:
   - Streams standard Server-Sent Events (`text/event-stream`), plus an extra `nano_serve` payload (`{"source": "draft" | "target" | "paged", "acceptance_rate": ...}`) on every token chunk.
   - Buffers partial multi-byte UTF-8 BPE tokens (catching `\ufffd`) so emojis/unicode never tear mid-stream.
   - Uses a shielded `TokenResponse` cleanup hook so if a browser tab closes mid-generation, `runtime.release()` *always* frees its KV blocks (zero leaks on client disconnect!).

2. **Live Physical KV Introspection (`GET /debug/kv_state`)**:
   - Returns a live JSON snapshot of `BlockManager` every 250ms: every block's `ref_count`, owning `seq_ids`, status (`free`, `warm`, `active`, `shared`), `prefix_hits`, and live `waste_pct`.

3. **Single-File Observability UI (`src/nano_serve/static/index.html`)**:
   - **Left**: 3 concurrent chat streams with a one-click **"Launch 3 Concurrent Streams"** button. Draft-accepted tokens glow **green**; target-corrected tokens glow **amber** alongside live tok/s and acceptance rate.
   - **Right**: Real-time **Physical KV Block Grid** where you can literally watch shared system-prompt blocks turn emerald (`ref >= 2`), drop to amber-outlined **warm cache** when a stream finishes, and resurrect instantly when the next stream starts.

---

## 8. Benchmarks & 1-Click Colab T4 Runner (`bench/`, `notebooks/nanoserve_colab.ipynb`)

To prove every optimization with real numbers on a Colab T4 (16GB):
- **`bench/roofline_sweep.py`**: Sweeps prompt lengths (`128..2048`) and batch sizes (`1..32`) to plot `01_roofline_crossover.png` — visually showing where prefill hits the compute ceiling while decode stays pinned to memory bandwidth.
- **`bench/load_bench.py`**: Runs a Poisson-arrival workload across all 4 stages — **(1) Naive HF `generate()`**, **(2) Static Dense Batching**, **(3) Paged Continuous Batching + Prefix Cache**, and **(4) Speculative Decoding** — and outputs:
  - `02_throughput_latency_ladder.png` (TTFT, TPOT, p95 latency, total tok/s)
  - `03_kv_waste_comparison.png` (static dense vs. paged KV waste %)
  - `04_speculative_acceptance.png` (acceptance rate on structured code/JSON vs. prose)
- **`notebooks/nanoserve_colab.ipynb`**: 1-click Colab runner that runs Gates 1–3, generates all 4 plots inline, and launches the live FastAPI SSE + KV Block Grid UI via Colab's port proxy.

---

## 9. Day 3 Design Decisions & Explicit Assumptions

| Decision | What NanoServe Chose | Production Alternative | Why We Chose Ours |
| :--- | :--- | :--- | :--- |
| **Draft/Target Pairing** | Same model family (**Qwen2.5-0.5B → 1.5B/3B**) | Medusa heads / Eagle / multi-token prediction | Zero extra training required — identical tokenizer and vocabulary means $p$ and $q$ align index-for-index. |
| **KV Rollback** | Logical rewind (`truncate_seq` + `cached_tokens = base + k`) | Zeroing rejected VRAM slots | Freeing whole dropped blocks + rewinding the pointer is $O(1)$; stale values inside a surviving partial block are never read (`:end_pos` slice) and get overwritten on the next step. |
| **Server Concurrency** | Thread-locked `Runtime` + `anyio.to_thread` around paged/speculative steps | Dedicated async GPU worker loop batching speculative rounds across concurrent requests | Keeps `server.py` + `serving.py` under 270 LOC, supports `--mock` instant local testing, and streams 3 concurrent UI panels cleanly. |

**Day 3 Explicit Assumptions:**
1. **Shared vocabulary required**: `p[proposals] / q[proposals]` assumes draft and target share the exact same tokenizer IDs (true across the Qwen2.5 family; would fail if mixing e.g. Llama draft with Qwen target).
2. **Fixed draft horizon ($\gamma = 4$)**: We always draft 4 tokens per round. Production engines often use **dynamic $\gamma$** (stopping early when draft confidence drops) or **tree attention** (SpecInfer / Eagle) to verify multiple candidate branches at once.
3. **Single-sequence speculative rounds**: `SpeculativeEngine` runs one sequence per verify call (and `Runtime` synchronizes GPU access with a lock). Extending speculative verification to ragged multi-sequence batches is a clean next step once you track per-sequence rollback lengths.

---

## 10. What Gate 3 & Server Tests Proved (`tests/test_day3_speculative.py`, `tests/test_server.py`)

- **Rejection sampling math**: Over 20,000 samples on synthetic $(p, q)$ distributions, empirical KL divergence against $p$ is `< 0.01`, and `BlockManager.truncate_seq()` frees every rolled-back block with 0 leaks.
- **Greedy equivalence**: Running `SpeculativeEngine` at $T = 0.0$ matches Day 1 `dense_greedy` **100% token-for-token**.
- **Stochastic equivalence ($T = 1.0$) & acceptance tracking**: Matches target-only sampling distribution on real Qwen2.5-0.5B logits and tracks acceptance rates across structured JSON/code vs. prose prompts.
- **Live Server & SSE tests**: Verifies `/v1/chat/completions` SSE framing, green/amber `nano_serve.source` metadata, `/debug/kv_state` live block grid counts, and leak-free cleanup on client disconnect.

