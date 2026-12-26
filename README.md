# NanoServe

A minimal, readable LLM serving engine (**<1,500 lines of pure PyTorch**) built from scratch to expose the internals behind systems like vLLM — replacing black-box `model.generate()` with explicit KV-cache memory management, paged attention, continuous batching, speculative decoding, and an OpenAI-compatible SSE server.

![Dense KV Cache vs Paged KV Cache](docs/images/dense_vs_paged_kv.jpg)

## How Paged Attention Works in NanoServe

Instead of pre-allocating a contiguous `[layers, batch, 2, kv_heads, max_seq, head_dim]` tensor per request, NanoServe manages KV memory like OS virtual memory:

- **`BlockManager`** (`src/nano_serve/block_manager.py`) slices a fixed physical pool into blocks of `block_size=16` tokens, tracks `ref_counts`, and maintains a **Merkle-chained prefix cache** (`hash((parent_hash, tuple(tokens)))`) so shared system prompts map to the same physical blocks.
- **`step_paged_kv`** (`src/nano_serve/paged_attention.py`) packs variable-length requests into a single ragged forward pass (`flat_tokens`, `flat_pos`, `write_blocks`, `write_offsets`) and reads/writes directly into the shared `kv_pool` of shape `[layers, num_blocks, 2, kv_heads, block_size, head_dim]`.

```mermaid
flowchart LR
    subgraph SeqA["Sequence A (System Prompt + Query A)"]
        A0["Logical Block 0\ntokens 0..15"]
        A1["Logical Block 1\ntokens 16..31"]
    end

    subgraph SeqB["Sequence B (Same System Prompt + Query B)"]
        B0["Logical Block 0\ntokens 0..15"]
        B1["Logical Block 1\ntokens 16..27"]
    end

    subgraph BM["BlockManager (block_tables + prefix_cache)"]
        TA["Seq A table: [2, 5]"]
        TB["Seq B table: [2, 0]"]
        PC["Merkle Prefix Hit\nBlock 2 · ref_count = 2"]
    end

    subgraph Pool["Physical kv_pool · [layers, num_blocks, 2, kv_heads, 16, head_dim]"]
        P0["Block 0\nSeq B tail (12/16)"]
        P1["Block 1\nFREE"]
        P2["Block 2 (SHARED)\nSystem prompt (16/16)"]
        P3["Block 3\nFREE"]
        P4["Block 4\nFREE"]
        P5["Block 5\nSeq A tail (16/16)"]
    end

    A0 --> TA
    A1 --> TA
    B0 --> TB
    B1 --> TB
    TA --> P2
    TA --> P5
    TB --> P2
    TB --> P0
    PC -.-> P2
```

## Features & Modules

| Module | Role |
| --- | --- |
| `src/nano_serve/model_wrapper.py` | Unwraps Hugging Face Qwen2.5 models into `UnwrappedModel` / `LayerParts` with precomputed RoPE tables and dynamic `head_dim` / `rope_theta` lookup. |
| `src/nano_serve/kv_dense.py` | Baseline pre-allocated dense KV cache (`allocate_kv_cache`, `step_dense_kv`) with RoPE and Grouped-Query Attention (GQA). |
| `src/nano_serve/block_manager.py` | Virtual-to-physical block allocator (`BlockManager`), reference counting, and Merkle-chained prefix caching. |
| `src/nano_serve/paged_attention.py` | Flattened/ragged multi-sequence attention pass over a shared physical KV pool (`allocate_paged_kv_pool`, `step_paged_kv`). |
| `src/nano_serve/scheduler.py` | Continuous batching `Scheduler` managing `waiting`, `running`, and `preempted` queues with LIFO preemption under memory pressure. |
| `src/nano_serve/speculative.py` | `SpeculativeEngine` pairing a draft model (`Qwen2.5-0.5B-Instruct`) with a target model (`Qwen2.5-3B-Instruct`) using exact `rejection_sample`. |
| `src/nano_serve/serving.py` | Thread-safe `Runtime` coordinating tokenization, KV-block reservation/release, cache-hit tracking, and mock/real generation. |
| `src/nano_serve/server.py` | FastAPI SSE streaming server (`POST /v1/chat/completions`, `GET /debug/kv_state`, `GET /`) serving the built-in web UI. |
| `src/nano_serve/static/index.html` | Live browser UI for streaming completions and visualizing KV block allocation state. |

## Quickstart

### 0. Install

```bash
pip install -e .
# With benchmark and test dependencies
pip install -e ".[bench,dev]"
```

### 1. Run the Server

Start in mock mode (no GPU or model download required):

```bash
PYTHONPATH=src python src/nano_serve/server.py --mock --port 8000
```

Start with real Qwen2.5 models (uses CUDA + `fp16` when available, otherwise CPU + `fp32`):

```bash
PYTHONPATH=src python src/nano_serve/server.py --port 8000
```

Open `http://127.0.0.1:8000` for the web UI.

### 2. API Endpoints

- **`GET /`** — Interactive web UI (`src/nano_serve/static/index.html`)
- **`GET /debug/kv_state`** — Snapshot of the KV block pool and prefix-cache hit metrics
- **`POST /v1/chat/completions`** — Streaming SSE endpoint (`stream: true`)

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-3B-Instruct",
    "messages": [{"role": "user", "content": "Explain paged attention in two sentences."}],
    "stream": true,
    "max_tokens": 128,
    "temperature": 0,
    "use_speculative": true
  }'
```

### 3. Run Tests

```bash
PYTHONPATH=src pytest
```

Test suites cover:
- `tests/test_day1_dense_kv.py` — dense KV cache correctness against Hugging Face
- `tests/test_day2_paged_sched.py` — block manager, prefix caching, paged attention, and scheduler preemption
- `tests/test_day3_speculative.py` — rejection sampling and speculative decoding engine
- `tests/test_server.py` — FastAPI SSE server and KV-state endpoint

### 4. Run Benchmarks

Use `--quick` for fast CPU smoke tests with a tiny `Qwen2Config`, or omit it on a CUDA GPU for full `Qwen/Qwen2.5-{1.5B,3B}-Instruct` runs:

```bash
# Compare HF, Static dense KV, Paged attention, and Speculative decoding on a Poisson arrival trace
python bench/load_bench.py --quick
python bench/load_bench.py --target 3B --rate 1.0 --requests 20

# Sweep prefill vs decode throughput on the dense KV cache
python bench/roofline_sweep.py --quick
```

Plots and JSON summaries are written to `bench/plots/`.

## Visual Walkthrough & Deep Dives

- [`docs/day1_day2_deep_dive.md`](docs/day1_day2_deep_dive.md) — *Inside NanoServe (Days 1 & 2): How We Turned a Black-Box `model.generate()` Into a Tiny GPU Operating System*
- [`docs/key_concepts_llm_serving.md`](docs/key_concepts_llm_serving.md) — *Key Concepts in LLM Serving*
- [`notebooks/nanoserve_colab.ipynb`](notebooks/nanoserve_colab.ipynb) — Colab walkthrough notebook

| Concept | Diagram |
| --- | --- |
| Prefill vs Decode | ![Prefill vs Decode](docs/images/prefill_vs_decode.jpg) |
| Merkle Prefix Caching | ![Prefix Cache Merkle Tree](docs/images/prefix_cache_merkle.jpg) |
| Ragged Continuous Batching | ![Ragged Continuous Batching](docs/images/ragged_continuous_batch.jpg) |
| Speculative Decoding | ![Speculative Decoding](docs/images/speculative_decoding.jpg) |
| SSE Server & KV Grid | ![SSE Server and KV Grid](docs/images/server_sse_kv_grid.jpg) |

## Project Structure

```text
nanoserve/
├── bench/
│   ├── common.py
│   ├── load_bench.py
│   └── roofline_sweep.py
├── docs/
│   ├── day1_day2_deep_dive.md
│   ├── key_concepts_llm_serving.md
│   └── images/
│       ├── dense_vs_paged_kv.jpg
│       ├── prefill_vs_decode.jpg
│       ├── prefix_cache_merkle.jpg
│       ├── ragged_continuous_batch.jpg
│       ├── server_sse_kv_grid.jpg
│       └── speculative_decoding.jpg
├── notebooks/
│   └── nanoserve_colab.ipynb
├── src/nano_serve/
│   ├── block_manager.py
│   ├── kv_dense.py
│   ├── model_wrapper.py
│   ├── paged_attention.py
│   ├── scheduler.py
│   ├── server.py
│   ├── serving.py
│   ├── speculative.py
│   └── static/index.html
└── tests/
    ├── test_day1_dense_kv.py
    ├── test_day2_paged_sched.py
    ├── test_day3_speculative.py
    └── test_server.py
```
