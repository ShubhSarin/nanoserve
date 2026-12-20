import math
import torch
from nano_serve.model_wrapper import UnwrappedModel


def allocate_kv_cache(w: UnwrappedModel, max_batch: int, max_seq: int,
                      dtype=torch.float32, device="cpu") -> torch.Tensor:
    # One big tensor, allocated ONCE before generation. Never resized, never cat'ed.
    # [layers, batch, K/V, kv_heads, positions, head_dim]
    shape = (len(w.layers), max_batch, 2, w.num_kv_heads, max_seq, w.head_dim)
    return torch.zeros(shape, dtype=dtype, device=device)


def rotate_half(x):
    # [x1, x2] -> [-x2, x1]   (HF layout: dim i is paired with dim i + head_dim/2)
    n = x.shape[-1] // 2
    x1 = x[..., :n]
    x2 = x[..., n:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    # rotates every (i, i+32) pair by the angle for its position
    return x * cos + rotate_half(x) * sin


@torch.no_grad()
def step_dense_kv(w: UnwrappedModel, cache: torch.Tensor,
                  input_ids: torch.Tensor,      # [B, T]   T>1 = prefill, T==1 = decode
                  position_ids: torch.Tensor,   # [B, T]   absolute positions of these tokens
                  start_pos: int) -> torch.Tensor:
    B, T = input_ids.shape
    end_pos = start_pos + T                       # cache will hold positions [0, end_pos)
    H, H_kv, D = w.num_heads, w.num_kv_heads, w.head_dim   # 14, 2, 64 — read, never hardcoded
    groups = H // H_kv                            # 7 query heads per kv head

    hidden = w.embed_tokens(input_ids)            # [B, T, 896]
    dev = hidden.device

    # --- things that are the same for every layer: compute once, before the loop ---

    # RoPE: pick the rows for THESE positions (not rows 0..T!), add a head axis to broadcast
    cos = w.rope_cos.to(dev)[position_ids].unsqueeze(2).to(hidden.dtype)   # [B, T, 1, 64]
    sin = w.rope_sin.to(dev)[position_ids].unsqueeze(2).to(hidden.dtype)

    # Causal mask, one rule for prefill AND decode: block key if key_pos > query_pos
    q_pos = torch.arange(start_pos, end_pos, device=dev)[:, None]   # [T, 1]
    k_pos = torch.arange(0, end_pos, device=dev)[None, :]           # [1, end_pos]
    mask = k_pos > q_pos                                            # [T, end_pos], True = blocked

    for i, layer in enumerate(w.layers):
        # 1. pre-attention norm (hidden stays untouched for the residual)
        x = layer.input_layernorm(hidden)                         # [B, T, 896]

        # 2. project and split into heads
        q = layer.q_proj(x).view(B, T, H, D)                      # [B, T, 14, 64]
        k = layer.k_proj(x).view(B, T, H_kv, D)                   # [B, T, 2, 64]
        v = layer.v_proj(x).view(B, T, H_kv, D)                   # [B, T, 2, 64]

        # 3. RoPE on q and k only (v carries content, not position)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 4. write new k/v into the preallocated cache. Cache layout is [heads, seq],
        #    so swap T and heads first. Slice assignment = in-place copy, no cat.
        cache[i, :B, 0, :, start_pos:end_pos] = k.transpose(1, 2)  # [B, 2, T, 64]
        cache[i, :B, 1, :, start_pos:end_pos] = v.transpose(1, 2)

        # 5. read back everything so far (old tokens + the ones just written)
        k_all = cache[i, :B, 0, :, :end_pos]                      # [B, 2, end_pos, 64]
        v_all = cache[i, :B, 1, :, :end_pos]

        # 6. GQA: K0 K1 -> K0×7 K1×7 so head h uses kv head h // 7
        k_all = k_all.repeat_interleave(groups, dim=1)            # [B, 14, end_pos, 64]
        v_all = v_all.repeat_interleave(groups, dim=1)

        # 7. attention
        q = q.transpose(1, 2)                                     # [B, 14, T, 64]
        scores = q @ k_all.transpose(-2, -1) / math.sqrt(D)       # [B, 14, T, end_pos]
        scores = scores.masked_fill(mask, float("-inf"))          # future keys -> -inf -> weight 0
        attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # each row sums to 1 over keys
        out = attn @ v_all                                        # [B, 14, T, 64]
        out = out.transpose(1, 2).reshape(B, T, H * D)            # [B, T, 896]  merge heads

        # 8. two residual blocks
        hidden = hidden + layer.o_proj(out)                                  # attention block
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))  # MLP block

    # after all 24 layers: final norm -> vocab scores
    return w.lm_heads(w.norm(hidden))             # [B, T, vocab]