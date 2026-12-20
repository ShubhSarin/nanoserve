import math
from dataclasses import dataclass
import torch
from nano_serve.model_wrapper import UnwrappedModel
from nano_serve.kv_dense import apply_rope


@dataclass
class PagedSeqInput:
    token_ids: list[int]
    start_pos: int
    block_table: list[int]


def allocate_paged_kv_pool(
    w: UnwrappedModel,
    num_blocks: int,
    block_size: int = 16,
    dtype=torch.float32,
    device="cpu",
) -> torch.Tensor:
    shape = (len(w.layers), num_blocks, 2, w.num_kv_heads, block_size, w.head_dim)
    return torch.zeros(shape, dtype=dtype, device=device)


@torch.no_grad()
def step_paged_kv(
    w: UnwrappedModel,
    kv_pool: torch.Tensor,
    seqs: list[PagedSeqInput],
    block_size: int = 16,
    last_token_only: bool = False,
) -> torch.Tensor:
    dev = w.embed_tokens.weight.device
    H, H_kv, D = w.num_heads, w.num_kv_heads, w.head_dim
    groups = H // H_kv

    flat_tokens: list[int] = []
    flat_pos: list[int] = []
    write_blocks: list[int] = []
    write_offsets: list[int] = []
    spans: list[tuple[int, int, int, list[int]]] = []

    cursor = 0
    for s in seqs:
        q_len = len(s.token_ids)
        flat_tokens.extend(s.token_ids)
        for offset in range(q_len):
            pos = s.start_pos + offset
            flat_pos.append(pos)
            write_blocks.append(s.block_table[pos // block_size])
            write_offsets.append(pos % block_size)
        end_pos = s.start_pos + q_len
        spans.append((cursor, cursor + q_len, end_pos, s.block_table))
        cursor += q_len

    input_ids = torch.tensor(flat_tokens, dtype=torch.long, device=dev)
    position_ids = torch.tensor(flat_pos, dtype=torch.long, device=dev)
    wb_t = torch.tensor(write_blocks, dtype=torch.long, device=dev)
    wo_t = torch.tensor(write_offsets, dtype=torch.long, device=dev)

    hidden = w.embed_tokens(input_ids)
    total_tokens = hidden.shape[0]

    cos = w.rope_cos.to(dev)[position_ids].unsqueeze(1).to(hidden.dtype)
    sin = w.rope_sin.to(dev)[position_ids].unsqueeze(1).to(hidden.dtype)

    for i, layer in enumerate(w.layers):
        x = layer.input_layernorm(hidden)

        q = layer.q_proj(x).view(total_tokens, H, D)
        k = layer.k_proj(x).view(total_tokens, H_kv, D)
        v = layer.v_proj(x).view(total_tokens, H_kv, D)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        kv_pool[i, wb_t, 0, :, wo_t] = k
        kv_pool[i, wb_t, 1, :, wo_t] = v

        attn_out = torch.empty((total_tokens, H * D), dtype=hidden.dtype, device=dev)
        for tok_start, tok_end, end_pos, block_table in spans:
            num_used = (end_pos + block_size - 1) // block_size
            bids = torch.tensor(block_table[:num_used], dtype=torch.long, device=dev)

            k_all = kv_pool[i, bids, 0].permute(1, 0, 2, 3).reshape(H_kv, num_used * block_size, D)[:, :end_pos]
            v_all = kv_pool[i, bids, 1].permute(1, 0, 2, 3).reshape(H_kv, num_used * block_size, D)[:, :end_pos]

            k_all = k_all.repeat_interleave(groups, dim=0)
            v_all = v_all.repeat_interleave(groups, dim=0)

            q_s = q[tok_start:tok_end].transpose(0, 1)
            q_pos = position_ids[tok_start:tok_end][:, None]
            k_pos = torch.arange(end_pos, device=dev)[None, :]
            mask = k_pos > q_pos

            scores = q_s @ k_all.transpose(-2, -1) / math.sqrt(D)
            scores = scores.masked_fill(mask, float("-inf"))
            attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            out_s = (attn @ v_all).transpose(0, 1).reshape(tok_end - tok_start, H * D)
            attn_out[tok_start:tok_end] = out_s

        hidden = hidden + layer.o_proj(attn_out)
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    if last_token_only:
        last_indices = torch.tensor([tok_end - 1 for _, tok_end, _, _ in spans], dtype=torch.long, device=dev)
        hidden = hidden[last_indices]

    return w.lm_heads(w.norm(hidden))
