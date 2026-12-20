import torch
from torch import nn
from dataclasses import dataclass
from transformers import AutoConfig, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-0.5B"

def load(model_id: str = MODEL_ID, dtype=torch.float32, device="cpu"):
    config = AutoConfig.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return model, config

def read_head_dim(config) -> int:
    hd = getattr(config, "head_dim", None)
    return hd if hd is not None else config.hidden_size // config.num_attention_heads

def read_rope_theta(config) -> float:
    theta = getattr(config, "rope_theta", None)
    if theta is None:
        theta = config.rope_parameters["rope_theta"]
    return float(theta)

# print("Layers   ", config.num_hidden_layers)
# print("q heads  ", config.num_attention_heads)
# print("kv heads ", config.num_key_value_heads)
# print("head_dim ", read_head_dim(config))
# print("theta    ", read_rope_theta(config))
# print("rope_scal", getattr(config, "rope_scaling", None))
# print("tied emd ", config.tie_word_embeddings)

@dataclass
class LayerParts:
    input_layernorm: nn.Module
    q_proj: nn.Linear
    k_proj: nn.Linear
    v_proj: nn.Linear
    o_proj: nn.Linear
    post_attention_layernorm: nn.Module
    mlp: nn.Module

@dataclass
class UnwrappedModel: 
    config: object
    embed_tokens: nn.Embedding
    layers: list[LayerParts]
    norm: nn.Module
    lm_heads: nn.Linear
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor
    
def unwrap(model, config, max_pos: int | None = None) -> UnwrappedModel:
    inner = model.model
    head_dim = read_head_dim(config)
    
    layers = []
    for layer in inner.layers:
        attn = layer.self_attn
        layers.append(LayerParts(
            input_layernorm=layer.input_layernorm,
            q_proj=attn.q_proj,
            k_proj=attn.k_proj,
            v_proj=attn.v_proj,
            o_proj=attn.o_proj,
            post_attention_layernorm=layer.post_attention_layernorm,
            mlp=layer.mlp
        ))
    max_pos = max_pos or config.max_position_embeddings
    cos, sin = build_rope(head_dim, read_rope_theta(config), max_pos)
    
    return UnwrappedModel(
        config=config,
        embed_tokens=inner.embed_tokens,
        layers=layers,
        norm=inner.norm,
        lm_heads=model.lm_head,
        num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        head_dim=head_dim,
        rope_cos=cos,
        rope_sin=sin,
        )
    
def build_rope(head_dim: int, theta: float, max_pos: int):
    inv_freq = 1.0/(theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()

@torch.no_grad()
def sanity_check(model, w: UnwrappedModel):
    ids = torch.tensor([[1, 2, 3]])
    h = w.embed_tokens(ids)
    q = w.layers[0].q_proj(h)
    k = w.layers[0].k_proj(h)
    assert q.shape[-1] == w.num_heads * w.head_dim
    assert k.shape[-1] == w.num_kv_heads * w.head_dim
    k = k.view(1, 3, w.num_kv_heads, w.head_dim)
    print("q per kv group:", w.num_heads // w.num_kv_heads)
    
    T = 16
    dummy = torch.zeros(1, T, w.head_dim)
    pos_ids = torch.arange(T)[None]
    hf_cos, hf_sin = model.model.rotary_emb(dummy, pos_ids)
    assert torch.allclose(hf_cos[0], w.rope_cos[:T], atol = 1e-5)
    assert torch.allclose(hf_sin[0], w.rope_sin[:T], atol=1e-5)
    
    print("tied:", w.lm_heads.weight.data_ptr() == w.embed_tokens.weight.data_ptr())
    print("all checks passed")
    
if __name__ == "__main__":
    model, config = load()
    w = unwrap(model, config, max_pos=4096)
    sanity_check(model, w)