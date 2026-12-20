import json
import sys
from pathlib import Path

import matplotlib
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nano_serve.model_wrapper import load, unwrap

OUT = ROOT / "bench" / "plots"
OUT.mkdir(exist_ok=True)
COLORS = ["#46566e", "#2672b4", "#008574", "#cc5726"]
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#ccd4de", "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlepad": 12,
    "axes.grid": True, "grid.alpha": .18, "legend.frameon": False,
    "savefig.dpi": 220, "font.size": 10,
})


def model(size, quick):
    if quick:
        torch.set_num_threads(1)
        config = Qwen2Config(vocab_size=256, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4,
                             num_key_value_heads=2, bos_token_id=1, eos_token_id=2)
        hf = Qwen2ForCausalLM(config).eval()
    else:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA required for full runs. Use --quick for CPU smoke tests.")
        hf, config = load(f"Qwen/Qwen2.5-{size}-Instruct", torch.float16, "cuda")
    w = unwrap(hf, config, max_pos=4096)
    w.rope_cos = w.rope_cos.to(hf.device)
    w.rope_sin = w.rope_sin.to(hf.device)
    return hf, w


def save_data(name, quick, **data):
    device = "CPU · random tiny Qwen2" if quick else torch.cuda.get_device_name()
    payload = dict(quick=quick, device=device, torch=torch.__version__, **data)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf8")


def save_plot(fig, name, title, quick):
    label = "CPU smoke test • random weights" if quick else torch.cuda.get_device_name()
    fig.suptitle(f"{title}   /   {label}", fontsize=13, weight="bold")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
