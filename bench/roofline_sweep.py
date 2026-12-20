"""Dense KV throughput and the decode budget that costs one prefill."""
import argparse
from statistics import median
from time import perf_counter

import torch

from common import COLORS, model, plt, save_data, save_plot
from nano_serve.kv_dense import allocate_kv_cache, step_dense_kv


def measure(w, batch, length, quick):
    weight = w.embed_tokens.weight
    device = weight.device
    steps = 3 if quick else 16
    capacity = length + steps
    cache = allocate_kv_cache(w, batch, capacity, weight.dtype, device)
    pos = torch.arange(capacity, device=device).expand(batch, -1)
    ids = torch.randint(0, weight.size(0), pos.shape, device=device)
    chunk = min(length, 2048 // batch)

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    def trial():
        start = clock()
        for i in range(0, length, chunk):
            step_dense_kv(w, cache, ids[:, i:i+chunk], pos[:, i:i+chunk], i)
        middle = clock()
        for i in range(length, capacity):
            step_dense_kv(w, cache, ids[:, i:i+1], pos[:, i:i+1], i)
        return middle - start, (clock() - middle) / steps

    trial()
    prefill, decode = map(median, zip(*(trial() for _ in range(1 if quick else 3))))
    return dict(batch=batch, prompt=length, chunk=chunk, decode_steps=steps,
                prefill_tps=batch * length / prefill, decode_tps=batch / decode,
                crossover_tokens=prefill / decode)


def plot(rows, lengths, quick):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for ax, key, title in zip(axes, ["prefill_tps", "decode_tps", "crossover_tokens"],
                              ["Prefill · compute", "Decode · memory bandwidth", "Equal elapsed time"]):
        for length, color in zip(lengths, COLORS + ["#8452a1"]):
            series = [r for r in rows if r["prompt"] == length]
            ax.plot([r["batch"] for r in series], [r[key] for r in series],
                    "o-", color=color, label=str(length), ms=4, lw=2)
        ax.set_xscale("log", base=2)
        ticks = sorted({r["batch"] for r in rows})
        ax.set_xticks(ticks, ticks)
        ax.set(title=title, xlabel="Batch size",
               ylabel="Decode steps per prefill" if ax == axes[-1] else "Tokens / second")
        ax.set_ylim(bottom=0)
    axes[-1].legend(title="Prompt tokens", fontsize=8)
    save_plot(fig, "01_roofline_crossover", "Dense KV  /  Qwen2.5 0.5B" if not quick else "Dense KV", quick)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    quick = parser.parse_args().quick
    torch.manual_seed(42)
    _, w = model("0.5B", quick)
    lengths = [16, 32] if quick else [128, 256, 512, 1024, 2048]
    batches = [1, 2] if quick else [1, 2, 4, 8, 16, 32]
    rows = []
    for length in lengths:
        for batch in batches:
            rows.append(measure(w, batch, length, quick))
            print(rows[-1], flush=True)
            save_data("roofline", quick, rows=rows)
    plot(rows, lengths, quick)


if __name__ == "__main__":
    main()
