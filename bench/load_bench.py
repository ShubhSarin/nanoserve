"""Replay a seeded Poisson trace with fixed output budgets and greedy decoding."""
import argparse
import math
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from transformers import AutoTokenizer

from common import COLORS, model, plt, save_data, save_plot
from nano_serve.block_manager import BlockManager
from nano_serve.kv_dense import allocate_kv_cache, step_dense_kv
from nano_serve.paged_attention import allocate_paged_kv_pool, step_paged_kv
from nano_serve.scheduler import Scheduler
from nano_serve.speculative import SpeculativeEngine, SpeculativeResult, rejection_sample

STAGES = ["HF", "Static", "Paged", "Speculative"]
KINDS = ["Code / JSON", "Prose"]


@dataclass
class Job:
    arrival: float
    ids: list[int]
    budget: int
    kind: str
    times: list = field(default_factory=list)
    stats: SpeculativeResult = field(default_factory=SpeculativeResult)

    def put(self, value):
        if value.ndim == 1:
            self.times.append(time.perf_counter())

    def end(self):
        pass


def workload(args):
    rng = random.Random(42)
    encode = (lambda s: list(s.encode())) if args.quick else AutoTokenizer.from_pretrained(
        f"Qwen/Qwen2.5-{args.target}-Instruct").encode
    prefix = encode("Continue the following example in the same style and format. "
                    "Return only the continuation, without any introductory explanation.\n")
    now = 0
    jobs = []
    for i in range(args.requests):
        if i:
            now += rng.expovariate(args.rate)
        prompt = [f"def square_{i}(x):\n    return x *", f"On day {i}, the weather",
                  f'[{{"id":{i},"active":true}},{{"id":', f"Chapter {i}\nThe river"][i % 4]
        suffix = encode(prompt)
        ids = prefix + encode(" ") * (32 - len(suffix)) + suffix
        jobs.append(Job(now, ids, rng.choice([4, 8] if args.quick else [16, 32, 64]), KINDS[i % 2]))
    return jobs


def static_batch(w, batch, slots):
    weight = w.embed_tokens.weight
    ids = torch.tensor([j.ids for j in batch], device=weight.device)
    n, length = ids.shape
    steps = max(j.budget for j in batch)
    capacity = length + steps - 1
    cache = allocate_kv_cache(w, n, capacity, weight.dtype, weight.device)
    pos = torch.arange(capacity, device=weight.device).expand(n, -1)
    start = 0
    for t in range(steps):
        logits = step_dense_kv(w, cache, ids, pos[:, start:length+t], start)
        ids = logits[:, -1].argmax(-1, keepdim=True)
        ids.tolist()
        stamp = time.perf_counter()
        active = [j for j in batch if t < j.budget]
        start = length + t
        slots.append((len(active) * start, n * capacity))
        for j in active:
            j.times.append(stamp)
        del logits


def replay(stage, jobs, hf, engine, width):
    w = engine.target
    slots = []
    hits = 0
    if stage == "Paged":
        blocks = width * max(math.ceil((len(j.ids) + j.budget) / 16) for j in jobs)
        bm = BlockManager(blocks)
        pool = allocate_paged_kv_pool(w, blocks, 16, hf.dtype, hf.device)
        scheduler = Scheduler(bm, width)

    start = time.perf_counter()
    i = 0
    while i < len(jobs) or (stage == "Paged" and scheduler.has_unfinished()):
        if stage != "Paged" or not scheduler.has_unfinished():
            time.sleep(max(0, start + jobs[i].arrival - time.perf_counter()))
        if stage == "Paged":
            while i < len(jobs) and jobs[i].arrival <= time.perf_counter() - start:
                scheduler.add_request(jobs[i].ids, jobs[i].budget)
                i += 1
            inputs = scheduler.schedule()
            if not inputs:
                continue
            logits = step_paged_kv(w, pool, inputs, last_token_only=True)
            tokens = logits.argmax(-1).tolist()
            stamp = time.perf_counter()
            allocated = (blocks - len(bm.free_blocks)) * 16
            padding = 0
            for seq in scheduler.running:
                jobs[seq.seq_id].times.append(stamp)
                padding += -seq.num_tokens % 16
                if not seq.output_ids:
                    hits += seq.cached_tokens
            slots.append((allocated - padding, allocated))
            scheduler.update(tokens)
            continue

        job = jobs[i]
        i += 1
        if stage == "Static":
            first = i - 1
            while i < min(len(jobs), first + width) and jobs[i].arrival <= time.perf_counter() - start:
                i += 1
            static_batch(w, jobs[first:i], slots)
        elif stage == "HF":
            ids = torch.tensor([job.ids], device=hf.device)
            hf.generate(ids, attention_mask=torch.ones_like(ids), streamer=job,
                        min_new_tokens=job.budget, max_new_tokens=job.budget,
                        do_sample=False, use_cache=True, cache_implementation="dynamic",
                        pad_token_id=0, top_p=1., temperature=1., top_k=50)
            for t in range(job.budget):
                slots.append((len(job.ids) + t,) * 2)
        else:
            for _ in engine.stream_generate(job.ids, job.budget, stats=job.stats):
                job.times.append(time.perf_counter())
                used = len(job.ids) + len(job.times) - 1
                slots.append((used, math.ceil((len(job.ids) + job.budget) / 16) * 16))

    elapsed = time.perf_counter() - start
    assert all(len(j.times) == j.budget for j in jobs)
    first = [j.times[0] - start - j.arrival for j in jobs]
    last = [j.times[-1] - start - j.arrival for j in jobs]
    per_token = [(j.times[-1] - j.times[0]) / (j.budget - 1) for j in jobs]
    live, reserved = map(sum, zip(*slots))
    return dict(stage=stage, throughput=sum(j.budget for j in jobs) / elapsed,
                ttft_ms=1000 * np.mean(first), tpot_ms=1000 * np.mean(per_token),
                p95_ms=1000 * np.percentile(last, 95), waste_pct=100 * (1 - live / reserved),
                prefix_tokens=hits, elapsed_s=elapsed)


def distribution(engine, ids):
    def probabilities(w):
        weight = w.embed_tokens.weight
        x = torch.tensor([ids], device=weight.device)
        cache = allocate_kv_cache(w, 1, len(ids), weight.dtype, weight.device)
        pos = torch.arange(len(ids), device=x.device)[None]
        return step_dense_kv(w, cache, x, pos, 0)[0, -1].float().softmax(0).cpu()

    p, q = probabilities(engine.target), probabilities(engine.draft)
    draws, _ = rejection_sample(p, q, torch.multinomial(q, 20000, replacement=True))
    bins = p.topk(5).indices
    expected = p[bins]
    observed = torch.bincount(draws, minlength=len(p))[bins] / len(draws)
    return {name: values.tolist() + [max(0., 1 - values.sum().item())]
            for name, values in [("Target", expected), ("Verified", observed)]}


def plot(rows, acceptance, dist, quick):
    def bars(ax, labels, values, title, colors):
        rects = ax.bar(labels, values, color=colors, width=.63)
        ax.bar_label(rects, fmt="%.2f", padding=3, fontsize=9)
        ax.set_title(title)
        ax.grid(False, axis="x")
        ax.margins(y=.22)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, (key, title) in zip(axes.flat, [
        ("throughput", "Output tokens / second"), ("ttft_ms", "Mean TTFT (ms)"),
        ("tpot_ms", "Mean TPOT (ms)"), ("p95_ms", "End-to-end p95 (ms)")]):
        bars(ax, STAGES, [r[key] for r in rows], title, COLORS)
    save_plot(fig, "02_throughput_latency_ladder", "Poisson replay", quick)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    bars(ax, ["Static dense", "Paged"], [r["waste_pct"] for r in rows[1:3]],
         "Unused share of assigned KV slots (%)", COLORS[1:3])
    save_plot(fig, "03_kv_waste_comparison", "KV allocation", quick)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    bars(a, KINDS, [100 * x["accepted"] / x["proposed"] for x in acceptance.values()],
         "Greedy draft tokens accepted (%)", COLORS[2:])
    a.set_ylim(0, 112)
    for i, (name, values) in enumerate(dist.items()):
        b.bar(np.arange(6) + (i - .5) * .38, values, .38, color=COLORS[i+1], label=name)
    b.set_xticks(range(6), ["1", "2", "3", "4", "5", "Rest"])
    b.set(title="Next-token probability · 20,000 draws", xlabel="Rank under target")
    b.legend()
    save_plot(fig, "04_speculative_acceptance", "Speculative decoding", quick)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--target", choices=["1.5B", "3B"], default="1.5B")
    parser.add_argument("--rate", type=float, help="requests per second")
    parser.add_argument("--requests", type=int)
    args = parser.parse_args()
    if args.requests is None:
        args.requests = 8 if args.quick else 32
    if args.rate is None:
        args.rate = 1000 if args.quick else 4
    if args.requests < 2 or not 0 < args.rate < math.inf:
        parser.error("Need at least two requests and a finite positive rate")
    torch.manual_seed(42)
    hf, target = model(args.target, args.quick)
    _, draft = model("0.5B", args.quick)
    engine = SpeculativeEngine(draft, target)
    jobs = workload(args)
    rows = []
    for stage in STAGES:
        replay(stage, [Job(0, jobs[0].ids, 4, KINDS[0])], hf, engine, 8)
        for j in jobs:
            j.times.clear()
        rows.append(replay(stage, jobs, hf, engine, 8))
        print(rows[-1], flush=True)
    acceptance = {}
    for kind in KINDS:
        stats = [j.stats for j in jobs if j.kind == kind]
        acceptance[kind] = dict(accepted=sum(s.total_accepted_draft_tokens for s in stats),
                                proposed=sum(s.total_draft_tokens for s in stats))
    dist = distribution(engine, jobs[0].ids)
    save_data("load", args.quick, settings=vars(args), rows=rows, acceptance=acceptance,
              distribution=dist, trace=[(j.arrival, j.kind, j.budget) for j in jobs])
    plot(rows, acceptance, dist, args.quick)


if __name__ == "__main__":
    main()
