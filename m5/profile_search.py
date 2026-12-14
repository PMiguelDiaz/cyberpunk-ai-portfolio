"""Where does netsearch spend its time? (before porting the search to Rust)

Plays B games side by side with netsearch:N on both seats for a fixed wall-clock budget and splits
the time into: CPU search work (determinize, tree walk, stepping), cprust.observe_many (encoding),
network forward on the GPU, and the rest. Then times the network alone at several batch sizes, to
see whether the GPU is limited by batch size (latency) or by work (throughput).

  python m5\\profile_search.py                 (B=32, N=16, 60 s)
  python m5\\profile_search.py --batch 128     (more games side by side)
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harness"))

import torch  # noqa: E402

import cprust  # noqa: E402
import netsearch  # noqa: E402
from data import observation_batch_from_buffer  # noqa: E402
from evaluate import load_net  # noqa: E402
from gauntlet import RUST_DATA, load_decks  # noqa: E402
from netplay import net_path  # noqa: E402

HALF = False
T = {"observe": 0.0, "net": 0.0, "post": 0.0, "evals": 0, "positions": 0}


def timed_evaluate(net, envs, device):
    t0 = time.perf_counter()
    buf = cprust.observe_many(envs)
    b = observation_batch_from_buffer(buf, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=HALF):
        logits, v = net(b)
        if device.type == "cuda":
            torch.cuda.synchronize()
    t2 = time.perf_counter()
    probs = torch.softmax(logits.float(), -1).cpu().numpy()
    vals = torch.sigmoid(v.float()).cpu().numpy()
    n_opt = b["opt_mask"].sum(-1).cpu().numpy()
    out = [(probs[i, :n_opt[i]], float(vals[i])) for i in range(len(envs))]
    t3 = time.perf_counter()
    T["observe"] += t1 - t0
    T["net"] += t2 - t1
    T["post"] += t3 - t2
    T["evals"] += 1
    T["positions"] += len(envs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", nargs="+", default=["results/m7/round6/gauntlet"])
    ap.add_argument("--batch", type=int, default=32, help="games side by side")
    ap.add_argument("--sims", type=int, default=16)
    ap.add_argument("--secs", type=float, default=60)
    ap.add_argument("--half", action="store_true", help="run the network in float16 (autocast)")
    a = ap.parse_args()
    global HALF
    HALF = a.half

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_net(net_path(), dev)
    decks = list(load_decks(a.decks).values())
    rng = random.Random(1)
    netsearch._evaluate = timed_evaluate

    def new_env(seed):
        x, y = rng.sample(decks, 2)
        return cprust.Env(RUST_DATA, list(x.legends), list(x.main), list(y.legends), list(y.main), seed)

    envs = [new_env(1000 + i) for i in range(a.batch)]
    seed = 5000
    decisions = games = 0
    t_search = 0.0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < a.secs:
        live = []
        for i, e in enumerate(envs):
            e.advance()
            while not e.over() and (e.n_options() == 1 or e.kind() == "go_first"):
                e.step(0 if e.n_options() == 1 else e.options().index("True"))
                e.advance()
            if e.over():
                games += 1
                seed += 1
                envs[i] = e = new_env(seed)
                continue
            live.append(e)
        if not live:
            continue
        s0 = time.perf_counter()
        picks = netsearch.search_many(net, live, a.sims, dev, 1.5, rng)
        t_search += time.perf_counter() - s0
        for e, (j, _) in zip(live, picks):
            e.step(j)
        decisions += len(live)
    total = time.perf_counter() - t0
    gpu = T["observe"] + T["net"] + T["post"]
    cpu_search = t_search - gpu
    other = total - t_search
    print(f"\n== netsearch:{a.sims}, {a.batch} games side by side, {total:.0f}s on {dev}{' (float16)' if HALF else ''} ==")
    print(f"decisions: {decisions} ({decisions / total:.1f}/s)   finished games: {games} ({games / total:.2f}/s)")
    print(f"network calls: {T['evals']} (avg batch {T['positions'] / max(1, T['evals']):.1f} positions)")
    for name, t in [("search on CPU (determinize, tree walk, stepping)", cpu_search),
                    ("encoding (observe_many + to GPU)", T["observe"]),
                    ("network forward (GPU)", T["net"]),
                    ("reading results back", T["post"]),
                    ("between searches (advance, forced moves)", other)]:
        print(f"  {name:<50} {t:7.1f}s  {100 * t / total:5.1f}%")
    print(f"  per network call: {1000 * T['net'] / max(1, T['evals']):.1f} ms forward, "
          f"{1000 * T['observe'] / max(1, T['evals']):.1f} ms encoding")

    print("\n== network alone, by batch size (positions from these games) ==")
    pool = [e for e in envs if not e.over()] or envs
    for bs in (32, 128, 512):
        batch = (pool * (bs // len(pool) + 1))[:bs]
        b = observation_batch_from_buffer(cprust.observe_many(batch), dev)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=HALF):
            for _ in range(3):
                net(b)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            n = 20
            s = time.perf_counter()
            for _ in range(n):
                net(b)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - s) / n
        print(f"  batch {bs:4d}: {ms:6.1f} ms per call  ->  {1000 * bs / ms:8.0f} positions/s")


if __name__ == "__main__":
    main()
