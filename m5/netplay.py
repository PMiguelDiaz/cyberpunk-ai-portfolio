"""Play harness jobs where a seat uses the network: pilot specs "net" (network alone) or
"netsearch:N" (network-guided search, N iterations per decision). Used by gauntlet.run_jobs,
so gauntlet.py, build.py and deck_report-style runs accept these pilots like any other.

Each worker process loads the network once (GPU if available) and keeps up to $CPAI_NET_BATCH
(default 512) games live side by side, starting a new job whenever one ends, so each network call
scores a full batch. (M6 used fixed chunks of 32, whose batches shrank as games finished.) Records match play_one's.

Network file: $CPAI_NET, default m5/nets/round0/net.pt.
Processes: --procs is capped at $CPAI_NET_PROCS (default 3). Measured on the RTX 2060 / 3700X, 2240 games at
netsearch:16: 6 procs x 128 games 229 s, 6 x 384 195 s, 3 x 512 185 s (fastest).
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GAMES_PER_CHUNK = 256    # jobs handed to a worker at a time
WINDOW = int(os.environ.get("CPAI_NET_BATCH", "512"))   # games live at once per worker (network batch)
_W: dict = {}


def is_net(spec: str) -> bool:
    return spec == "net" or spec.startswith("netsearch:")


def net_path() -> str:
    return os.environ.get("CPAI_NET", str(HERE / "nets" / "round0" / "net.pt"))


def _init(decks, path, data_dir):
    import torch
    from evaluate import load_net
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _W.update(decks=decks, net=load_net(path, dev), device=dev, data=data_dir)


def _sims(spec):
    return 0 if spec == "net" else int(spec.split(":")[1])


def _new_env(job, decks, data):
    import cprust
    a, b, seed, a_seat, pilot, *spec = job
    pa, pb = spec if spec else (pilot, pilot)
    seats = [decks[a], decks[b]] if a_seat == 0 else [decks[b], decks[a]]
    ss = [pa, pb] if a_seat == 0 else [pb, pa]
    e = cprust.Env(data, list(seats[0].legends), list(seats[0].main), list(seats[1].legends),
                   list(seats[1].main), seed)
    for s in (0, 1):
        if not is_net(ss[s]):
            e.set_agent(s, ss[s], seed * 7 + 1 + s)
    return e, ss


def _record(job, e, n, secs):
    a, b, seed, a_seat, pilot, *spec = job
    pa, pb = spec if spec else (pilot, pilot)
    w = e.winner()
    score = 0.5 if w == -1 else float(w == a_seat)
    return {"a": a, "b": b, "seed": seed, "a_seat": a_seat, "pilot": pilot, "pilot_a": pa, "pilot_b": pb,
            "score_a": score, "a_went_first": e.first_player() == a_seat, "turns": e.turn(), "end": e.end_reason(),
            "decisions": n, "secs": secs, "engine": "rust", "net": Path(net_path()).as_posix()}


def _play_chunk(jobs):
    """Play a chunk of jobs keeping up to WINDOW games live at once: when a game ends the next job
    starts in its place, so every network call scores a full batch (the GPU takes about as long for
    128 positions as for 32)."""
    import cprust
    import torch
    from data import observation_batch_from_buffer
    from netsearch import search_many

    decks, net, dev, data = _W["decks"], _W["net"], _W["device"], _W["data"]
    t0 = time.time()
    rng = random.Random(jobs[0][2] * 31 + 7)
    queue = list(range(len(jobs)))[::-1]
    live: dict[int, list] = {}          # job index -> [env, seat specs, decisions]
    out = [None] * len(jobs)

    def refill():
        while queue and len(live) < WINDOW:
            j = queue.pop()
            e, ss = _new_env(jobs[j], decks, data)
            st = [e, ss, e.advance()]      # let scripted seats (e.g. ismcts) move first
            if e.over():
                out[j] = st
            else:
                live[j] = st

    refill()
    while live:
        for j in list(live):
            st = live[j]
            st[2] += st[0].advance()
            if st[0].over():
                out[j] = st
                del live[j]
        refill()
        groups: dict[int, list[int]] = {}
        for j, st in live.items():
            e = st[0]
            if e.over():
                continue
            if e.n_options() == 1:
                e.step(0)
                st[2] += 1
            elif e.kind() == "go_first":
                e.step(e.options().index("True"))
                st[2] += 1
            else:
                groups.setdefault(_sims(st[1][e.player()]), []).append(j)
        for sims, js in groups.items():
            envs = [live[j][0] for j in js]
            if sims:
                picks = [k for k, _ in search_many(net, envs, sims, dev, 1.5, rng)]
            else:
                with torch.no_grad():
                    logits, _ = net(observation_batch_from_buffer(cprust.observe_many(envs), dev))
                picks = logits.argmax(-1).tolist()
            for j, k in zip(js, picks):
                live[j][0].step(k)
                live[j][2] += 1
    secs = round((time.time() - t0) / len(jobs), 2)
    return [_record(job, st[0], st[2], secs) for job, st in zip(jobs, out)]


def run_jobs_net(todo, decks, out, procs, data_dir):
    procs = max(1, min(procs, int(os.environ.get("CPAI_NET_PROCS", "3")), len(todo)))
    # split evenly so every process gets work, in chunks of at most max(GAMES_PER_CHUNK, 2 x WINDOW) jobs
    n_chunks = max(procs, -(-len(todo) // max(GAMES_PER_CHUNK, 2 * WINDOW)))
    size = -(-len(todo) // n_chunks)
    chunks = [todo[i:i + size] for i in range(0, len(todo), size)]
    print(f"  [network pilot: {net_path()}, {procs} processes, up to {WINDOW} games side by side each]",
          flush=True)
    t0 = time.time()
    n = 0
    ctx = get_context("spawn")
    with ctx.Pool(procs, initializer=_init, initargs=(decks, net_path(), data_dir)) as pool, open(out, "a") as f:
        for recs in pool.imap_unordered(_play_chunk, chunks):
            for r in recs:
                f.write(json.dumps(r) + "\n")
            f.flush()
            n += len(recs)
            el = time.time() - t0
            print(f"  {n}/{len(todo)} games, {el:.0f}s elapsed, ~{el / n * (len(todo) - n):.0f}s left", flush=True)
