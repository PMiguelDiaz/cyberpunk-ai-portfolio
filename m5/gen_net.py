"""Expert iteration, round 1+: training data from network-guided search self-play.

Same deck mix, shard format and resume behaviour as m5/gen.py, but both seats play with
netsearch (the current network + search), so the next network learns from a stronger
teacher. Train on it with a flatter target than round 0 (the search's visits are already
concentrated): python m5/train.py --data data/m5/round1 --tau 1 --out m5/nets/round1

    python m5/gen_net.py --games 30000 --sims 32 --procs 6 --out data/m5/round1

Network: --net (default $CPAI_NET or m5/nets/round0/net.pt).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harness"))
os.environ.setdefault("CPBOT_RUST", "1")

from gen import DATA, decode, deck_pool, plan_games  # noqa: E402
from netplay import net_path  # noqa: E402

GAMES_PER_SHARD = 32
_W: dict = {}


def _init(pool, path):
    import torch
    from evaluate import load_net
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _W.update(pool=pool, net=load_net(path, dev), device=dev)


def run_shard(job):
    import cprust
    from netsearch import search_many

    path, games, sims, label = job
    pool, net, dev = _W["pool"], _W["net"], _W["device"]
    t0 = time.time()
    envs = []
    for a, b, s in games:
        da, db_ = pool[a], pool[b]
        e = cprust.Env(DATA, list(da.legends), list(da.main), list(db_.legends), list(db_.main), s)
        e.skip_forced()
        envs.append(e)
    rng = random.Random(games[0][2] * 17 + 3)
    recs = [[] for _ in envs]          # per game: list of per-decision dicts of arrays
    moves = [0] * len(envs)
    live = [k for k in range(len(envs)) if not envs[k].over()]
    while live:
        arr = decode(cprust.observe_many([envs[k] for k in live]))
        res = search_many(net, [envs[k] for k in live], sims, dev, 1.5, rng, full=True)
        to = oo = 0
        for row, k in enumerate(live):
            nt, no = int(arr["dec_i"][row, 4]), int(arr["dec_i"][row, 5])
            best, visits, q, v = res[row]
            dec = arr["dec_i"][row].copy()
            dec[0], dec[6] = k, best
            recs[k].append({
                "dec_i": dec, "dec_f": np.array([np.nan, q[best]], np.float32),
                "scalars": arr["scalars"][row],
                "tok_i": arr["tok_i"][to:to + nt], "tok_f": arr["tok_f"][to:to + nt],
                "opt_i": arr["opt_i"][oo:oo + no], "opt_f": arr["opt_f"][oo:oo + no],
                "opt_visits": np.array(visits, np.float32), "opt_q": np.array(q, np.float32),
            })
            to += nt
            oo += no
            envs[k].step_auto(best)
            moves[k] += 1
        live = [k for k in live if not envs[k].over()]

    out = {k: [] for k in ("dec_i", "dec_f", "scalars", "tok_i", "tok_f", "opt_i", "opt_f", "opt_visits", "opt_q")}
    games_arr = []
    for k, e in enumerate(envs):
        w = e.winner()
        for r in recs[k]:
            p = int(r["dec_i"][1])
            r["dec_f"][0] = 0.5 if w == -1 else float(w == p)
            for f in out:
                out[f].append(r[f] if r[f].ndim > 1 or f in ("opt_visits", "opt_q") else r[f][None])
        games_arr.append([w, e.turn(), moves[k], len(recs[k])])
    arrs = {f: np.concatenate(v) for f, v in out.items()}
    arrs["games"] = np.array(games_arr, np.int32)
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, **arrs, decks=np.array(json.dumps([[a, b, s] for a, b, s in games])),
                        meta=np.array(json.dumps({"pilot": label, "net": net_path(),
                                                  "encoding": cprust.encoding_info()["version"]})))
    os.replace(tmp, path)
    return len(games), int(arrs["dec_i"].shape[0]), time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=30000)
    ap.add_argument("--sims", type=int, default=32)
    ap.add_argument("--procs", type=int, default=int(os.environ.get("CPAI_NET_PROCS", "6")))
    ap.add_argument("--seed", type=int, default=2, help="different from round 0's seed 1 = fresh games")
    ap.add_argument("--random-decks", type=int, default=300)
    ap.add_argument("--net", default=None)
    ap.add_argument("--out", default=str(HERE.parent / "data" / "m5" / "round1"))
    a = ap.parse_args()
    if a.net:
        os.environ["CPAI_NET"] = a.net
    label = f"netsearch:{a.sims}"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, pool = deck_pool(a.seed, a.random_decks)
    games = plan_games(a.games, a.seed, meta, pool)
    shards = [games[i:i + GAMES_PER_SHARD] for i in range(0, len(games), GAMES_PER_SHARD)]
    jobs = [(out / f"shard-{k:05d}.npz", g, a.sims, label) for k, g in enumerate(shards)]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"Deck pool: {len(meta)} meta lists, {len(pool) - len(meta)} others", flush=True)
    print(f"{len(games)} games at {label} (network {net_path()}) in {len(jobs)} shards: "
          f"{len(jobs) - len(todo)} done, {len(todo)} to play, {a.procs} processes", flush=True)
    if not todo:
        return
    import cprust
    (out / "info.json").write_text(json.dumps({"pilot": label, "net": net_path(), "games": a.games, "seed": a.seed,
                                               "encoding": cprust.encoding_info()}, indent=1))
    t0 = time.time()
    n_games = n_dec = 0
    total = sum(len(j[1]) for j in todo)
    ctx = get_context("spawn")
    with ctx.Pool(a.procs, initializer=_init, initargs=(pool, net_path())) as p:
        for i, (g, d, _) in enumerate(p.imap_unordered(run_shard, todo), 1):
            n_games += g
            n_dec += d
            el = time.time() - t0
            if i % max(1, len(todo) // 100) == 0 or i == len(todo):
                print(f"  {n_games}/{total} games, {el:.0f}s elapsed, ~{el / n_games * (total - n_games):.0f}s left "
                      f"({n_dec} decisions recorded)", flush=True)
    size = sum(f.stat().st_size for f in out.glob("shard-*.npz"))
    print(f"Done: {out} ({size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
