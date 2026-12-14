"""M5 step 2: self-play training data for the learned pilot.

Plays search-vs-search games in the Rust engine and saves, for every decision where the
search had a real choice, what the deciding player could see, the legal options, how often
the search visited each option, the move played, and the game result. One shard file per
batch of games, so a run can be stopped and resumed (finished shards are skipped).

    python m5/gen.py --games 20000 --pilot ismcts:150 --procs 14 --out data/m5/round0

Deck mix (so one network learns to play any deck):
  - the meta lists (decks/, decks-extra/, decks-arasaka/ if present),
  - decks from earlier builds (results/build-*/candidates),
  - fresh decks for random legal Legend trios (the deckbuilder's generator, random style).
Half the games put a meta list on the other side, the rest pair two random pool decks.
Needs CPBOT_ENGINE (for the card data) and the cprust module.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "harness"))
os.environ.setdefault("CPBOT_RUST", "1")

from gauntlet import ENGINE, load_decks  # noqa: E402
import cprust  # noqa: E402

DATA = str(Path(ENGINE) / "data")
GAMES_PER_SHARD = 8
FIELDS_I = {"dec_i": 7, "tok_i": 3, "opt_i": 4, "games": 4}


def decode(buf: dict) -> dict:
    """gen_games / Env.observe byte buffers -> numpy arrays with their row shapes."""
    info = cprust.encoding_info()
    shapes = {"dec_i": 7, "dec_f": 2, "scalars": info["n_scalars"], "tok_i": 3, "tok_f": info["tok_f"],
              "opt_i": 4, "opt_f": info["opt_f"], "opt_visits": 1, "opt_q": 1, "games": 4}
    out = {}
    for k, w in shapes.items():
        if k not in buf:
            continue
        a = np.frombuffer(buf[k], dtype="<i4" if k in FIELDS_I else "<f4")
        out[k] = a.reshape(-1, w) if w > 1 else a.copy()
    return out


# ------------------------------------------------------------------ deck pool

def deck_pool(seed: int, n_random: int):
    from build import COLOR_LETTER, make_candidate  # noqa: F401  (needs the engine import above)
    from cpbot import default_db

    db = default_db()
    meta_dirs = [ROOT / d for d in ("decks", "decks-extra", "decks-arasaka") if (ROOT / d).is_dir()]
    meta = load_decks([str(d) for d in meta_dirs]) if meta_dirs else {}
    pool = dict(meta)
    for f in sorted((ROOT / "results").glob("build-*/candidates/*.txt")):
        try:
            from build import load_saved
            pool[f"{f.parent.parent.name}/{f.stem}"] = load_saved(f, db)
        except Exception:
            pass
    rng = random.Random(seed)
    legs = [c for c in db.legends() if c.legal]
    meta_cards = {i for d in meta.values() for i in d.main}
    made = 0
    tries = 0
    while made < n_random and tries < n_random * 20:
        tries += 1
        trio = rng.sample(legs, 3)
        names = [c.names for c in trio]
        if names[0] & names[1] or names[0] & names[2] or names[1] & names[2]:
            continue
        trio = sorted(trio, key=lambda c: c.title)
        style = rng.choice(["aggro", "midrange", "control", "gear", "engine"])
        try:
            d = make_candidate(trio, db, rng, style, meta_cards)
        except Exception:
            continue
        pool[f"random-{made}"] = d
        made += 1
    return meta, pool


def plan_games(n_games: int, seed: int, meta: dict, pool: dict):
    """[(name0, name1, game_seed)] — deterministic for a given pool and seed."""
    rng = random.Random(f"m5-games-{seed}")
    meta_names, pool_names = sorted(meta), sorted(pool)
    out = []
    for i in range(n_games):
        a = rng.choice(pool_names)
        b = rng.choice(meta_names) if (meta_names and rng.random() < 0.5) else rng.choice(pool_names)
        if rng.random() < 0.5:
            a, b = b, a
        out.append((a, b, seed * 1_000_000 + i))
    return out


# ------------------------------------------------------------------ workers

_POOL: dict = {}


def _init(pool):
    global _POOL
    _POOL = pool


def run_shard(job):
    path, games, pilot = job
    specs = []
    for a, b, s in games:
        da, dbk = _POOL[a], _POOL[b]
        specs.append((list(da.legends), list(da.main), list(dbk.legends), list(dbk.main), s, s * 7 + 1, s * 7 + 2))
    t = time.time()
    arr = decode(cprust.gen_games(DATA, specs, pilot, pilot))
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, **arr, decks=np.array(json.dumps([[a, b, s] for a, b, s in games])),
                        meta=np.array(json.dumps({"pilot": pilot, "encoding": cprust.encoding_info()["version"]})))
    os.replace(tmp, path)
    return len(games), int(arr["dec_i"].shape[0]), time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--pilot", default="ismcts:150")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--random-decks", type=int, default=300, help="fresh decks for random Legend trios")
    ap.add_argument("--out", default=str(ROOT / "data" / "m5" / "round0"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, pool = deck_pool(a.seed, a.random_decks)
    games = plan_games(a.games, a.seed, meta, pool)
    shards = [games[i:i + GAMES_PER_SHARD] for i in range(0, len(games), GAMES_PER_SHARD)]
    jobs = [(out / f"shard-{k:05d}.npz", g, a.pilot) for k, g in enumerate(shards)]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"Deck pool: {len(meta)} meta lists, {len(pool) - len(meta)} others "
          f"({sum(n.startswith('random-') for n in pool)} random trios)", flush=True)
    print(f"{len(games)} games at {a.pilot} in {len(jobs)} shards: {len(jobs) - len(todo)} done, "
          f"{len(todo)} to play, {a.procs} processes [engine: Rust]", flush=True)
    if not todo:
        return
    (out / "info.json").write_text(json.dumps({"pilot": a.pilot, "games": a.games, "seed": a.seed,
                                               "encoding": cprust.encoding_info()}, indent=1))
    t0 = time.time()
    n_games = n_dec = 0
    total = sum(len(j[1]) for j in todo)
    with Pool(a.procs, initializer=_init, initargs=(pool,)) as p:
        for i, (g, d, _) in enumerate(p.imap_unordered(run_shard, todo), 1):
            n_games += g
            n_dec += d
            if i % max(1, len(todo) // 50) == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {n_games}/{total} games, {el:.0f}s elapsed, ~{el / n_games * (total - n_games):.0f}s left "
                      f"({n_dec} decisions recorded)", flush=True)
    size = sum(f.stat().st_size for f in out.glob("shard-*.npz"))
    print(f"Done: {out} ({size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
