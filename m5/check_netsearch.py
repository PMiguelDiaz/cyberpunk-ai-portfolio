"""Check that the Rust network search (cprust.NetSearch) chooses exactly what the Python one does.

Plays games side by side; at every searched decision runs both searches from the same positions
with the same random seeds, compares chosen move, visit counts, values and root value, then plays
the move and goes on. Ends with IDENTICAL or MISMATCH, and the time each search took.

  python m5\\check_netsearch.py                         (16 games, netsearch:16)
  python m5\\check_netsearch.py --games 32 --sims 32
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harness"))

import torch  # noqa: E402

import cprust  # noqa: E402
from evaluate import load_net  # noqa: E402
from gauntlet import RUST_DATA, load_decks  # noqa: E402
from netplay import net_path  # noqa: E402
from netsearch import search_many_py, search_many_rust  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", nargs="+", default=["results/m7/round6/gauntlet"])
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--sims", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=60, help="searched decision batches to check")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if not hasattr(cprust, "NetSearch"):
        sys.exit("The installed cprust has no NetSearch: rebuild it (cprust\\BUILD-WINDOWS.md step 3).")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    net = load_net(net_path(), dev)
    decks = list(load_decks(a.decks).values())
    rng = random.Random(a.seed)
    envs = []
    for i in range(a.games):
        x, y = rng.sample(decks, 2)
        envs.append(cprust.Env(RUST_DATA, list(x.legends), list(x.main), list(y.legends), list(y.main), a.seed * 1000 + i))

    checked = mism = 0
    tp = tr = 0.0
    for step in range(a.max_steps):
        live = []
        for e in envs:
            while not e.over() and (e.n_options() == 1 or e.kind() == "go_first"):
                e.step(0 if e.n_options() == 1 else e.options().index("True"))
            if not e.over():
                live.append(e)
        if not live:
            break
        seed = rng.getrandbits(32)
        t0 = time.perf_counter()
        rp = search_many_py(net, live, a.sims, dev, 1.5, random.Random(seed), full=True)
        t1 = time.perf_counter()
        rr = search_many_rust(net, live, a.sims, dev, 1.5, random.Random(seed), full=True)
        t2 = time.perf_counter()
        tp += t1 - t0
        tr += t2 - t1
        for k, (p, r) in enumerate(zip(rp, rr)):
            checked += 1
            same = (p[0] == r[0] and list(p[1]) == list(r[1])
                    and all(abs(x - y) < 1e-12 for x, y in zip(p[2], r[2])) and abs(p[3] - r[3]) < 1e-12)
            if not same:
                mism += 1
                if mism <= 5:
                    print(f"MISMATCH at batch {step}, game {k}: options {live[k].options()}")
                    print(f"  python: pick {p[0]} visits {list(p[1])} q {[round(x, 4) for x in p[2]]} v {p[3]:.4f}")
                    print(f"  rust:   pick {r[0]} visits {list(r[1])} q {[round(x, 4) for x in r[2]]} v {r[3]:.4f}")
        for e, p in zip(live, rp):
            e.step(p[0])
    print(f"\n{checked} searched decisions compared (netsearch:{a.sims}, {a.games} games side by side, {dev})")
    print(f"search time: Python {tp:.1f}s, Rust {tr:.1f}s  ->  {tp / max(tr, 1e-9):.1f}x"
          f"  (both include the same network calls)")
    print("IDENTICAL" if mism == 0 else f"MISMATCH in {mism} of {checked} decisions")


if __name__ == "__main__":
    main()
