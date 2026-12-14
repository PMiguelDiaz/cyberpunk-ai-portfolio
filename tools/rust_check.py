"""Step 7/8 check: does the Rust engine (cprust) play the same harness games as Python?

    python tools/rust_check.py [--games 40] [--pilot ismcts:20] [--decks decks] [--seed0 1]

Runs gauntlet.play_one on the same jobs twice, in this process: once with the Python
engine and once with cprust. Every record field must match (winner, who went first,
turns, end reason, number of decisions) except the timing. Prints the speedup.
Needs CPBOT_ENGINE (the Python engine folder) and the cprust module installed.
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "harness"))
import gauntlet  # noqa: E402
import cprust  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=40)
ap.add_argument("--pilot", default="ismcts:20")
ap.add_argument("--decks", nargs="*", default=[str(HERE / "decks")])
ap.add_argument("--seed0", type=int, default=1)
a = ap.parse_args()

decks = gauntlet.load_decks(a.decks)
names = sorted(decks)
gauntlet._init(decks)
gauntlet.cprust = cprust
gauntlet.RUST_DATA = str(Path(gauntlet.ENGINE) / "data")
jobs = []
for i in range(a.games):
    da, db = names[i % len(names)], names[(i * 3 + 1) % len(names)]
    jobs.append((da, db, a.seed0 + i, i % 2, a.pilot))

res = {}
for mode in ("python", "rust"):
    gauntlet.RUST = mode == "rust"
    t = time.time()
    res[mode] = [gauntlet.play_one(j) for j in jobs]
    res[mode + "_secs"] = time.time() - t
    print(f"{mode}: {a.games} games in {res[mode + '_secs']:.1f}s", flush=True)

skip = {"secs", "engine"}
bad = [j for j, x, y in zip(jobs, res["python"], res["rust"])
       if {k: v for k, v in x.items() if k not in skip} != {k: v for k, v in y.items() if k not in skip}]
assert all(r.get("engine") == "rust" for r in res["rust"]), "some games didn't run in Rust"
print(f"speedup {res['python_secs'] / res['rust_secs']:.1f}x")
if bad:
    print(f"MISMATCH in {len(bad)} games, first: {bad[0]}")
    sys.exit(1)
print(f"IDENTICAL: all {a.games} games match (pilot {a.pilot}, engine {gauntlet.ENGINE})")
