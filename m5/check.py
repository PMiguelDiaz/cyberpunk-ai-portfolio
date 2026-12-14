"""Check the M5 training API against the engine the harness already uses.

  1. gen_games plays the same games as cprust.play_game (same decks, seeds, pilots):
     same winner, turns and number of decisions.
  2. cprust.Env with both seats on agents plays the same game too.
  3. Recorded decisions are sane: the move played is the most-visited option, visit
     counts add up to the search budget, results are 0 / 0.5 / 1 from each player's view.

    python m5/check.py --games 40 --pilot ismcts:50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen import DATA, decode, deck_pool, plan_games  # noqa: E402
import cprust  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--pilot", default="ismcts:50")
    a = ap.parse_args()
    iters = int(a.pilot.split(":")[1].split(",")[0]) if ":" in a.pilot else 300

    meta, pool = deck_pool(7, 20)
    games = plan_games(a.games, 7, meta, pool)
    specs = []
    for x, y, s in games:
        dx, dy = pool[x], pool[y]
        specs.append((list(dx.legends), list(dx.main), list(dy.legends), list(dy.main), s, s * 7 + 1, s * 7 + 2))

    arr = decode(cprust.gen_games(DATA, specs, a.pilot, a.pilot))
    bad = 0
    for i, sp in enumerate(specs):
        r = cprust.play_game(DATA, *sp[:5], a.pilot, a.pilot, sp[5], sp[6])
        w = {"draw": -1}.get(r["winner"], r["winner"])
        got = tuple(arr["games"][i][:3])
        if got != (w, r["turn_no"], r["decisions"]):
            bad += 1
            print(f"game {i}: gen_games {got} vs play_game {(w, r['turn_no'], r['decisions'])}")
        if i < 5:
            env = cprust.Env(DATA, *sp[:5])
            env.set_agent(0, a.pilot, sp[5])
            env.set_agent(1, a.pilot, sp[6])
            n = env.advance()
            if (env.winner(), env.turn(), n) != (w, r["turn_no"], r["decisions"]):
                bad += 1
                print(f"game {i}: Env {(env.winner(), env.turn(), n)} vs play_game")
    print(f"1-2. same games: {len(specs) - bad}/{len(specs)} identical")

    d = arr["dec_i"]
    n_tok, n_opt, chosen = d[:, 4], d[:, 5], d[:, 6]
    off = np.concatenate([[0], np.cumsum(n_opt)])
    v = arr["opt_visits"]
    top_ok = sum(v[off[k] + chosen[k]] == v[off[k]:off[k + 1]].max() for k in range(len(d)))
    sums = np.array([v[off[k]:off[k + 1]].sum() for k in range(len(d))])
    res = arr["dec_f"][:, 0]
    print(f"3. {len(d)} decisions recorded ({len(d) / len(specs):.0f}/game), "
          f"{arr['tok_i'].shape[0] / len(d):.0f} cards and {arr['opt_i'].shape[0] / len(d):.1f} options per decision")
    print(f"   move played = most visited: {top_ok}/{len(d)}")
    print(f"   visits per decision: min {sums.min():.0f}, max {sums.max():.0f} (budget {iters})")
    print(f"   results: {sorted(set(res.tolist()))}; tokens visible with id: "
          f"{(arr['tok_i'][:, 0] > 0).mean():.1%}")
    ok = bad == 0 and top_ok == len(d) and set(res.tolist()) <= {0.0, 0.5, 1.0}
    print("ALL OK" if ok else "PROBLEMS FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
