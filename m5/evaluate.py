"""M5 step 4: how strong is the trained network?

The network plays every meta deck against every other one (both seats, paired seeds), with
the search bot on the other side, and plays the same games search-vs-search as a baseline.
It also times both, since the goal is a stronger pilot for the same thinking time.

    python m5/evaluate.py --net m5/nets/round0/net.pt --vs ismcts:150 --pairs 10

"net" = the network alone: one forward pass per decision, picks its top option.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harness"))
os.environ.setdefault("CPBOT_RUST", "1")

from data import observation_batch  # noqa: E402
from netsearch import search_many  # noqa: E402
from gen import DATA  # noqa: E402
from gauntlet import load_decks, wilson  # noqa: E402
from model import PilotNet  # noqa: E402
import cprust  # noqa: E402


def load_net(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    from cpbot import default_db
    from model import card_feature_table
    table, _ = card_feature_table(default_db())
    net = PilotNet(table, ck["encoding"], **ck["cfg"]).to(device)
    net.load_state_dict(ck["state"])
    net.eval()
    return net


SIMS = 0          # set from --pilot: 0 = network alone, N = network-guided search with N iterations
C_PUCT = 1.5
_RNG = None


@torch.no_grad()
def net_moves(net, envs, device):
    """Pick a move for each env (all waiting on the network's seat); one batched forward pass,
    or a network-guided search (all envs searched in lockstep)."""
    picks = {}
    need = []
    for i, e in enumerate(envs):
        n = e.n_options()
        if n == 1:
            picks[i] = 0
        elif e.kind() == "go_first":
            picks[i] = e.options().index("True")
        else:
            need.append(i)
    if need and SIMS:
        res = search_many(net, [envs[i] for i in need], SIMS, device, C_PUCT, _RNG)
        for i, (j, _) in zip(need, res):
            picks[i] = j
    elif need:
        b = observation_batch([envs[i].observe() for i in need], device)
        logits, _ = net(b)
        for i, j in zip(need, logits.argmax(-1).tolist()):
            picks[i] = j
    return [picks[i] for i in range(len(envs))]


def play_batch(net, games, vs, device, net_seat_of):
    """games: [(deck0, deck1, seed)]; the network plays seat net_seat_of[k] in game k."""
    envs = []
    for k, (d0, d1, seed) in enumerate(games):
        e = cprust.Env(DATA, list(d0.legends), list(d0.main), list(d1.legends), list(d1.main), seed)
        s = net_seat_of[k]
        e.set_agent(1 - s, vs, seed * 7 + 2 - s)
        envs.append(e)
    t_net = t_vs = 0.0
    n_net = n_vs = 0
    live = list(range(len(envs)))
    while live:
        t = time.time()
        for k in live:
            n_vs += envs[k].advance()
        t_vs += time.time() - t
        live = [k for k in live if not envs[k].over()]
        if not live:
            break
        t = time.time()
        picks = net_moves(net, [envs[k] for k in live], device)
        for k, j in zip(live, picks):
            envs[k].step(j)
        t_net += time.time() - t
        n_net += len(live)
    return [e.winner() for e in envs], t_net, t_vs, n_net, n_vs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default=str(HERE / "nets" / "round0" / "net.pt"))
    ap.add_argument("--pilot", default="net",
                    help="net = network alone; netsearch:N = network-guided search, N iterations per decision")
    ap.add_argument("--c", type=float, default=1.5, help="exploration constant for netsearch")
    ap.add_argument("--vs", default="ismcts:150", help="search bot on the other side")
    ap.add_argument("--decks", default=str(HERE.parent / "decks"))
    ap.add_argument("--pairs", type=int, default=10, help="seeds per ordered deck pairing")
    ap.add_argument("--baseline", action="store_true", help="also play the same games search vs search")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    net = load_net(a.net, device)
    global SIMS, C_PUCT, _RNG
    import random
    SIMS = int(a.pilot.split(":")[1]) if a.pilot.startswith("netsearch:") else 0
    C_PUCT, _RNG = a.c, random.Random(12345)
    who = "network alone" if not SIMS else f"network-guided search ({SIMS} iterations)"
    decks = load_decks([a.decks])
    names = sorted(decks)
    games, seats, labels = [], [], []
    for x, y in itertools.permutations(names, 2):
        for i in range(a.pairs):
            for s in (0, 1):
                seed = 900_000 + 1000 * names.index(x) + 100 * names.index(y) + i
                d = (decks[x], decks[y]) if s == 0 else (decks[y], decks[x])
                games.append((d[0], d[1], seed))
                seats.append(s)
                labels.append(x)
    print(f"{len(games)} games: {who} (playing each meta deck) vs {a.vs}", flush=True)
    t0 = time.time()
    wins, t_net, t_vs, n_net, n_vs = [], 0.0, 0.0, 0, 0
    chunk = 64
    for s in range(0, len(games), chunk):
        w, tn, tv, nn_, nv = play_batch(net, games[s:s + chunk], a.vs, device, seats[s:s + chunk])
        wins += w
        t_net, t_vs, n_net, n_vs = t_net + tn, t_vs + tv, n_net + nn_, n_vs + nv
        print(f"  {len(wins)}/{len(games)} games, {time.time() - t0:.0f}s", flush=True)
    score = [0.5 if w == -1 else float(w == seats[k]) for k, w in enumerate(wins)]
    k = sum(score)
    lo, hi = wilson(k, len(score))
    lines = [f"{who} vs {a.vs}: {k / len(score):.1%} (95% CI {lo:.1%}–{hi:.1%}) over {len(score)} games"]
    for nme in names:
        sc = [s for s, l in zip(score, labels) if l == nme]
        lines.append(f"  piloting {nme}: {sum(sc) / len(sc):.1%} ({len(sc)} games)")
    lines.append(f"Thinking time per decision: {who} {1000 * t_net / max(1, n_net):.1f} ms (batched), "
                 f"{a.vs} {1000 * t_vs / max(1, n_vs):.1f} ms (includes forced moves)")
    print("\n" + "\n".join(lines))
    log = HERE.parent / "results" / "m5-evaluate.md"
    log.parent.mkdir(exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n## {time.strftime('%Y-%m-%d %H:%M')} · net {a.net} · decks {a.decks}\n\n```\n" + "\n".join(lines) + "\n```\n")
    print(f"(saved to {log})")

    if a.baseline:
        print(f"\nBaseline: the same games with {a.vs} on both sides", flush=True)
        base = []
        for (d0, d1, seed), s in zip(games, seats):
            r = cprust.play_game(DATA, list(d0.legends), list(d0.main), list(d1.legends), list(d1.main), seed,
                                 a.vs, a.vs, seed * 7 + 1, seed * 7 + 2)
            w = -1 if r["winner"] == "draw" else r["winner"]
            base.append(0.5 if w == -1 else float(w == s))
        print(f"  search playing the network's side: {np.mean(base):.1%} (should be near 50%)")


if __name__ == "__main__":
    main()
