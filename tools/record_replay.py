"""Record AI-vs-AI games for the replay viewer (tools/replay_viewer.html).

Plays games between two decks with the network-guided search on both seats and saves, at every real
decision, the full board, the options, what the AI chose and how it rated each option (visits, win
chance). Writes one self-contained .html file you can double-click: the viewer with the games inside.

  python tools\\record_replay.py --a results\\build-core-alt-cunningham+hanako-arasaka-counter\\best-ai.txt --b decks-m7\\m7r1-improve-jackie-mf+padre+v-streetkid-4952.txt
  python tools\\record_replay.py --a <deck> --b <deck> --games 6 --pilot netsearch:64 --out results\\replays\\bbg-vs-maxtac.html

Decks: a decklist .txt file, or a deck name from --decks folders (default: the M7 meta gauntlet).
Seats alternate, so deck A goes first in about half the games.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "m5"))
os.environ.setdefault("CPBOT_RUST", "1")

import torch  # noqa: E402

import cprust  # noqa: E402
from cpbot import default_db  # noqa: E402
from evaluate import load_net  # noqa: E402
from gauntlet import RUST_DATA, load_decks  # noqa: E402
from netplay import net_path  # noqa: E402
from netsearch import search_many  # noqa: E402


def get_deck(spec, pool):
    p = Path(spec)
    if p.suffix == ".txt" and p.exists():
        return p.stem, load_decks([str(p)])[p.stem]
    if spec in pool:
        return spec, pool[spec]
    sys.exit(f"Deck not found: {spec} (give a .txt file or one of: {', '.join(sorted(pool))})")


def card_table(db, cids):
    out = {}
    for cid in sorted(cids):
        c = db.cards[cid]
        out[cid] = {"title": c.title, "slug": c.slug, "name": c.name, "subtitle": c.subtitle, "type": c.type, "color": c.color,
                    "cost": c.cost, "power": c.power, "ram": c.ram_cost, "ram_provided": c.ram_provided,
                    "sell": c.sell, "keywords": sorted(c.keywords), "tags": sorted(c.tags), "text": c.text}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="deck A (.txt file or deck name)")
    ap.add_argument("--b", required=True, help="deck B (.txt file or deck name)")
    ap.add_argument("--decks", nargs="+", default=["results/m7/round6/gauntlet", "decks-m7"])
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--pilot", default="netsearch:32", help="netsearch:N (N = look-ahead per decision)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.chdir(ROOT)
    if not a.pilot.startswith("netsearch:"):
        sys.exit("--pilot must be netsearch:N")
    sims = int(a.pilot.split(":")[1])
    pool = {}
    for d in a.decks:
        if Path(d).exists():
            pool.update(load_decks([d]))
    name_a, deck_a = get_deck(a.a, pool)
    name_b, deck_b = get_deck(a.b, pool)
    seed = a.seed if a.seed is not None else int(time.time()) % 100000
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_net(net_path(), dev)
    db = default_db()

    games = []
    for i in range(a.games):
        seats = (deck_a, deck_b) if i % 2 == 0 else (deck_b, deck_a)
        names = (name_a, name_b) if i % 2 == 0 else (name_b, name_a)
        e = cprust.Env(RUST_DATA, list(seats[0].legends), list(seats[0].main), list(seats[1].legends),
                       list(seats[1].main), seed * 100 + i)
        e.enable_trace()
        games.append({"env": e, "names": list(names), "frames": [], "events": []})
    rng = random.Random(seed)
    t0 = time.time()
    live = list(range(len(games)))
    while live:
        ask = []
        for k in live:
            g = games[k]
            e = g["env"]
            while not e.over() and (e.n_options() == 1 or e.kind() == "go_first"):
                e.step(0 if e.n_options() == 1 else e.options().index("True"))
            if e.over():
                continue
            ask.append(k)
        for k in [k for k in live if k not in ask]:
            g = games[k]
            g["frames"].append({"state": json.loads(g["env"].state_json()),
                                "events": json.loads(g["env"].take_trace()), "final": True})
        live = ask
        if not ask:
            break
        envs = [games[k]["env"] for k in ask]
        states = [json.loads(e.state_json()) for e in envs]
        res = search_many(net, envs, sims, dev, 1.5, rng, full=True)
        for k, e, st, (best, visits, q, v) in zip(ask, envs, states, res):
            g = games[k]
            g["frames"].append({"state": st, "events": json.loads(e.take_trace()), "pick": best,
                                "visits": list(visits), "q": [round(x, 4) for x in q], "v": round(v, 4)})
            e.step(best)
        done = len(games) - len(live)
        print(f"\r  {sum(len(g['frames']) for g in games)} decisions recorded, {done}/{len(games)} games over,"
              f" {time.time() - t0:.0f}s", end="", flush=True)
    print()

    cids = set()
    out_games = []
    for g in games:
        for c in g["frames"][0]["state"]["cards"]:
            cids.add(c[0])
        last = g["frames"][-1]["state"]
        out_games.append({"decks": g["names"], "winner": last["winner"], "end_reason": last["end_reason"],
                          "turns": last["turn"], "frames": g["frames"]})
        w = last["winner"]
        print(f"  game {len(out_games)}: {g['names'][0]} (P1) vs {g['names'][1]} (P2) → "
              f"{'draw' if w == -1 else g['names'][w] + ' wins'} on turn {last['turn']} ({last['end_reason']})")
    data = {"meta": {"deck_a": name_a, "deck_b": name_b, "pilot": a.pilot, "seed": seed,
                     "created": datetime.now().strftime("%Y-%m-%d %H:%M"), "net": Path(net_path()).name},
            "cards": card_table(db, cids), "games": out_games}

    out = Path(a.out or f"results/replays/{name_a[:40]}--vs--{name_b[:40]}-{seed}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    tpl = (ROOT / "tools" / "replay_viewer.html").read_text(encoding="utf-8")
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(tpl.replace("/*REPLAY_DATA*/null", blob), encoding="utf-8")
    print(f"\nReplay: {out}  ({out.stat().st_size / 1e6:.1f} MB) — double-click it to open in your browser")


if __name__ == "__main__":
    main()
