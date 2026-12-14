"""M2 self-play data: varied decks vs the meta, with per-card logs.

    python harness/selfplay.py --decks decks --pilot ismcts:50 --games 2000 --procs 8 --out data/selfplay.jsonl

Each game:
- picks a base deck from --decks and makes a *variant* of it by k random legal swaps
  (remove one copy of a card, add one copy of another card its Legends allow),
  k drawn from 0..--max-swaps. The variant keeps the base deck's Legends and size.
- plays it against an unchanged copy of a random gauntlet deck (can be its own base)
- records: the variant's full card list, opponent, seat, result, plus a compact
  event log (plays, calls, attacks, steals, defeats) and which cards the variant saw.

Games are seeded by game id, so a run is reproducible and resumable: re-running with
the same --out skips finished game ids, and a larger --games adds new ones.
The variant's swaps give the synergy model (harness/synergy.py) the variation it needs
to tell which cards and pairs raise the win rate, around decks that are already good.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gauntlet import ENGINE, load_decks, make_agent  # noqa: E402,F401

from cpbot import Game, default_db  # noqa: E402
from cpbot.deck import Deck, eligible_main_cards, validate, MAX_COPIES  # noqa: E402

LOG_EVENTS = {"played_unit", "played_gear", "played_program", "call", "attack",
              "steal", "sell", "defeated", "blocker_used"}


class RecordingGame(Game):
    """Game that writes a compact event log. Search clones are plain Game objects
    (Game.clone builds a Game), so only the real game is recorded."""

    def emit(self, event, **ev):
        if event in LOG_EVENTS:
            uid = ev.get("uid", ev.get("actor"))
            p = ev.get("player")
            if p is None and uid is not None:
                p = self.cards[uid].owner
            cid = self.cards[uid].cid if uid is not None else None
            extra = None
            if event == "played_gear" and ev.get("host") is not None:
                extra = self.cards[ev["host"]].cid
            elif event == "defeated" and ev.get("by") is not None and ev["by"] in self.cards:
                extra = self.cards[ev["by"]].cid
            self._events.append([self.turn_no, p, event, cid, extra])
        return super().emit(event, **ev)


def make_variant(base: Deck, rng: random.Random, db, k: int) -> tuple[Deck, list]:
    legs = [db.cards[i] for i in base.legends]
    pool = [c.idx for c in eligible_main_cards(legs, db)]
    main = list(base.main)
    swaps = []
    for _ in range(k):
        counts = Counter(main)
        out = rng.choice(main)
        options = [c for c in pool if c != out and counts[c] < MAX_COPIES]
        if not options:
            break
        new = rng.choice(options)
        main.remove(out)
        main.append(new)
        swaps.append([out, new])
    d = Deck(list(base.legends), main)
    errs = validate(d, db)
    if errs:
        raise RuntimeError(f"variant not legal: {errs}")
    return d, swaps


_DECKS: dict = {}
_DB = None


def _init(decks):
    global _DECKS, _DB
    _DECKS, _DB = decks, default_db()


def play(job):
    gid, pilot, max_swaps = job
    rng = random.Random(10_000_019 * gid + 7)
    names = sorted(_DECKS)
    base_name = rng.choice(names)
    opp_name = rng.choice(names)
    k = rng.randint(0, max_swaps)
    var, swaps = make_variant(_DECKS[base_name], rng, _DB, k)
    seat = rng.randint(0, 1)
    seats = [var, _DECKS[opp_name]] if seat == 0 else [_DECKS[opp_name], var]
    t = time.time()
    g = RecordingGame.__new__(RecordingGame)
    g._events = []
    Game.__init__(g, seats[0], seats[1], seed=gid, db=_DB)
    agents = [make_agent(pilot, gid * 7 + 1), make_agent(pilot, gid * 7 + 2)]
    while not g.over:
        g.step(agents[g.current_player].act(g))
    score = 0.5 if g.winner == "draw" else float(g.winner == seat)
    seen = sorted(g.cards[u].cid for u, c in g.cards.items()
                  if c.owner == seat and c.zone != "deck" and c.cid in set(var.main))
    return {"id": gid, "pilot": pilot, "base": base_name, "opp": opp_name, "seat": seat,
            "went_first": g.first_player == seat, "score": score, "turns": g.turn_no,
            "end": g.end_reason, "legends": var.legends,
            "main": sorted(Counter(var.main).items()), "swaps": swaps, "seen": seen,
            "events": g._events, "secs": round(time.time() - t, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decks", nargs="+", required=True)
    ap.add_argument("--pilot", default="ismcts:50")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--max-swaps", type=int, default=8)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    decks = load_decks(a.decks)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["pilot"] == a.pilot:
                    done.add(r["id"])
    todo = [(i, a.pilot, a.max_swaps) for i in range(a.games) if i not in done]
    print(f"{a.games} games requested, {len(done)} already done, {len(todo)} to play", flush=True)
    t0 = time.time()
    with Pool(a.procs, initializer=_init, initargs=(decks,)) as pool, open(out, "a") as f:
        for i, rec in enumerate(pool.imap_unordered(play, todo), 1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % max(1, len(todo) // 40) == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} games, {el:.0f}s elapsed, ~{el / i * (len(todo) - i):.0f}s left", flush=True)


if __name__ == "__main__":
    main()
