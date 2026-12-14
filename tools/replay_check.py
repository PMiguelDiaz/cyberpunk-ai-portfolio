"""Exact-replay check: does an engine play exactly the same games as a reference engine?

    python tools/replay_check.py record <engine_dir> <out.json> [--games 30] [--pilot ismcts:20]
    python tools/replay_check.py diff ref.json new.json

`record` plays seeded games over the decks in decks/ and stores, per game, every
(player, decision kind, option) in order plus a fingerprint of the final state.
Search agents clone and replay the game thousands of times per move, so any change
in rules, random-number use or option ordering shows up as a different game.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def record(engine, out, games=30, pilot="ismcts:20"):
    sys.path.insert(0, engine)
    sys.path.insert(0, str(HERE / "harness"))
    import os
    os.environ["CPBOT_ENGINE"] = engine
    from gauntlet import load_decks, make_agent  # noqa: E402
    from cpbot import Game, default_db  # noqa: E402
    db = default_db()
    decks = load_decks([str(HERE / "decks")])
    names = sorted(decks)
    res = []
    t0 = time.time()
    for i in range(games):
        a, b = names[i % len(names)], names[(i * 3 + 1) % len(names)]
        g = Game(decks[a], decks[b], seed=1000 + i, db=db)
        ag = [make_agent(pilot, 7 * i + 1), make_agent(pilot, 7 * i + 2)]
        while not g.over:
            g.step(ag[g.current_player].act(g))
        final = repr((g.winner, g.end_reason, g.turn_no,
                      [(p.hand, p.field, p.trash, p.deck, p.gigs) for p in g.players],
                      sorted((c.uid, c.zone, c.spent, c.face_up) for c in g.cards.values())))
        res.append({"game": i, "decks": [a, b], "history": repr(g.history),
                    "final": hashlib.sha256(final.encode()).hexdigest()})
    dt = time.time() - t0
    Path(out).write_text(json.dumps({"engine": engine, "pilot": pilot, "secs": dt, "games": res}))
    print(f"{games} games in {dt:.1f}s ({dt / games:.2f}s/game)")


def diff(ref, new):
    A, B = json.loads(Path(ref).read_text()), json.loads(Path(new).read_text())
    bad = [x["game"] for x, y in zip(A["games"], B["games"])
           if x["history"] != y["history"] or x["final"] != y["final"]]
    print(f"ref {A['secs']:.1f}s, new {B['secs']:.1f}s → speedup {A['secs'] / B['secs']:.2f}x")
    if bad or len(A["games"]) != len(B["games"]):
        print(f"MISMATCH in games {bad}")
        sys.exit(1)
    print(f"IDENTICAL: all {len(A['games'])} games match move for move")


if __name__ == "__main__":
    if sys.argv[1] == "record":
        kw = {}
        args = sys.argv[4:]
        for k, v in zip(args[::2], args[1::2]):
            kw[k.lstrip("-")] = int(v) if k == "--games" else v
        record(sys.argv[2], sys.argv[3], **kw)
    else:
        diff(sys.argv[2], sys.argv[3])
