"""M4 reference recorder for the Rust port (steps 4-5).

    python tools/vanilla_record.py <engine_dir> <out.jsonl> [--games 200] [--seed0 1]
                                   [--random-decks 1] [--scripts 1] [--pilot ismcts:20]

Without --scripts: core rules only (empty script registry, card text ignored).
With --scripts 1: all card scripts loaded, exactly like a real game.
With --pilot ismcts:N[:d=..,c=..,v=hand]: both seats are the ISMCTS search agent, seeded
like the gauntlet (seed*7+1, seed*7+2); the Rust replayer runs its own search and must
pick the same option at every decision. Implies --scripts 1.

--random-decks 1 uses a fresh random legal deck pair per game (whole card pool)
instead of the lists in decks/ and decks-extra/.

Plays seeded games with the Python engine and NO card scripts loaded, so only the
core rules run (card text is ignored; the hard-coded engine cards still apply).
Pilots pick at random with their own seeded RNG. Three styles rotate by game
(uniform; passive: mostly pass / end / no; aggressive: mostly attack; builder: sells
every turn and plays its most expensive card) so play reaches odd corners (deck-outs,
overtime, blocks, Legends paying, 9-cost Units).

One JSON line per game:
  {"game", "seed", "decks": [name0, name1], "deck0": {"legends", "main"}, "deck1": ...,
   "steps": [{"p", "kind", "opts", "pick", "state"}...], "end": {"winner", "reason", "state"}}
`state` is a canonical snapshot (see snapshot()); the Rust replayer builds the same
string and compares it at every decision.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def snapshot(g):
    pl = []
    for p in g.players:
        pl.append([p.deck, p.hand, p.field, p.legends, p.eddies, p.trash, p.removed,
                   p.fixer, [list(x) for x in p.gigs], p.sold, p.called, p.mulliganed, p.known_legends])
    cards = [[c.zone, c.spent, c.face_up, c.lag, c.entered_turn, c.solo_turn, c.gears,
              c.host, [list(m) for m in c.mods]] for c in g.cards.values()]
    return json.dumps([g.turn_no, g.turn_player, g.first_player, g.empty_streak, g.overtime,
                       pl, cards, sorted(str(k) for k in g.turn_flags), g.lasting], separators=(",", ":"))


PASSIVE = (("pass",), ("end",), ("none",), False)


def pick_option(rng, style, opts, db=None):
    if style == 3:
        sells = [o for o in opts if isinstance(o, tuple) and o and o[0] == "sell"]
        if sells and rng.random() < 0.9:
            return rng.choice(sells)
        plays = [o for o in opts if isinstance(o, tuple) and o and o[0] == "play"]
        if plays and rng.random() < 0.8:
            return max(plays, key=lambda o: (db[o[1]].cost or 0, o[1]))
    if style == 1:
        quiet = [o for o in opts if o in PASSIVE]
        if quiet and rng.random() < 0.8:
            return quiet[0]
    elif style == 2:
        atk = [o for o in opts if isinstance(o, tuple) and o and o[0] == "attack"]
        if atk and rng.random() < 0.8:
            return rng.choice(atk)
    return rng.choice(opts)


def make_search(spec, seed):
    """gauntlet.make_agent for ismcts specs."""
    from cpbot.search import ISMCTSAgent
    name, *args = spec.split(":")
    assert name == "ismcts", spec
    kw = {}
    for tok in ",".join(args).split(","):
        if not tok:
            continue
        if "=" not in tok:
            kw["iterations"] = int(tok)
            continue
        k, v = tok.split("=")
        key = {"it": "iterations", "d": "rollout_depth", "c": "c", "v": "value_fn"}[k]
        kw[key] = v if key == "value_fn" else (float(v) if key == "c" else int(v))
    return ISMCTSAgent(seed=seed, **kw)


def main():
    engine, out = sys.argv[1], sys.argv[2]
    kw = dict(zip(sys.argv[3::2], sys.argv[4::2]))
    games, seed0 = int(kw.get("--games", 200)), int(kw.get("--seed0", 1))
    rnd_decks = kw.get("--random-decks") == "1"
    scripts = kw.get("--scripts") == "1"
    pilot = kw.get("--pilot")
    if pilot:
        scripts = True
    sys.path.insert(0, engine)
    from cpbot import effects as fx
    from cpbot.cards import default_db
    from cpbot.deck import random_deck
    from cpbot.decklist import parse_file
    from cpbot.engine import Game
    if scripts:
        fx.load_scripts()
    else:
        assert not fx.TRIGGERS and not fx.STATICS and not fx.ABILITIES, "scripts got loaded"
    db = default_db()
    decks = {}
    for d in ("decks", "decks-extra"):
        for f in sorted((HERE / d).glob("*.txt")):
            dl = parse_file(str(f))
            assert not dl.errors(), (f, dl.errors())
            decks[f.stem] = dl.deck
    names = sorted(decks)
    with open(out, "w", encoding="utf-8") as fo:
        for i in range(games):
            seed = seed0 + i
            if rnd_decks:
                drng = random.Random(seed * 13 + 5)
                a, b = f"random-{seed}-0", f"random-{seed}-1"
                decks = {a: random_deck(drng, db), b: random_deck(drng, db)}
            else:
                a, b = names[i % len(names)], names[(i * 5 + 2) % len(names)]
            g = Game(decks[a], decks[b], seed=seed, db=db, registry=fx.REGISTRY)
            ag = [random.Random(seed * 7 + 1), random.Random(seed * 7 + 2)]
            if pilot:
                ag = [make_search(pilot, seed * 7 + 1), make_search(pilot, seed * 7 + 2)]
            steps = []
            while not g.over:
                d = g.decision
                if pilot:
                    pick = ag[d.player].act(g)
                else:
                    pick = pick_option(ag[d.player], i % 4, d.options, db)
                steps.append({"p": d.player, "kind": d.kind, "opts": d.options,
                              "pick": d.options.index(pick), "state": snapshot(g)})
                g.step(pick)
            g.check_invariants()
            rec = {"game": i, "seed": seed, "style": i % 4, "pilot": pilot, "scripts": scripts, "decks": [a, b],
                   "deck0": {"legends": decks[a].legends, "main": decks[a].main},
                   "deck1": {"legends": decks[b].legends, "main": decks[b].main},
                   "steps": steps,
                   "end": {"winner": g.winner, "reason": g.end_reason, "state": snapshot(g)}}
            fo.write(json.dumps(rec, separators=(",", ":")) + "\n")
    print(f"recorded {games} games -> {out}")


if __name__ == "__main__":
    main()
