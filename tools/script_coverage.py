"""Which card scripts did recorded games actually exercise?

    python tools/script_coverage.py <engine_dir> <games.jsonl> [more.jsonl ...]

Replays the recorded games in Python with counters on: triggered effects created
(by source card), statics that changed something (by card), abilities activated,
Programs played, and lasting effects created (by kind). Prints every scripted card
with its count, zeros first, so gaps in a Rust-vs-Python replay test are visible.
"""
import collections
import json
import sys

sys.path.insert(0, sys.argv[1])
from cpbot import effects as fx  # noqa: E402
from cpbot.cards import default_db  # noqa: E402
from cpbot.deck import Deck  # noqa: E402
from cpbot.engine import Game  # noqa: E402

fx.load_scripts()
db = default_db()
hits = collections.Counter()
lasting_kinds = collections.Counter()

# statics: count calls whose result differs from the neutral answer
for key, fns in fx.STATICS.items():
    kind, slug = key
    for i, fn in enumerate(fns):
        def wrap(fn=fn, kind=kind, slug=slug):
            def w(g, *a):
                r = fn(g, *a)
                neutral = a[-1] if kind in ("cost", "self_cost") else (0 if kind == "power" else False)
                if r != neutral and r:
                    hits[slug] += 1
                return r
            return w
        fns[i] = wrap()

orig_trigger = Game.trigger


def trig(self, me, steps, **ctx):
    hits[self.slug(me)] += 1
    return orig_trigger(self, me, steps, **ctx)


Game.trigger = trig
orig_add = Game.add_lasting


def add_l(self, L):
    lasting_kinds[L["kind"]] += 1
    return orig_add(self, L)


Game.add_lasting = add_l

for path in sys.argv[2:]:
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        g = Game(Deck(**r["deck0"]), Deck(**r["deck1"]), seed=r["seed"], db=db, registry=fx.REGISTRY)
        for s in r["steps"]:
            o = g.decision.options[s["pick"]]
            if isinstance(o, tuple) and o and o[0] == "activate":
                hits[g.slug(o[1])] += 1
            if isinstance(o, tuple) and o and o[0] in ("play", "quick") and db[o[1]].type == "program":
                hits[db[o[1]].slug] += 1
            g.step(o)

vanilla = {"mantis-blades", "mandibular-upgrade", "deadman-transmitter", "goro-takemura-hands-unclean",
           "v-corporate-exile", "rebecca-having-a-moment", "jackie-welles-mama-s-favorite", "animals-wrecker",
           "emergency-atlus", "psycho-squad", "riding-nomad", "rockn-rockerboy", "secondhand-bombus"}
cards = sorted(s for s in fx.SCRIPTED if s not in vanilla)
zero = [s for s in cards if not hits[s]]
print(f"{len(cards)} cards with scripted effects; {len(cards) - len(zero)} exercised, {len(zero)} not:")
for s in zero:
    print("   0", s)
print("lowest exercised:", sorted(((hits[s], s) for s in cards if hits[s]))[:12])
print("lasting kinds:", dict(lasting_kinds))
