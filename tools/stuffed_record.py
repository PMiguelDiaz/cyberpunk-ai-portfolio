"""Rust-port test helper: record fully scripted games on random decks with
rarely-exercised scripted cards stuffed in (6 cards x 3 copies per deck), so every
card script gets played. Deck legality is ignored on purpose.

    python tools/stuffed_record.py <engine_dir> <out.jsonl> <games> <seed0>

Writes the same format as vanilla_record.py --scripts 1 (replay with `cprust replay`).
Run from the cpai folder.
"""
import random, sys, runpy
sys.path.insert(0, sys.argv[1])
import cpbot.deck as D
from cpbot.cards import default_db
db = default_db()
weak = """adam-smasher-metal-over-meat don-t-fear-the-reaper judy-a-lvarez-nothing-to-doubt kiroshi-optics
adrenaline-converter alt-cunningham-mother-of-daemons the-relic-experimental-biochip adam-smasher-ender-of-legends
yorinobu-arasaka-steel-dragon placide-voodoo-sentinel minotaur screw-lovelorn-fool gorilla-arms towerfall
overwatch-panam-s-gift maelstrom-goons gunpoint-diplomacy cyberpsychosis appetite-for-destruction safety-override
the-heist three-mouths-one-desire lizzy-wizzy-delicate-weapon viktor-vektor-you-might-feel-a-little-pinch
wraith-marauders v-roamer-of-the-badlands rogue-amendiares-queen-of-the-afterlife sandayu-oda-hanako-s-guardian
maman-brigitte-spirit-of-death sketchy-ripper t-bug-amateur-philosopher misty-olszewski-mender-of-broken-spirits
meredith-stout-stone-cold-corpo valentino-guerrera mt0d12-flathead jacked-in-voodoo-boy johnny-silverhand-never-stop-fighting
el-sombrero-n-la-venganza-lenta caliber-totentanz-s-top-dog chrome-fang westbrook-netrunner nocturne-op55-n1
shattered-memories peace-offering fool-on-the-hill live-with-the-aftermath we-gotta-live-together pyramid-song
satori-sword-of-saburo sandevistan tetratronic-rippler zetatech-faceplate dying-night-v-s-pistol riot-shield
arasaka-emergency-radioport netwatch-netdriver zetatech-berserk viktor-vektor-drop-your-illusions""".split()
weak_main = [db.by_slug[s].idx for s in weak if db.by_slug[s].type != "legend"]
orig = D.random_deck
def rd(rng, db, size=None, legends=None):
    d = orig(rng, db, size, legends)
    picks = rng.sample(weak_main, 6)
    d.main[:18] = [c for c in picks for _ in range(3)]
    return d
D.random_deck = rd
sys.argv = ["x", sys.argv[1], sys.argv[2], "--games", sys.argv[3], "--seed0", sys.argv[4], "--random-decks", "1", "--scripts", "1"]
runpy.run_path("tools/vanilla_record.py", run_name="__main__")
