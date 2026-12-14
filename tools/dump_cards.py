"""M4 step 3 reference: dump every CardDef field, one JSON line per card.

    python tools/dump_cards.py <engine_dir> > cards_py.txt
    cprust dump-cards <engine_dir>/data/cards.json > cards_rs.txt   # must be identical

Sets are written sorted so the order doesn't depend on Python's string hashing.
"""
import json
import sys

sys.path.insert(0, sys.argv[1])
from cpbot.cards import default_db  # noqa: E402

for c in default_db().cards:
    print(json.dumps([c.idx, c.id, c.slug, c.title, c.name, c.subtitle, sorted(c.names), c.type,
                      c.color, c.cost, c.power, c.ram_cost, c.ram_provided, c.sell, sorted(c.tags),
                      sorted(c.keywords), sorted(c.triggers), c.has_spend, c.text, c.legal,
                      [list(r) for r in c.rulings]], ensure_ascii=False, separators=(",", ":")))
