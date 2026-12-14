"""Card roles from card text, and what each Legend wants.

Used by build.py to generate candidate decks. These are priors for *proposing* decks.
Games decide which decks are good; nothing here is treated as proof.

- roles(card): set of role tags read from the card's text and stats
- legend_likes(legend, card): True if the card fits that Legend's engine
  (one hand-written rule per Legend, from the Legend's text)
"""
from __future__ import annotations

import re

R_REMOVAL = re.compile(
    r"defeat a rival|defeat a spent|defeat a unit with|defeat all other|bottom-deck a rival|"
    r"bottom-deck all rival|bottom-deck a spent rival|defeat the opposing|loses power equal|"
    r"give a rival unit -|give all rival units -|each player defeats|you may defeat a gear|"
    r"defeat a rival gear|defeat a rival unit")
R_LOCK = re.compile(r"spend a rival|spend all rival|can't attack until|can't ready|must attack next turn|"
                    r"can't attack the turn|rival units can't steal|rival legends can't steal|steals 1 fewer")
R_DRAW = re.compile(r"\bdraw \d|add (?:it|them|1|a|an|another|1 braindance)[^.]*to your hand|search the top|"
                    r"reveal the top|add a (?:unit|program|gear) from among")
R_GIG = re.compile(r"(?:increase|decrease|adjust|swap|set) (?:a|it|one|this|a player's|a friendly|a rival)?\s*gig|"
                   r"swap a friendly gig|value-pair|min gig|max gig")
R_RECUR = re.compile(r"from your trash")
R_ECON = re.compile(r"ready \d eddie|ready 1 eddie|ready 2 eddies|for -\d|-1 €\$")


def roles(c) -> set[str]:
    t = (c.text or "").lower()
    r = set()
    if R_REMOVAL.search(t):
        r.add("removal")
    if R_LOCK.search(t):
        r.add("lock")
    if R_DRAW.search(t):
        r.add("draw")
    if R_GIG.search(t):
        r.add("gig")
    if R_RECUR.search(t):
        r.add("recursion")
    if R_ECON.search(t):
        r.add("econ")
    if "blocker" in c.keywords:
        r.add("blocker")
    if "adrenaline" in c.keywords or "can attack the turn it's played" in t or "this unit has {adrenaline}" in t:
        r.add("haste")
    if c.type == "unit" and (c.power or 0) >= 8:
        r.add("big")
    if (c.cost or 0) <= 2:
        r.add("cheap")
    return r


def _t(c):
    return (c.text or "").lower()


def _gear(c, max_cost=99):
    return c.type == "gear" and (c.cost or 0) <= max_cost


# One rule per Legend slug-ish key (matched against the Legend's title, lower case).
LEGEND_RULES = {
    "yorinobu arasaka - embracing destruction": lambda c: c.type == "unit" and "ARASAKA" in c.tags,
    "dexter deshawn - off the grid": lambda c: c.type == "unit" and (c.power or 0) >= 6,
    "johnny silverhand - rocking renegade": lambda c: c.type == "unit" and ("ROCKER" in c.tags or (c.power or 0) >= 8),
    "v - streetkid": lambda c: c.type == "program" and "BRAINDANCE" in c.tags,
    "royce - psycho on the edge": lambda c: _gear(c),
    "adam smasher - ender of legends": lambda c: "removal" in roles(c) or "big" in roles(c),
    "saburo arasaka - stubborn patriarch": lambda c: c.type == "unit" and "ARASAKA" in c.tags,
    "padre - man of the cross": lambda c: "lock" in roles(c) or "spent" in _t(c),
    "goro takemura - vengeful bodyguard": lambda c: (c.type == "unit" and (c.cost or 0) <= 4) or "value-pair" in _t(c),
    "hanako arasaka - daughter of the emperor": lambda c: "value-pair" in _t(c) or "swap" in _t(c),
    "panam palmer - nomad cavalry": lambda c: _gear(c),
    "goro takemura - hands unclean": lambda c: "blocker" in c.keywords,
    "jackie welles - mama's favorite": lambda c: c.type == "unit" and (c.power or 0) >= 6,
    "judy álvarez - braindance maestro": lambda c: c.type == "program" and ("BRAINDANCE" in c.tags or True),
    "wakako okada - peace and harmony": lambda c: "removal" in roles(c) or "draw" in roles(c),
    "lucyna kushinada - fresh beginnings": lambda c: "min gig" in _t(c) or "decrease" in _t(c),
    "jackie welles - pour one out for me": lambda c: (c.color == "blue" and c.type in ("unit", "gear")) or "min gig" in _t(c),
    "alt cunningham - soulkiller architect": lambda c: c.type == "program" or "min gig" in _t(c),
    "evelyn parker - beautiful enigma": lambda c: c.type == "unit" and ("CORPO" in c.tags or "GANGER" in c.tags),
    "sasha yakovleva - won't let you down": lambda c: (c.cost or 0) >= 5,
    "v - corporate exile": lambda c: "draw" in roles(c),
    "viktor vektor - sit down and relax": lambda c: _gear(c, 2),
    "dum dum - maelstrom triggerman": lambda c: _gear(c),
    "kerry eurodyne - axe, attitude, audience": lambda c: "gig" in roles(c),
    "muamar reyes - el capitán": lambda c: "gig" in roles(c) or (c.type == "unit" and (c.power or 0) >= 6),
    "river ward - detective on the hunt": lambda c: _gear(c, 2) or "equipped" in _t(c),
    "rogue amendiares - preem solo": lambda c: c.type == "unit" and (c.power or 0) >= 6,
}


def legend_likes(legend, card) -> bool:
    rule = LEGEND_RULES.get(legend.title.lower())
    return bool(rule and rule(card))


# How each Legend shifts the deck's makeup (units / gear / programs), from its text.
# Added on top of a 15 / 10 / 15 base by build.py's "engine" style.
LEGEND_TYPE_BIAS = {
    "viktor vektor - sit down and relax": {"gear": 5, "program": -3, "unit": -2},
    "river ward - detective on the hunt": {"gear": 4, "program": -2, "unit": -2},
    "royce - psycho on the edge": {"gear": 3, "program": -2, "unit": -1},
    "panam palmer - nomad cavalry": {"gear": 4, "program": -2, "unit": -2},
    "dum dum - maelstrom triggerman": {"gear": 3, "program": -2, "unit": -1},
    "alt cunningham - soulkiller architect": {"program": 5, "gear": -3, "unit": -2},
    "judy álvarez - braindance maestro": {"program": 5, "gear": -3, "unit": -2},
    "v - streetkid": {"program": 3, "gear": -2, "unit": -1},
    "wakako okada - peace and harmony": {"program": 2, "gear": -2},
    "jackie welles - pour one out for me": {"unit": 2, "gear": 1, "program": -3},
    "yorinobu arasaka - embracing destruction": {"unit": 3, "program": -3},
    "saburo arasaka - stubborn patriarch": {"unit": 3, "program": -3},
    "goro takemura - vengeful bodyguard": {"unit": 3, "program": -3},
    "evelyn parker - beautiful enigma": {"unit": 3, "program": -3},
    "johnny silverhand - rocking renegade": {"unit": 2, "program": -2},
    "dexter deshawn - off the grid": {"unit": 2, "program": -2},
    "jackie welles - mama's favorite": {"unit": 2, "program": -2},
    "rogue amendiares - preem solo": {"unit": 2, "program": -2},
    "hanako arasaka - daughter of the emperor": {"program": 2, "gear": -2},
    "padre - man of the cross": {"program": 2, "gear": -2},
    "lucyna kushinada - fresh beginnings": {"program": 2, "gear": -2},
}


def engine_counts(trio, size=40):
    """Unit / gear / program counts for a deck built around these Legends' engines."""
    c = {"unit": 15, "gear": 10, "program": 15}
    for l in trio:
        for t, d in LEGEND_TYPE_BIAS.get(l.title.lower(), {}).items():
            c[t] += d
    for t in c:
        c[t] = max(c[t], 4)
    # scale back to `size`
    total = sum(c.values())
    scaled = {t: round(v * size / total) for t, v in c.items()}
    diff = size - sum(scaled.values())
    scaled["unit"] += diff
    return scaled
