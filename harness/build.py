"""M3 deckbuilder: give it 3 Legends (or a color pattern), get back tested decks.

    # one Legend trio (short names are fine)
    python harness/build.py --legends "viktor vektor - sit" "river ward" "adam smasher - ender" --procs 14

    # a color pattern: every legal trio with those colors (R=red, G=green, B=blue, Y=yellow)
    python harness/build.py --colors RYB --procs 14

    # only print the plan and time estimate
    python harness/build.py --colors YYR --plan

How it works
1. Candidates. For each trio it generates varied legal decks: a style (aggro / gear /
   midrange / control) sets how many units, gear and programs; cards are drawn with
   weights from their roles (removal, draw, ...), whether they fit the Legends' engines
   (harness/cardroles.py), and whether they appear in a human meta list. Human lists
   with the same Legends are added as references.
2. Successive halving against the meta gauntlet (decks/ folder, one-pilot setting):
   every candidate plays a few games, the best third continues with more games, and
   so on. Big differences show up fast, so weak decks are dropped cheaply.
3. Deep check: the finalists are re-tested with a stronger pilot on both sides
   (default ismcts:150), because some decks only shine with better play.
4. Output in results/build-<name>/: report.md (rankings with 95% intervals, matchups),
   best.txt (the winning list) and every candidate list in candidates/.

Everything is seeded and resumable: stop with Ctrl+C and run the same command again.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gauntlet import ENGINE, RUST, load_decks, pair_jobs, read_results, run_jobs, wilson  # noqa: E402,F401
from cardroles import engine_counts, legend_likes, roles  # noqa: E402

from cpbot import default_db  # noqa: E402
from cpbot.deck import Deck, eligible_main_cards, validate, MAX_COPIES  # noqa: E402

COLOR_LETTER = {"R": "red", "G": "green", "B": "blue", "Y": "yellow"}

# Sellable cards (Sell Tag) as a share of the main deck. Human meta lists run 60–66%,
# the Arasaka precon 50%; Paulo's rule of thumb is 50–60%. Decks outside this band are
# regenerated (new decks) or rejected (evolution children).
SELL_MIN, SELL_MAX = 0.50, 0.68


def sell_ok(deck, db):
    share = sum(db.cards[i].sell for i in deck.main) / len(deck.main)
    return SELL_MIN <= share <= SELL_MAX

# type counts for a 40-card deck, per style
STYLES = {
    "aggro":    {"unit": 18, "gear": 8,  "program": 14},
    "gear":     {"unit": 16, "gear": 16, "program": 8},
    "midrange": {"unit": 15, "gear": 10, "program": 15},
    "control":  {"unit": 11, "gear": 4,  "program": 25},
}


# order in which candidates get a style; "engine" = deck makeup set by the Legends
STYLE_CYCLE = ["engine", "gear", "engine", "midrange", "engine", "aggro", "engine", "control"]


# ------------------------------------------------------------------ legends

def find_legend(db, query):
    q = query.lower().replace(":", " -").strip()
    legs = [c for c in db.legends() if c.legal]
    exact = [c for c in legs if c.title.lower() == q]
    if exact:
        return exact[0]
    hits = [c for c in legs if q in c.title.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        sys.exit(f"No Legend matches '{query}'. Legends: " + "; ".join(sorted(c.title for c in legs)))
    sys.exit(f"'{query}' matches several Legends: " + "; ".join(c.title for c in hits) + ". Be more specific.")


def trios_for_colors(db, pattern):
    pattern = pattern.upper()
    if len(pattern) != 3 or any(ch not in COLOR_LETTER for ch in pattern):
        sys.exit("--colors needs 3 letters from R, G, B, Y, e.g. RYB or YYR")
    need = Counter(COLOR_LETTER[ch] for ch in pattern)
    legs = [c for c in db.legends() if c.legal]
    out = []
    for trio in itertools.combinations(legs, 3):
        if Counter(c.color for c in trio) != need:
            continue
        names = [c.names for c in trio]
        if names[0] & names[1] or names[0] & names[2] or names[1] & names[2]:
            continue
        out.append(sorted(trio, key=lambda c: c.title))
    return out


def trios_for_core(db, queries):
    """Every legal trio containing the two given Legends (any legal third Legend)."""
    a, b = (find_legend(db, q) for q in queries)
    if a.names & b.names:
        sys.exit("Those two Legends share a name, which the rules don't allow.")
    out = []
    for c in db.legends():
        if not c.legal or c.idx in (a.idx, b.idx) or c.names & a.names or c.names & b.names:
            continue
        out.append(sorted([a, b, c], key=lambda x: x.title))
    return out


def _slug(s):
    s = re.sub(r"['’]", "", s.lower())  # Mama's -> mamas, so initials read "mf"
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


_SHARED_NAMES = None


def short(c):
    """Short Legend tag for deck names. Legends that share a name with another version
    (V, Jackie Welles, Goro Takemura) get the version's initials, e.g. jackie-welles-mf,
    so two different trios never get the same name (M8 screen bug, 2026-11-23)."""
    global _SHARED_NAMES
    if _SHARED_NAMES is None:
        seen = Counter(_slug(l.title.split(" - ")[0]) for l in default_db().legends())
        _SHARED_NAMES = {n for n, k in seen.items() if k > 1}
    base, _, version = c.title.partition(" - ")
    t = _slug(base)[:14]
    if t in _SHARED_NAMES and version:
        t += "-" + "".join(w[0] for w in _slug(version).split("-") if w)
    return t


def trio_name(trio):
    return "+".join(short(c) for c in trio)


# ------------------------------------------------------------------ candidates

def card_weight(c, trio, meta_cards, style):
    r = roles(c)
    w = 1.0
    w += 0.5 * len(r & {"removal", "draw", "lock"})
    if "blocker" in r:
        w += 0.3
    if c.type == "unit" and c.power is not None and c.cost is not None:
        w += max(-1.0, min(1.0, 0.15 * (c.power - c.cost)))
    w += 1.5 * sum(legend_likes(l, c) for l in trio)
    if c.idx in meta_cards:
        w += 1.0
    cost = c.cost or 0
    if style == "aggro":
        w *= 1.5 if cost <= 3 else (0.6 if cost >= 6 else 1.0)
        if "haste" in r:
            w *= 1.3
    elif style == "control":
        if r & {"removal", "lock", "draw"}:
            w *= 1.6
        if c.type == "unit" and cost <= 2 and not (r & {"blocker", "draw"}):
            w *= 0.6
    elif style == "gear":
        if c.type == "gear" or legend_likes(trio[0], c):
            w *= 1.2
    return max(w, 0.05)


def make_candidate(trio, db, rng, style, meta_cards, temperature=1.0):
    """Like _make_candidate, but retries until the deck's sellable share is in band
    (gives up after 50 tries and keeps the closest one)."""
    best, best_gap = None, 9.0
    for _ in range(50):
        d = _make_candidate(trio, db, rng, style, meta_cards, temperature)
        share = sum(db.cards[i].sell for i in d.main) / len(d.main)
        gap = max(0.0, SELL_MIN - share, share - SELL_MAX)
        if gap == 0:
            return d
        if gap < best_gap:
            best, best_gap = d, gap
    return repair_sell(best, trio, db, rng, meta_cards, style)


def repair_sell(deck, trio, db, rng, meta_cards, style):
    """Swap single copies (same card type where possible) until the sellable share is in band."""
    pool = [c for c in eligible_main_cards(trio, db) if c.legal]
    wt = {c.idx: card_weight(c, trio, meta_cards, style) for c in pool}
    main = list(deck.main)
    for _ in range(40):
        share = sum(db.cards[i].sell for i in main) / len(main)
        if SELL_MIN <= share <= SELL_MAX:
            break
        want_sell = share < SELL_MIN
        outs = [i for i in set(main) if db.cards[i].sell != want_sell]
        o = min(outs, key=lambda i: wt.get(i, 0.1))
        counts = Counter(main)
        ins = [c.idx for c in pool if c.sell == want_sell and counts[c.idx] < MAX_COPIES]
        same = [i for i in ins if db.cards[i].type == db.cards[o].type]
        ins = same or ins
        if not ins:
            break
        main.remove(o)
        main.append(rng.choices(ins, [wt[i] for i in ins])[0])
    d = Deck(list(deck.legends), main)
    return d if not validate(d, db) else deck


def _make_candidate(trio, db, rng, style, meta_cards, temperature=1.0):
    pool = [c for c in eligible_main_cards(trio, db) if c.legal]
    by_type = {t: [c for c in pool if c.type == t] for t in ("unit", "gear", "program")}
    want = engine_counts(trio) if style == "engine" else dict(STYLES[style])
    # a type with too few distinct cards hands its slots to the others
    for t in ("gear", "program", "unit"):
        cap = len(by_type[t]) * MAX_COPIES
        if want[t] > cap:
            spill = want[t] - cap
            want[t] = cap
            others = [o for o in want if o != t]
            for i in range(spill):
                want[others[i % len(others)]] += 1
    main = []
    for t, n in want.items():
        cards = list(by_type[t])
        weights = [card_weight(c, trio, meta_cards, style) ** (1 / temperature) for c in cards]
        left = n
        while left > 0 and cards:
            c = rng.choices(cards, weights)[0]
            i = cards.index(c)
            cards.pop(i)
            weights.pop(i)
            k = 3 if rng.random() < 0.65 else 2
            k = min(k, left, MAX_COPIES)
            main += [c.idx] * k
            left -= k
    # top up to 40 if a type ran out of distinct cards: extra copies first, then any card
    target = sum(want.values())
    while len(main) < target:
        counts = Counter(main)
        more = [c for c in pool if 0 < counts[c.idx] < MAX_COPIES] or [c for c in pool if counts[c.idx] < MAX_COPIES]
        if not more:
            break
        w = [card_weight(c, trio, meta_cards, style) for c in more]
        main.append(rng.choices(more, w)[0].idx)
    d = Deck([c.idx for c in trio], main)
    errs = validate(d, db)
    if errs:
        raise RuntimeError(f"generated an illegal deck: {errs}")
    return d


def improve(base, trio, db, rng, meta_cards, n_swaps):
    """Variant of an existing list: swap out cards with low weight for cards with high
    weight, one copy at a time. Weights are the same priors used for new candidates."""
    pool = [c for c in eligible_main_cards(trio, db) if c.legal]
    wt = {c.idx: card_weight(c, trio, meta_cards, "midrange") for c in pool}
    main = list(base.main)
    swaps = []
    for _ in range(n_swaps):
        counts = Counter(main)
        outs = list(counts)
        o = rng.choices(outs, [1 / wt.get(i, 0.5) ** 2 for i in outs])[0]
        ins = [c.idx for c in pool if counts[c.idx] < MAX_COPIES and c.idx != o]
        i = rng.choices(ins, [wt[x] ** 2 for x in ins])[0]
        main.remove(o)
        main.append(i)
        swaps.append((o, i))
    d = Deck(list(base.legends), main)
    errs = validate(d, db)
    if errs:
        raise RuntimeError(f"variant not legal: {errs}")
    return d, swaps


# ------------------------------------------------------------------ evolution

def _weights(trio, db, meta_cards):
    pool = [c for c in eligible_main_cards(trio, db) if c.legal]
    return {c.idx: card_weight(c, trio, meta_cards, "engine") for c in pool}


def _fix_size(main, size, wt, rng):
    """Trim low-weight copies or add high-weight cards until the deck has `size` cards."""
    while len(main) > size:
        counts = Counter(main)
        outs = list(counts)
        o = rng.choices(outs, [1 / wt.get(i, 0.5) ** 2 for i in outs])[0]
        main.remove(o)
    while len(main) < size:
        counts = Counter(main)
        ins = [i for i in wt if counts[i] < MAX_COPIES]
        main.append(rng.choices(ins, [wt[i] ** 2 for i in ins])[0])
    return main


def mutate(parent, trio, db, rng, wt):
    """One change to a deck, big enough to measure:
    - package swap: take out 2–6 copies (low prior weight more likely), put in 2–6 copies of
      other cards (high prior weight more likely), favouring cards already in the deck 1–2 times
    - type shift: move 3 copies from one card type to another
    Returns (deck, description)."""
    main = list(parent.main)
    by_type = lambda t: [i for i in main if db.cards[i].type == t]  # noqa: E731
    if rng.random() < 0.75:
        k = rng.choice([2, 3, 4, 6])
        removed = []
        for _ in range(k):
            counts = Counter(main)
            outs = list(counts)
            o = rng.choices(outs, [1 / wt.get(i, 0.5) ** 2 for i in outs])[0]
            main.remove(o)
            removed.append(o)
        added = []
        for _ in range(k):
            counts = Counter(main)
            ins = [i for i in wt if counts[i] < MAX_COPIES and i not in removed]
            boost = [2.0 if 0 < counts[i] < MAX_COPIES else 1.0 for i in ins]
            i = rng.choices(ins, [wt[x] ** 2 * b for x, b in zip(ins, boost)])[0]
            main.append(i)
            added.append(i)
        desc = ("swap " + ", ".join(f"-{db.cards[i].title}" for i in removed) + " | "
                + ", ".join(f"+{db.cards[i].title}" for i in added))
    else:
        types = [t for t in ("unit", "gear", "program") if len(by_type(t)) >= 3]
        src = rng.choice(types)
        dst = rng.choice([t for t in ("unit", "gear", "program") if t != src])
        dst_pool = [i for i in wt if db.cards[i].type == dst]
        moved = []
        for _ in range(3):
            outs = by_type(src)
            if not outs or not dst_pool:
                break
            o = rng.choices(outs, [1 / wt.get(i, 0.5) ** 2 for i in outs])[0]
            counts = Counter(main)
            ins = [i for i in dst_pool if counts[i] < MAX_COPIES]
            if not ins:
                break
            i = rng.choices(ins, [wt[x] ** 2 for x in ins])[0]
            main.remove(o)
            main.append(i)
            moved.append((o, i))
        if not moved:
            return None, "shift moved nothing"
        desc = f"shift 3 {src}→{dst}: " + ", ".join(f"-{db.cards[o].title} +{db.cards[i].title}" for o, i in moved)
    d = Deck(list(parent.legends), main)
    if validate(d, db):
        return None, "illegal"
    if not sell_ok(d, db):
        return None, "sell share out of band"
    return d, desc


def crossover(pa, pb, db, rng, wt):
    """Child takes each card type's block from one parent or the other, then is
    trimmed or topped up to parent A's size."""
    pick = {t: rng.choice((pa, pb)) for t in ("unit", "gear", "program")}
    main = [i for t, src in pick.items() for i in src.main if db.cards[i].type == t]
    main = _fix_size(main, len(pa.main), wt, rng)
    d = Deck(list(pa.legends), main)
    if validate(d, db):
        return None, "illegal"
    if not sell_ok(d, db):
        return None, "sell share out of band"
    desc = "crossover: " + ", ".join(f"{t}s from {'A' if src is pa else 'B'}" for t, src in pick.items())
    return d, desc


def save_deck(path, deck, db, header=""):
    lines = [f"# {header}"] if header else []
    lines += ["// Legends"] + [f"1 {db.cards[i].title}" for i in deck.legends]
    by_type = {}
    for i, n in Counter(deck.main).items():
        by_type.setdefault(db.cards[i].type, []).append((db.cards[i].cost or 0, db.cards[i].title, n))
    for t in ("unit", "gear", "program"):
        if t in by_type:
            lines.append(f"\n// {t.capitalize()}s ({sum(n for *_, n in by_type[t])})")
            lines += [f"{n} {title}" for _, title, n in sorted(by_type[t])]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_saved(path, db):
    legends, main = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        n, title = line.split(" ", 1)
        c = db.find(title)
        (legends if c.type == "legend" else main).extend([c.idx] * int(n))
    return Deck(legends, main)


# ------------------------------------------------------------------ scoring

WEIGHTS: dict = {}  # opponent -> weight (--weights); empty = every opponent counts the same


def scores(results, names, pilot, max_pairs=None):
    """name -> (mean matchup win rate, games, wins, cells) using only games at `pilot`
    with seed < max_pairs, so each round is scored on exactly its own games even when
    the file already holds games from later rounds (resumed runs)."""
    per = {}
    for r in results:
        if r["pilot"] != pilot or r["a"] not in names:
            continue
        if max_pairs is not None and r["seed"] >= max_pairs:
            continue
        cell = per.setdefault(r["a"], {}).setdefault(r["b"], [0.0, 0])
        cell[0] += r["score_a"]
        cell[1] += 1
    out = {}
    for n in names:
        cells = per.get(n, {})
        if not cells:
            continue
        ws = {o: WEIGHTS.get(o, 1.0) for o in cells}
        mean = sum(ws[o] * k / g for o, (k, g) in cells.items()) / max(1e-9, sum(ws.values()))
        out[n] = (mean, sum(g for _, g in cells.values()), sum(k for k, _ in cells.values()), cells)
    return out


# ------------------------------------------------------------------ main

def paired_diff(results, x, y, pilot, max_pairs):
    """x minus y, paired by (opponent, seed, seat). Returns (mean, lo, hi, n) or None."""
    sx = {(r["b"], r["seed"], r["a_seat"]): r["score_a"] for r in results
          if r["a"] == x and r["pilot"] == pilot and r["seed"] < max_pairs}
    sy = {(r["b"], r["seed"], r["a_seat"]): r["score_a"] for r in results
          if r["a"] == y and r["pilot"] == pilot and r["seed"] < max_pairs}
    d = [sx[k] - sy[k] for k in set(sx) & set(sy)]
    n = len(d)
    if n < 2:
        return None
    m = sum(d) / n
    v = sum((t - m) ** 2 for t in d) / (n - 1)
    h = 1.96 * math.sqrt(v / n)
    return m, m - h, m + h, n


def pilot_shift(results, x, p_lo, p_hi, max_lo, max_hi):
    """How deck x's win rate changes when every deck plays at p_hi instead of p_lo.
    Paired by (opponent, seed, seat). Returns (mean, lo, hi, n) or None."""
    s_lo = {(r["b"], r["seed"], r["a_seat"]): r["score_a"] for r in results
            if r["a"] == x and r["pilot"] == p_lo and r["seed"] < max_lo}
    s_hi = {(r["b"], r["seed"], r["a_seat"]): r["score_a"] for r in results
            if r["a"] == x and r["pilot"] == p_hi and r["seed"] < max_hi}
    d = [s_hi[k] - s_lo[k] for k in set(s_lo) & set(s_hi)]
    n = len(d)
    if n < 2:
        return None
    m = sum(d) / n
    v = sum((t - m) ** 2 for t in d) / (n - 1)
    h = 1.96 * math.sqrt(v / n)
    return m, m - h, m + h, n


RSEED = 50_000  # first seed of the re-check games


def est_rate(spec, base_iters, base_rate):
    """Games/s for the time estimate: the Python desktop rate at base_iters, scaled by
    search iterations, x25 with the Rust engine (measured on the 3700X, 14 procs)."""
    n = re.match(r"netsearch:(\d+)", spec)
    if spec == "net":
        return 40.0  # network alone, no search (measured on the PC: ~40 games/s, 6 processes + GPU)
    if n:
        # network-guided search (m5/netplay.py, 3 processes x 512 games + GPU, Rust search):
        # measured 12.1 games/s at netsearch:16 (was 2.1 at netsearch:32 with batches of 32)
        return 12.1 * 16 / max(8, int(n.group(1)))
    m = re.match(r"ismcts:(?:it=)?(\d+)", spec)
    it = int(m.group(1)) if m else base_iters
    return base_rate * base_iters / it * (25 if RUST else 1)


def halving_plan(n, rounds, keep_min):
    plan, alive, prev = [], n, 0
    for i, p in enumerate(rounds):
        plan.append((alive, p, alive * (p - prev)))
        prev = p
        if i < len(rounds) - 1:
            alive = max(keep_min, math.ceil(alive / 3))
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--legends", nargs=3, metavar="LEGEND")
    g.add_argument("--colors")
    g.add_argument("--core", nargs=2, metavar="LEGEND",
                   help="two Legends; tries every legal third Legend (like --colors, a broad scan)")
    ap.add_argument("--decks", nargs="+", default=["decks"], help="meta gauntlet")
    ap.add_argument("--weights", default=None,
                    help="JSON {deck name: weight}: score vs a weighted meta mix (M7); decks not listed are left out")
    ap.add_argument("--pilot", default="ismcts:50")
    ap.add_argument("--deep-pilot", default=None,
                    help="pilot for the final check, both sides (default ismcts:600 with CPBOT_RUST=1, else ismcts:150)")
    ap.add_argument("--candidates", type=int, default=None, help="per trio (default: 24 for --legends, 2 for --colors)")
    ap.add_argument("--rounds", default=None,
                    help="pairs per opponent for each halving round, e.g. 5,20,60 (default depends on mode)")
    ap.add_argument("--generations", type=int, default=None,
                    help="evolution generations after the first screening (default 4 for --legends, 2 for --colors)")
    ap.add_argument("--children", type=int, default=12, help="new decks per generation")
    ap.add_argument("--pop", type=int, default=4, help="decks kept as parents between generations")
    ap.add_argument("--finalists", type=int, default=2, help="best AI decks that get the deep check (plus the best human list)")
    ap.add_argument("--deep-pairs", type=int, default=40)
    ap.add_argument("--recheck", type=int, default=None,
                    help="before the deep check, replay the best N decks of the whole run at --recheck-pilot and pick "
                         "the finalists from that (default 6 when --pilot is net, else off)")
    ap.add_argument("--recheck-pilot", default="netsearch:16")
    ap.add_argument("--recheck-pairs", type=int, default=30)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rate", type=float, default=None,
                    help="games/s at --pilot, for the time estimate (default: 1.4 at ismcts:50, scaled by iterations; x25 with CPBOT_RUST=1)")
    ap.add_argument("--deep-rate", type=float, default=None, help="default: 0.45 at ismcts:150, scaled by iterations; x25 with CPBOT_RUST=1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref", nargs="+", default=[],
                    help="extra decklist files to include as baselines (e.g. a precon); not added to the gauntlet")
    ap.add_argument("--from", dest="from_deck", default=None,
                    help="decklist to improve: some candidates start from it and swap 4-12 cards")
    ap.add_argument("--from-count", type=int, default=12, help="how many candidates start from --from")
    ap.add_argument("--tag", default=None, help="added to the default results folder name, e.g. fast → build-<name>-fast")
    ap.add_argument("--plan", action="store_true", help="print the plan and time estimate, then stop")
    a = ap.parse_args()
    a.deep_pilot = a.deep_pilot or ("ismcts:600" if RUST else "ismcts:150")
    if a.recheck is None:
        a.recheck = 6 if a.pilot == "net" else 0

    db = default_db()
    gauntlet = load_decks(a.decks)
    if a.weights:
        w = json.loads(Path(a.weights).read_text(encoding="utf-8"))
        WEIGHTS.update({k: float(v) for k, v in w.items() if float(v) > 0})
        missing = [k for k in WEIGHTS if k not in gauntlet]
        if missing:
            sys.exit(f"--weights names decks not in --decks: {', '.join(missing)}")
        gauntlet = {k: v for k, v in gauntlet.items() if k in WEIGHTS}
    refs = load_decks(a.ref) if a.ref else {}
    base = load_decks([a.from_deck])[Path(a.from_deck).stem] if a.from_deck else None
    meta_cards = {i for d in gauntlet.values() for i in d.main}
    if a.legends:
        trios = [sorted((find_legend(db, q) for q in a.legends), key=lambda c: c.title)]
        names = [l.names for l in trios[0]]
        if names[0] & names[1] or names[0] & names[2] or names[1] & names[2]:
            sys.exit("Two of those Legends share a name, which the rules don't allow.")
        n_cand = a.candidates or 24
        rounds = [int(x) for x in (a.rounds or "5,20,60").split(",")]
        gens = 4 if a.generations is None else a.generations
        label = trio_name(trios[0])
    elif a.core:
        trios = trios_for_core(db, a.core)
        n_cand = a.candidates or 2
        rounds = [int(x) for x in (a.rounds or "2,5,20,60").split(",")]
        gens = 2 if a.generations is None else a.generations
        label = "core-" + "+".join(short(find_legend(db, q)) for q in a.core)
    else:
        trios = trios_for_colors(db, a.colors)
        if not trios:
            sys.exit(f"No legal Legend trio has colors {a.colors}.")
        n_cand = a.candidates or 2
        rounds = [int(x) for x in (a.rounds or "2,5,20,60").split(",")]
        gens = 2 if a.generations is None else a.generations
        label = "colors-" + a.colors.upper()
    gen_rounds = rounds[-3:]
    full = rounds[-1]
    out = Path(a.out or f"results/build-{label}" + (f"-{a.tag}" if a.tag else ""))
    (out / "candidates").mkdir(parents=True, exist_ok=True)
    opps = sorted(gauntlet)
    per_pair = 2 * len(opps)

    # ---- generation 0 candidates (saved, so a re-run uses the same ones)
    cands, trio_of, refs_of = {}, {}, {}
    for ti, trio in enumerate(trios):
        tn = trio_name(trio)
        for k in range(n_cand):
            style = STYLE_CYCLE[(k + ti) % len(STYLE_CYCLE)]
            name = f"{tn}~{style}{k}"
            path = out / "candidates" / f"{name}.txt"
            if path.exists():
                cands[name] = load_saved(path, db)
            else:
                rng = random.Random(f"{a.seed}|{tn}|{k}")
                d = make_candidate(trio, db, rng, style, meta_cards, temperature=1.0 + 0.5 * (k % 3))
                save_deck(path, d, db, header=f"{name} · style {style} · generated by build.py")
                cands[name] = d
            trio_of[name] = trio
        for gname, gd in {**gauntlet, **refs}.items():   # human lists with the same Legends join as references
            if sorted(gd.legends) == sorted(c.idx for c in trio):
                name = f"{tn}~ref-{gname}"
                cands[name] = gd
                trio_of[name] = trio
                refs_of.setdefault(tn, []).append(name)
        if base is not None and sorted(base.legends) == sorted(c.idx for c in trio):
            for k in range(a.from_count):
                name = f"{tn}~from{k}"
                path = out / "candidates" / f"{name}.txt"
                if path.exists():
                    cands[name] = load_saved(path, db)
                else:
                    rng = random.Random(f"{a.seed}|{tn}|from|{k}")
                    d, swaps = improve(base, trio, db, rng, meta_cards, n_swaps=4 + 2 * (k % 5))
                    save_deck(path, d, db, header=f"{name} · {len(swaps)} swaps from {Path(a.from_deck).stem}: "
                              + "; ".join(f"-{db.cards[o].title} +{db.cards[i].title}" for o, i in swaps))
                    cands[name] = d
                trio_of[name] = trio

    # ---- plan
    keep_min = max(a.finalists, a.pop)
    p0 = halving_plan(len(cands), rounds, keep_min)
    pg = halving_plan(a.children, gen_rounds, 1)
    n_refs = min(1, sum(len(v) for v in refs_of.values()))
    deep_games = (a.finalists + n_refs) * per_pair * a.deep_pairs
    g0 = sum(x[2] for x in p0) * per_pair
    gg = sum(x[2] for x in pg) * per_pair
    a.rate = a.rate or est_rate(a.pilot, 50, 1.4)
    a.deep_rate = a.deep_rate or est_rate(a.deep_pilot, 150, 0.45)
    recheck_games = a.recheck * per_pair * a.recheck_pairs
    secs = (g0 + gens * gg) / a.rate + deep_games / a.deep_rate + (recheck_games / est_rate(a.recheck_pilot, 150, 0.45)
                                                                    if a.recheck else 0)
    print(f"Build: {label} · {len(trios)} trio(s) · {len(cands)} starting decks · gauntlet: {', '.join(opps)}")
    for r, (alive_r, p, _) in enumerate(p0, 1):
        print(f"  screening round {r}: {alive_r} decks, {p * per_pair} games each so far")
    print(f"  then {gens} generation(s) of evolution: {a.children} new decks each, halving {gen_rounds} pairs → {gg} games per generation")
    if a.recheck:
        print(f"  re-check: best {a.recheck} decks of the whole run at {a.recheck_pilot}, "
              f"{a.recheck_pairs * per_pair} games each → {recheck_games} games; the top {a.finalists} go to the deep check")
    print(f"  deep check: {a.finalists} best AI decks + best human list at {a.deep_pilot}, {a.deep_pairs * per_pair} games each → {deep_games} games")
    print(f"  estimated time: {secs / 3600:.1f} h (≈{a.rate:.1f} games/s at {a.pilot}, {a.deep_rate:.1f} at {a.deep_pilot}"
          + (", Rust engine)" if RUST else ", Python engine)"))
    if a.plan:
        return

    decks = {**gauntlet, **cands}
    games_file = out / "games.jsonl"
    history = []

    def run_halving(names, rnds, tag):
        alive = sorted(names)
        for i, p in enumerate(rnds):
            print(f"\n{tag} round {i + 1}: {len(alive)} decks, {p} pairs per opponent", flush=True)
            jobs = [j for c in alive for o in opps for j in pair_jobs(c, o, p, a.pilot)]
            run_jobs(jobs, decks, games_file, a.procs)
            sc = scores(read_results(games_file), set(alive), a.pilot, max_pairs=p)
            ranked = sorted(alive, key=lambda x: (-sc[x][0], x))
            history.append((f"{tag} round {i + 1}", p, [(x, sc[x]) for x in ranked]))
            if i < len(rnds) - 1:
                alive = ranked[:max(keep_min if tag == "Screening" else 1, math.ceil(len(ranked) / 3))]
        return alive

    survivors = run_halving(cands, rounds, "Screening")
    sc = scores(read_results(games_file), set(survivors), a.pilot, max_pairs=full)
    pop = sorted(survivors, key=lambda x: (-sc[x][0], x))[:a.pop]
    gen_best = [("start", pop[0], sc[pop[0]][0])]

    deck_key = lambda d: (tuple(sorted(d.legends)), tuple(sorted(d.main)))  # noqa: E731
    seen = {deck_key(d) for d in cands.values()}
    for gnum in range(1, gens + 1):
        children = []
        for k in range(a.children):
            name = None
            for attempt in range(20):
                rng = random.Random(f"{a.seed}|gen{gnum}|{k}|{attempt}")
                pa = rng.choices(pop, [len(pop) - i for i in range(len(pop))])[0]
                trio = trio_of[pa]
                wt = _weights(trio, db, meta_cards)
                mates = [m for m in pop if m != pa and sorted(cands[m].legends) == sorted(cands[pa].legends)]
                if mates and rng.random() < 0.3:
                    pb = rng.choice(mates)
                    d, desc = crossover(cands[pa], cands[pb], db, rng, wt)
                    parents = f"A={pa} B={pb}"
                else:
                    d, desc = mutate(cands[pa], trio, db, rng, wt)
                    parents = pa
                if d is not None and deck_key(d) in seen:
                    d, desc = None, "duplicate of an existing deck"
                if d is not None:
                    break
            if d is None:
                continue
            name = f"{trio_name(trio)}~g{gnum}c{k}"
            path = out / "candidates" / f"{name}.txt"
            if path.exists():
                d = load_saved(path, db)
            else:
                save_deck(path, d, db, header=f"{name} · parent {parents} · {desc}")
            cands[name] = d
            decks[name] = d
            trio_of[name] = trio
            seen.add(deck_key(d))
            children.append(name)
        surv = run_halving(children, gen_rounds, f"Generation {gnum}")
        sc = scores(read_results(games_file), set(pop) | set(surv), a.pilot, max_pairs=full)
        pop = sorted(set(pop) | set(surv), key=lambda x: (-sc[x][0], x))[:a.pop]
        gen_best.append((f"generation {gnum}", pop[0], sc[pop[0]][0]))
        print(f"  best after generation {gnum}: {pop[0]} ({sc[pop[0]][0]:.1%})", flush=True)

    # ---- deep check: best AI decks + the best human list for the same Legends
    ai_pop = [x for x in pop if "~ref-" not in x]
    finalists = ai_pop[:a.finalists]
    recheck = None
    if a.recheck:
        # the screening pilot ran the whole evolution; replay the best decks of the whole run (all that
        # played the full screening) with a stronger pilot and pick the finalists from that
        sc_full = scores(read_results(games_file), {x for x in cands if "~ref-" not in x}, a.pilot, max_pairs=full)
        done = [x for x, v in sc_full.items() if v[1] >= full * per_pair * 0.99]
        pool_r = sorted(done, key=lambda x: (-sc_full[x][0], x))[:a.recheck]
        print(f"\nRe-check at {a.recheck_pilot}: {', '.join(pool_r)}", flush=True)
        # own seeds (from 50,000), so the deep check plays fresh games even with the same pilot
        jobs = [j for c in pool_r for o in opps for j in pair_jobs(c, o, a.recheck_pairs, a.recheck_pilot, seed0=RSEED)]
        run_jobs(jobs, decks, games_file, a.procs)
        rc = scores([r for r in read_results(games_file) if r["seed"] >= RSEED], set(pool_r), a.recheck_pilot)
        ranked = sorted(pool_r, key=lambda x: (-rc[x][0], x))
        history.append((f"Re-check at {a.recheck_pilot}", a.recheck_pairs, [(x, rc[x]) for x in ranked]))
        recheck = (pool_r, sc_full, rc)
        finalists = ranked[:a.finalists]
    all_refs = [r for rs in refs_of.values() for r in rs]
    best_ref = None
    if all_refs:
        rs = scores(read_results(games_file), set(all_refs), a.pilot, max_pairs=rounds[0])
        best_ref = max(all_refs, key=lambda x: rs.get(x, (0,))[0])
        finalists.append(best_ref)
    print(f"\nDeep check at {a.deep_pilot}: {', '.join(finalists)}", flush=True)
    deep_jobs = [j for c in finalists for o in opps for j in pair_jobs(c, o, a.deep_pairs, a.deep_pilot)]
    run_jobs(deep_jobs, decks, games_file, a.procs)
    res = read_results(games_file)
    deep = scores(res, set(finalists), a.deep_pilot, max_pairs=a.deep_pairs)
    best = max(finalists, key=lambda x: (deep[x][0], x))
    best_ai = max([f for f in finalists if f != best_ref], key=lambda x: (deep[x][0], x))
    save_deck(out / "best.txt", cands[best], db, header=f"best deck: {best}")
    save_deck(out / "best-ai.txt", cands[best_ai], db, header=f"best AI-built deck: {best_ai}")

    # ---- report
    L = [f"# Build report: {label}", "",
         f"Gauntlet: {', '.join(opps)} · screening pilot {a.pilot} · deep pilot {a.deep_pilot}",
         f"Starting decks: {n_cand} generated per trio + human references · {gens} generation(s) × {a.children} new decks", ""]
    L += ["## Result", "", f"**Best deck: {best}** (list in best.txt; best AI-built deck in best-ai.txt)", ""]
    if best_ref:
        r = paired_diff(res, best_ai, best_ref, a.deep_pilot, a.deep_pairs)
        if r:
            m, lo, hi, nn = r
            verdict = ("**the AI deck is better**" if lo > 0 else "**the human list is better**" if hi < 0
                       else "no clear difference")
            L += [f"Best AI deck vs human list ({best_ref.split('~ref-')[1]}) at {a.deep_pilot}: "
                  f"{m:+.1%} (95% CI {lo:+.1%} to {hi:+.1%}, {nn} paired games) → {verdict}.", ""]
    goal = deep[best][0]
    vs = f"the meta mix in {Path(a.weights).name} (weighted)" if WEIGHTS else "the meta"
    L += [f"**Fair win rate vs {vs} (everyone at {a.deep_pilot}): {goal:.1%}** → "
          + ("meets the 50% goal." if goal >= 0.5 else "below the 50% goal."), ""]
    sc_all = scores(res, set(finalists), a.pilot, max_pairs=full)
    L += [f"| Finalist | Deep-check win rate | 95% CI | Games | Screening win rate ({a.pilot}) | Change with stronger play (95% CI) |",
          "|---|---|---|---|---|---|"]
    flags = []
    for f in sorted(finalists, key=lambda x: -deep[x][0]):
        m, gms, wins, _ = deep[f]
        lo, hi = wilson(wins, gms)
        shift = pilot_shift(res, f, a.pilot, a.deep_pilot, full, a.deep_pairs)
        scr = f"{sc_all[f][0]:.1%}" if f in sc_all else "–"
        if shift:
            sm, slo, shi, _ = shift
            sh = f"{sm:+.1%} ({slo:+.1%} to {shi:+.1%})"
            if shi < 0:
                flags.append(f"- {f}: **drops** with stronger play on both sides; the screening pilot flattered it.")
            elif slo > 0:
                flags.append(f"- {f}: **gains** with stronger play on both sides; a harder-to-play deck the screen underrated.")
        else:
            sh = "–"
        L.append(f"| {f} | {m:.1%} | {lo:.0%}–{hi:.0%} | {gms} | {scr} | {sh} |")
    if flags:
        L += [""] + flags
    L += ["", f"Matchups of {best} at {a.deep_pilot}:", "", "| Opponent | Win rate | Games |", "|---|---|---|"]
    for o, (k, gms) in sorted(deep[best][3].items()):
        L.append(f"| {o} | {k / gms:.0%} | {gms} |")
    if recheck:
        pool_r, sc_full, rc = recheck
        L += ["", f"## Re-check: best {len(pool_r)} decks of the run, replayed at {a.recheck_pilot}", "",
              f"| Deck | Screening win rate ({a.pilot}) | Re-check win rate | 95% CI | Games |", "|---|---|---|---|---|"]
        for x in sorted(pool_r, key=lambda x: -rc[x][0]):
            m, gms, wins, _ = rc[x]
            lo, hi = wilson(wins, gms)
            L.append(f"| {x} | {sc_full[x][0]:.1%} | {m:.1%} | {lo:.0%}–{hi:.0%} | {gms} |")
        L += ["", f"The top {a.finalists} of the re-check went to the deep check."]
    L += ["", "## Progress by generation (best deck so far, screening pilot)", "", "| Stage | Best deck | Win rate |", "|---|---|---|"]
    for stage, x, m in gen_best:
        L.append(f"| {stage} | {x} | {m:.1%} |")
    for stage, p, ranked in history:
        L += ["", f"## {stage} ({p} pairs per opponent)", "", "| Deck | Win rate vs gauntlet | 95% CI | Games |", "|---|---|---|---|"]
        for x, (m, gms, wins, _) in ranked:
            lo, hi = wilson(wins, gms)
            L.append(f"| {x} | {m:.1%} | {lo:.0%}–{hi:.0%} | {gms} |")
    L += ["", "Notes: ~ref-… = human lists (baselines). ~g<N>c<K> = deck born in generation N; its file's first line names "
          "its parent and what changed. The progress table uses screening-pilot scores of the decks that survived, which "
          "slightly flatter winners (they were picked for doing well); the deep check uses fresh games and a stronger pilot. "
          "'Change with stronger play' = the same deck's win rate at the deep pilot minus at the screening pilot, paired by "
          "opponent, seed and seat, with every deck playing at that strength: a big drop means weak play flattered the deck, "
          "a big gain means the screen underrated a hard-to-play deck."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nBest deck: {best} → {out / 'best.txt'}\nReport: {out / 'report.md'}")


if __name__ == "__main__":
    main()
