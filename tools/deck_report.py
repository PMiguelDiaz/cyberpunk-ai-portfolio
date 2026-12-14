"""Deck report data: how does a deck win? (needs the Rust engine, cprust)

    python tools/deck_report.py --deck decks-arasaka/arasaka-g8c2.txt --gauntlet decks \
        --pilot ismcts:150 --pairs 50 --cut-pairs 40 --procs 14 --out results/report-arasaka-g8c2

Phases (all seeded and resumable; stop with Ctrl+C and run the same command again):
1. Logged games: the deck vs every gauntlet deck, both seats, `--pairs` seeds each.
   Every game keeps a move-by-move log (plays, steals, fights, calls, board each turn,
   the search bot's top options at each decision).
2. Core cards: for each card in the deck, a variant with ONE copy cut plays the same
   opponents, seeds and seats (`--cut-pairs`). The paired difference vs the full deck
   = how much that copy matters. (Cutting can leave 39 cards; fine for this purpose.)
3. Analysis -> <out>/stats.md (tables) and <out>/stats.json (all numbers).
   Claude writes the readable guide from these; every claim points to a number here.

Caveats printed in stats.md: "played vs not" and pair numbers are correlations (long
games see more cards), only the cut test is causal; the bot knows the rival's decklist.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "harness"))
import gauntlet  # noqa: E402
from cpbot.cards import default_db  # noqa: E402
from cpbot.deck import Deck  # noqa: E402
from cpbot.decklist import parse_file  # noqa: E402

DATA = str(Path(gauntlet.ENGINE) / "data")
_W = {}


def _init(decks):
    _W["decks"] = decks


def _play(job):
    """job = (kind, deck_name, opp, seed, seat, pilot, log). Returns a record."""
    import cprust
    kind, name, opp, seed, seat, pilot, log = job
    me, op = _W["decks"][name], _W["decks"][opp]
    seats = [me, op] if seat == 0 else [op, me]
    r = cprust.play_game(DATA, seats[0].legends, seats[0].main, seats[1].legends, seats[1].main,
                         seed, pilot, pilot, seed * 7 + 1, seed * 7 + 2, log=log)
    w = r["winner"]
    score = 0.5 if w == "draw" else float(w == seat)
    rec = {"kind": kind, "deck": name, "opp": opp, "seed": seed, "seat": seat, "score": score,
           "turns": r["turn_no"], "end": r["end_reason"], "first": r["first_player"] == seat}
    if log:
        rec["log"] = json.loads(r["log"])
    return rec


def run(jobs, decks, out, procs, label):
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                x = json.loads(line)
                done.add((x["deck"], x["opp"], x["seed"], x["seat"]))
    todo = [j for j in jobs if (j[1], j[2], j[3], j[4]) not in done]
    print(f"{label}: {len(jobs)} games, {len(jobs) - len(todo)} done, {len(todo)} to play", flush=True)
    if not todo:
        return
    t0 = time.time()
    with Pool(procs, initializer=_init, initargs=(decks,)) as pool, open(out, "a", encoding="utf-8") as f:
        for i, rec in enumerate(pool.imap_unordered(_play, todo, chunksize=2), 1):
            f.write(json.dumps(rec) + "\n")
            if i % 100 == 0 or i == len(todo):
                f.flush()
                el = time.time() - t0
                print(f"  {i}/{len(todo)} games, {el:.0f}s, ~{el / i * (len(todo) - i):.0f}s left", flush=True)


def read(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def ci95(xs):
    n = len(xs)
    if n < 2:
        return (sum(xs) / n if n else 0.0, float("nan"), float("nan"))
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h


def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 3
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def pct(x):
    return "n/a" if x != x else f"{100 * x:.0f}%"


# ------------------------------------------------------------------ analysis
def analyze(games, cuts, db, deck_name, deck):
    T = lambda cid: db[cid].title  # noqa: E731
    S = {}
    n = len(games)
    wins = [g for g in games if g["score"] == 1.0]
    S["games"] = n
    S["win_rate"] = wilson(sum(g["score"] for g in games), n)
    S["by_opp"] = {}
    for opp in sorted({g["opp"] for g in games}):
        gs = [g for g in games if g["opp"] == opp]
        S["by_opp"][opp] = wilson(sum(g["score"] for g in gs), len(gs)) + (len(gs),)
    for first in (True, False):
        gs = [g for g in games if g["first"] == first]
        S["going_first" if first else "going_second"] = wilson(sum(g["score"] for g in gs), len(gs)) + (len(gs),)

    # how games end
    ends = Counter((g["score"], g["end"]) for g in games)
    S["ends"] = {f"{'win' if s == 1 else 'loss' if s == 0 else 'draw'}: {e}": c for (s, e), c in ends.most_common()}
    S["win_turn"] = sorted(g["turns"] for g in wins)
    S["loss_turn"] = sorted(g["turns"] for g in games if g["score"] == 0.0)

    played = defaultdict(set)      # cid -> game indexes where we played it
    first_turn = defaultdict(list)
    steal_by = Counter()           # cid of our stealer -> gigs stolen
    steal_by_win = Counter()
    steal_sizes = Counter()        # gigs per steal_group by us
    big_turns = []                 # per game: max gigs gained in one of our turns
    called_first = Counter()
    called_first_win = Counter()
    behind_wins = behind_games = 0
    lost_to = defaultdict(Counter)  # opp -> rival cid that stole from us
    killed_by = defaultdict(Counter)  # opp -> rival cid that defeated our units
    defeated_ours = Counter()       # our cid defeated
    mull = {"keep": [], "mull": []}
    hand_feats = defaultdict(list)
    gaps = Counter()                # clear-cut search decisions: (kind, pick label)
    gap_n = Counter()
    pairs_played = Counter()
    pairs_win = Counter()

    for gi, g in enumerate(games):
        me = g["seat"]
        cards = g["log"]["cards"]
        cid = lambda u: cards[u][0]  # noqa: E731
        ours = lambda u: cards[u][1] == me  # noqa: E731
        ev = g["log"]["events"]
        won = g["score"] == 1.0
        gained_this_turn = Counter()
        seen_call = False
        behind = False
        for e in ev:
            k = e["e"]
            if k == "turn_start" and e["t"] >= 5:
                b = e["board"]
                if len(b[me]["gigs"]) + 2 <= len(b[1 - me]["gigs"]):
                    behind = True
            if k in ("play",) and e.get("player") == me and "uid" in e:
                c = cid(e["uid"])
                if gi not in played[c]:
                    first_turn[c].append(e["t"])
                played[c].add(gi)
            if k == "steal" and e.get("player") == me:
                c = cid(e["actor"])
                steal_by[c] += 1
                if won:
                    steal_by_win[c] += 1
                gained_this_turn[e["t"]] += 1
            if k == "steal" and e.get("player") == 1 - me:
                lost_to[g["opp"]][cid(e["actor"])] += 1
            if k == "steal_group" and e.get("player") == me:
                steal_sizes[len(e["gigs"])] += 1
            if k == "defeated" and e.get("controller") == me and e.get("zone") == "field":
                defeated_ours[cid(e["uid"])] += 1
                if e.get("by") is not None and not ours(e["by"]):
                    killed_by[g["opp"]][cid(e["by"])] += 1
            if k == "call" and e.get("player") == me and not seen_call:
                seen_call = True
                c = cid(e["uid"])
                called_first[c] += 1
                called_first_win[c] += won
            if k == "decision" and e["player"] == me:
                if e["kind"] == "mulligan":
                    keep = e["pick"] is False
                    mull["keep" if keep else "mull"].append(g["score"])
                    if keep:
                        hand = [cid(u) for u in e["hand"]]
                        units = sum(db[c].type == "unit" for c in hand)
                        cheap = sum((db[c].cost or 0) <= 2 for c in hand)
                        sells = sum(db[c].sell for c in hand)
                        hand_feats[f"units in hand = {min(units, 4)}{'+' if units >= 4 else ''}"].append(g["score"])
                        hand_feats[f"cost<=2 cards = {min(cheap, 4)}{'+' if cheap >= 4 else ''}"].append(g["score"])
                        hand_feats[f"sellable cards = {min(sells, 4)}{'+' if sells >= 4 else ''}"].append(g["score"])
                st = e.get("search") or []
                if len(st) >= 2 and e["n"] >= 2:
                    (m1, n1, v1), (m2, n2, v2) = st[0], st[1]
                    label = describe(m1, cards, db, e["kind"])
                    gap_n[(e["kind"], label)] += 1
                    if v1 - v2 >= 0.15 and n1 >= 2 * n2:
                        gaps[(e["kind"], label)] += 1
        if behind:
            behind_games += 1
            behind_wins += won
        big_turns.append(max(gained_this_turn.values(), default=0))
        ps = sorted(c for c in played if gi in played[c])
        for a, b in itertools.combinations(ps, 2):
            pairs_played[(a, b)] += 1
            pairs_win[(a, b)] += won

    base = sum(g["score"] for g in games) / n
    deck_cids = sorted(set(deck.main))
    rows = []
    for c in deck_cids:
        gp = played.get(c, set())
        sp = [games[i]["score"] for i in gp]
        sn = [g["score"] for i, g in enumerate(games) if i not in gp]
        rows.append({"card": T(c), "copies": deck.main.count(c),
                     "played_in": len(gp) / n, "wr_played": sum(sp) / len(sp) if sp else float("nan"),
                     "wr_not": sum(sn) / len(sn) if sn else float("nan"),
                     "first_turn": sorted(first_turn[c])[len(first_turn[c]) // 2] if first_turn[c] else None,
                     "gigs_stolen": steal_by[c], "defeated": defeated_ours[c]})
    S["cards"] = rows
    S["steal_share"] = [(T(c), k, k / max(1, sum(steal_by.values()))) for c, k in steal_by.most_common()]
    S["steal_sizes"] = dict(sorted(steal_sizes.items()))
    S["biggest_turn"] = dict(sorted(Counter(big_turns).items()))
    S["behind"] = (behind_wins, behind_games)
    S["called_first"] = [(T(c), k, called_first_win[c] / k) for c, k in called_first.most_common()]
    S["mulligan"] = {k: (len(v), sum(v) / len(v) if v else float("nan")) for k, v in mull.items()}
    S["hand_features"] = {k: (len(v), sum(v) / len(v)) for k, v in sorted(hand_feats.items()) if len(v) >= 15}
    S["lost_gigs_to"] = {o: [(T(c), k) for c, k in cnt.most_common(5)] for o, cnt in lost_to.items()}
    S["units_killed_by"] = {o: [(T(c), k) for c, k in cnt.most_common(5)] for o, cnt in killed_by.items()}
    S["clear_decisions"] = [(k, lab, c, gap_n[(k, lab)]) for (k, lab), c in gaps.most_common(25)]
    pr = []
    for (a, b), k in pairs_played.items():
        if k >= max(30, n // 20):
            wa = sum(games[i]["score"] for i in played[a]) / len(played[a])
            wb = sum(games[i]["score"] for i in played[b]) / len(played[b])
            pr.append((T(a), T(b), k, pairs_win[(a, b)] / k, pairs_win[(a, b)] / k - max(wa, wb)))
    pr.sort(key=lambda x: -x[4])
    S["pairs_top"] = pr[:12]
    S["pairs_bottom"] = pr[-6:]

    # core cards: paired cut test
    base_key = {(g["opp"], g["seed"], g["seat"]): g["score"] for g in games}
    core = []
    for name in sorted({c["deck"] for c in cuts}):
        cs = [c for c in cuts if c["deck"] == name]
        diffs = [c["score"] - base_key[(c["opp"], c["seed"], c["seat"])] for c in cs
                 if (c["opp"], c["seed"], c["seat"]) in base_key]
        if not diffs:
            continue
        m, lo, hi = ci95(diffs)
        per_opp = {}
        for opp in sorted({c["opp"] for c in cs}):
            d2 = [c["score"] - base_key[(c["opp"], c["seed"], c["seat"])] for c in cs
                  if c["opp"] == opp and (c["opp"], c["seed"], c["seat"]) in base_key]
            per_opp[opp] = sum(d2) / len(d2) if d2 else float("nan")
        core.append({"card": CUT_NAMES.get(name, name), "effect_of_cut": m, "lo": lo, "hi": hi,
                     "n": len(diffs), "per_opp": per_opp})
    core.sort(key=lambda r: r["effect_of_cut"])
    S["core"] = core
    S["base_rate_logged"] = base
    return S


CUT_NAMES = {}


def describe(m, cards, db, kind):
    """Short label for an option, with card names."""
    if isinstance(m, list) and m:
        h = m[0]
        try:
            if h in ("play", "sell", "quick", "card"):
                return f"{h} {db[m[1]].title}"
            if h in ("attack",):
                tgt = "gigs" if m[2][0] == "gigs" else "a unit"
                return f"attack {tgt} with {db[cards[m[1]][0]].title}"
            if h in ("deploy", "solo", "block", "legend", "equip", "unit"):
                return f"{h} {db[cards[m[1]][0]].title}"
            if h == "activate":
                return f"activate {db[cards[m[1]][0]].title}"
        except (IndexError, KeyError, TypeError):
            pass
        return " ".join(str(x) for x in m)
    return f"{kind}={m}"


def write_md(S, out, deck_name, pilot):
    L = [f"# Deck report data: {deck_name}", "",
         f"Pilot {pilot} on both sides. {S['games']} logged games vs the gauntlet.", "",
         "Correlation warning: 'win rate when played' and card pairs are correlations (long games and "
         "winning boards see more cards). Only the cut test (core cards) is causal.", "",
         f"## Overall: {pct(S['win_rate'][0])} ({pct(S['win_rate'][1])}–{pct(S['win_rate'][2])})", "",
         "| Opponent | Win rate | 95% CI | Games |", "|---|---|---|---|"]
    for o, (p, lo, hi, k) in S["by_opp"].items():
        L.append(f"| {o} | {pct(p)} | {pct(lo)}–{pct(hi)} | {k} |")
    for key, lab in (("going_first", "Going first"), ("going_second", "Going second")):
        p, lo, hi, k = S[key]
        L.append(f"| *{lab}* | {pct(p)} | {pct(lo)}–{pct(hi)} | {k} |")
    L += ["", "## How games end", ""] + [f"- {k}: {v}" for k, v in S["ends"].items()]
    wt, lt = S["win_turn"], S["loss_turn"]
    if wt:
        L.append(f"- winning turn: median {wt[len(wt) // 2]}, middle half {wt[len(wt) // 4]}–{wt[3 * len(wt) // 4]}")
    if lt:
        L.append(f"- losing turn: median {lt[len(lt) // 2]}")
    bw, bg = S["behind"]
    L.append(f"- wins after being 2+ Gigs behind at a turn start (turn 5+): {bw}/{bg} ({pct(bw / bg) if bg else 'n/a'})")
    L += ["", "## Core cards (cut one copy, paired, same seeds)", "",
          "| Card cut | Win-rate change | 95% CI | Games | Worst matchup for the cut |", "|---|---|---|---|---|"]
    for r in S["core"]:
        worst = min(r["per_opp"].items(), key=lambda kv: kv[1])
        L.append(f"| {r['card']} | {100 * r['effect_of_cut']:+.1f} | {100 * r['lo']:+.1f} to {100 * r['hi']:+.1f} | "
                 f"{r['n']} | {worst[0]} {100 * worst[1]:+.0f} |")
    L += ["", "## Cards in play", "",
          "| Card | Copies | Played in % of games | Win rate when played | when not | Median first turn | Gigs stolen | Times defeated |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sorted(S["cards"], key=lambda r: -r["played_in"]):
        L.append(f"| {r['card']} | {r['copies']} | {pct(r['played_in'])} | {pct(r['wr_played'])} | {pct(r['wr_not'])} | "
                 f"{r['first_turn'] if r['first_turn'] is not None else '-'} | {r['gigs_stolen']} | {r['defeated']} |")
    L += ["", "## Who steals the Gigs (our cards)", ""]
    L += [f"- {t}: {k} ({pct(sh)})" for t, k, sh in S["steal_share"][:12]]
    L += ["", f"- Gigs per steal: {S['steal_sizes']}", f"- most Gigs gained in one turn, per game: {S['biggest_turn']}"]
    L += ["", "## First Legend called (by us)", ""] + [f"- {t}: {k} games, win rate {pct(w)}" for t, k, w in S["called_first"]]
    L += ["", "## Mulligan", ""] + [f"- {k}: {c} games, win rate {pct(w)}" for k, (c, w) in S["mulligan"].items()]
    L += ["", "Kept opening hands:"] + [f"- {k}: {c} games, win rate {pct(w)}" for k, (c, w) in S["hand_features"].items()]
    L += ["", "## Card pairs (both played in the same game; lift = pair win rate − better single)", "",
          "| Card A | Card B | Games | Win rate | Lift |", "|---|---|---|---|---|"]
    for a, b, k, w, lift in S["pairs_top"]:
        L.append(f"| {a} | {b} | {k} | {pct(w)} | {100 * lift:+.0f} |")
    L += ["", "## What hurts us, by opponent", ""]
    for o in sorted(S["lost_gigs_to"]):
        L.append(f"- **{o}**: stole our Gigs: " + ", ".join(f"{t} {k}" for t, k in S["lost_gigs_to"][o])
                 + "; defeated our units: " + ", ".join(f"{t} {k}" for t, k in S["units_killed_by"].get(o, [])))
    L += ["", "## Clear-cut decisions (search's top choice beat the runner-up by 0.15+ in value)", "",
          "| Decision | Choice | Times clear-cut | Times top choice |", "|---|---|---|---|"]
    for k, lab, c, tot in S["clear_decisions"]:
        L.append(f"| {k} | {lab} | {c} | {tot} |")
    (out / "stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--gauntlet", nargs="+", default=[str(HERE / "decks")])
    ap.add_argument("--pilot", default="ismcts:150")
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--cut-pairs", type=int, default=40, help="0 = skip the core-card test")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not gauntlet.RUST:
        sys.exit("Set CPBOT_RUST=1 (the report plays thousands of logged games; it needs the Rust engine).")
    db = default_db()
    dl = parse_file(a.deck)
    deck = dl.deck
    name = Path(a.deck).stem
    opps = {k: v for k, v in gauntlet.load_decks(a.gauntlet).items() if k != name}
    decks = {name: deck, **opps}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    jobs = [("log", name, o, s, seat, a.pilot, True) for o in sorted(opps) for s in range(a.pairs) for seat in (0, 1)]
    run(jobs, decks, out / "games.jsonl", a.procs, "1/2 logged games")

    if a.cut_pairs:
        for c in sorted(set(deck.main)):
            main = list(deck.main)
            main.remove(c)
            vname = f"{name}-cut-{db[c].slug}"
            decks[vname] = Deck(list(deck.legends), main)
            CUT_NAMES[vname] = db[c].title
        cut_jobs = [("cut", v, o, s, seat, a.pilot, False) for v in sorted(d for d in decks if "-cut-" in d)
                    for o in sorted(opps) for s in range(a.cut_pairs) for seat in (0, 1)]
        run(cut_jobs, decks, out / "cuts.jsonl", a.procs, "2/2 core-card test (one copy cut)")
    for c in sorted(set(deck.main)):
        CUT_NAMES[f"{name}-cut-{db[c].slug}"] = db[c].title

    games = read(out / "games.jsonl")
    cuts = read(out / "cuts.jsonl")
    S = analyze(games, cuts, db, name, deck)
    (out / "stats.json").write_text(json.dumps(S, indent=1, default=str), encoding="utf-8")
    write_md(S, out, name, a.pilot)
    print(f"\nDone. Stats: {out / 'stats.md'}  (tell Claude to write the guide)")


if __name__ == "__main__":
    main()
