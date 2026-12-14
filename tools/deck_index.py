"""M8 step 3: index of the best known deck for every Legend trio (used by DeckBuilder.pyw "Look up").

Since M9 the meta is the real ChoomBattler ladder (decks-ladder/ + weights.json). Every entry has
"meta": "ladder" or "old" (our M7 self-play meta, results/m7/round6); a ladder entry always beats an old one.
Sources, best first:
  1. ladder builds  results/build-*/report.md whose gauntlet is decks-ladder        (meta "ladder")
  2. ladder test    round robins vs the ladder decks (LADDER_RR, e.g. results/m9/ladder-rr.jsonl)  (meta "ladder")
  3. old builds     results/build-*/report.md whose gauntlet is results/m7/round6   (meta "old")
  4. curated lists  KNOWN below (measured vs the old meta)                         (meta "old")
  5. quick screen   results/m8/screen/trios.csv (fast "net" pilot, old meta) -> rough estimate only
A trio is keyed by its 3 Legend titles, sorted. Run after new builds:

  python tools\\deck_index.py            (writes results/m8/deck_index.json and prints a short summary)
  python tools\\deck_index.py --show "kerry" "sasha" "wakako"
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("CPBOT_ENGINE") or str(ROOT.parent / "cyberpunktcg_bott_trainer"))
sys.path.insert(0, str(ROOT / "harness"))
from cpbot import default_db  # noqa: E402
from cpbot.decklist import parse_file  # noqa: E402

META = ROOT / "results" / "m7" / "round6"          # old self-play meta
LADDER = ROOT / "decks-ladder"                       # real ChoomBattler ladder meta (M9)
LADDER_RR = [ROOT / "results" / "m9" / "ladder-rr.jsonl"]
OUT = ROOT / "results" / "m8" / "deck_index.json"
# hand-tuned lists with a measured fair win rate vs the round-6 meta mix
KNOWN = [
    {"file": "decks-extra/bbg-tuned.txt", "win_rate": 53.8, "note": "tuned BBG (M7 counter study)"},
]
DECK_DIRS = ["results/m7/round6/gauntlet", "decks-extra", "decks-m7", "decks-winners"]


def key(titles):
    return "|".join(sorted(titles))


def deck_legends(path, db):
    d = parse_file(str(path), db)
    return [db.cards[i].title for i in d.legends] if len(d.legends) == 3 else None


def meta_names():
    return {p.stem for p in (META / "gauntlet").glob("*.txt")}


def ladder_names():
    return {p.stem for p in LADDER.glob("*.txt")}


def better(e, old):
    """True if entry e should replace old: ladder build > ladder test (fewer games) > old meta, then win rate."""
    def rank(x):
        if x["meta"] != "ladder":
            return 0, x["win_rate"]
        return {"full build": 3, "ladder test": 2}.get(x["source"], 1), x["win_rate"]
    return old is None or rank(e) > rank(old)


def from_builds(db, idx):
    want = {"old": meta_names(), "ladder": ladder_names()}
    for rep in sorted((ROOT / "results").glob("build-*/report.md")):
        txt = rep.read_text(encoding="utf-8")
        fair = re.search(r"\*\*Fair win rate.*?: ([\d.]+)%\*\*", txt)
        gl = re.search(r"^Gauntlet: (.+?) ·", txt, re.M)
        best = rep.parent / "best.txt"
        if not (fair and gl and best.exists()):
            continue
        names = {g.strip() for g in gl.group(1).split(",")}
        meta = next((m for m, w in want.items() if names == w), None)
        if not meta:
            continue  # scored against some other meta
        legs = deck_legends(best, db)
        if not legs:
            continue
        ci = re.search(r"\| [^|]+ \| [\d.]+% \| (\d+)%–(\d+)% \|", txt)
        e = {"source": "full build", "meta": meta, "win_rate": float(fair.group(1)), "file": best.relative_to(ROOT).as_posix(),
             "ci": f"{ci.group(1)}–{ci.group(2)}%" if ci else "", "folder": rep.parent.name, "legends": legs}
        k = key(legs)
        if better(e, idx.get(k)):
            idx[k] = e


def from_ladder_test(db, idx):
    """Decks that played every ladder deck in a round robin: weighted win rate vs the ladder mix."""
    w = json.loads((LADDER / "weights.json").read_text(encoding="utf-8"))
    sc = {}
    for f in LADDER_RR:
        if not f.exists():
            continue
        for line in open(f, encoding="utf-8-sig"):
            r = json.loads(line)
            for me, op, s in ((r["a"], r["b"], r["score_a"]), (r["b"], r["a"], 1 - r["score_a"])):
                t = sc.setdefault((me, op), [0.0, 0])
                t[0] += s
                t[1] += 1
    for d in sorted({d for d, _ in sc}):
        got = [(wo, sc[d, o]) for o, wo in w.items() if o != d and (d, o) in sc]
        if sum(wo for wo, _ in got) < 0.9 * sum(v for o, v in w.items() if o != d):
            continue  # did not meet most of the ladder
        sw = sum(wo for wo, _ in got)
        rate = sum(wo * s / n for wo, (s, n) in got) / sw
        games = sum(n for _, (s, n) in got)
        p = next((ROOT / dd / f"{d}.txt" for dd in ["decks-ladder", "decks-ours-m8", *DECK_DIRS]
                  if (ROOT / dd / f"{d}.txt").exists()), None)
        legs = deck_legends(p, db) if p else None
        if not legs:
            continue
        e = {"source": "ladder test", "meta": "ladder", "win_rate": round(100 * rate, 1),
             "file": p.relative_to(ROOT).as_posix(), "ci": "", "games": games, "legends": legs}
        k = key(legs)
        if better(e, idx.get(k)):
            idx[k] = e


def from_known(db, idx):
    for kn in KNOWN:
        p = ROOT / kn["file"]
        legs = deck_legends(p, db) if p.exists() else None
        if not legs:
            continue
        k = key(legs)
        e = {"source": "tuned list", "meta": "old", "win_rate": kn["win_rate"], "file": kn["file"], "ci": "",
             "note": kn["note"], "legends": legs}
        if better(e, idx.get(k)):
            idx[k] = e


def find_ref(name):
    for d in DECK_DIRS:
        p = ROOT / d / f"{name}.txt"
        if p.exists():
            return p
    return None


def from_screen(db, idx, f=ROOT / "results" / "m8" / "screen" / "trios.csv", meta="old"):
    if not f.exists():
        return
    legal = [l for l in db.legends() if l.legal]
    import build  # noqa: E402  (for short names)
    col = lambda l: str(l.color)[0].upper()  # noqa: E731
    by_short = {}
    for l in legal:
        by_short.setdefault(build.short(l), []).append(l)
    for r in csv.DictReader(f.open(encoding="utf-8")):
        opts = [[l for s2, ls in by_short.items() if s2 == s or s2.startswith(s + "-") for l in ls]
                for s in r["trio"].split("+")]
        hits = [c for c in itertools.product(*opts)
                if sorted(col(x) for x in c) == sorted(r["pattern"])]
        if len(hits) != 1:
            continue
        legs = [l.title for l in hits[0]]
        k = key(legs)
        if meta == "old" and k in idx:
            continue
        deck = r["deck"].split("~", 1)[1]
        p = Path(r["file"])
        p = p if p.is_absolute() else ROOT / p
        if not p.exists() and deck.startswith("ref-"):
            p = find_ref(deck[4:])
        if not p or not p.exists():
            continue
        e = {"source": "quick screen", "meta": meta, "win_rate": round(100 * float(r["win_rate"]), 1),
             "file": p.relative_to(ROOT).as_posix(), "ci": "", "games": int(r["games"]), "legends": legs}
        if better(e, idx.get(k)):
            idx[k] = e


def build_index():
    db = default_db()
    idx = {}
    from_builds(db, idx)
    from_ladder_test(db, idx)
    from_known(db, idx)
    from_screen(db, idx, ROOT / "results" / "m9" / "screen" / "trios.csv", "ladder")  # M9 ladder screen
    from_screen(db, idx)
    return idx


def lookup(idx, titles):
    return idx.get(key(titles))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", nargs=3, metavar="LEGEND")
    a = ap.parse_args()
    idx = build_index()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(idx, indent=1, ensure_ascii=False), encoding="utf-8")
    by = {}
    for e in idx.values():
        s = f"{e['source']} ({e['meta']} meta)"
        by[s] = by.get(s, 0) + 1
    print(f"wrote {OUT.relative_to(ROOT)}: {len(idx)} trios ({', '.join(f'{n} {s}' for s, n in by.items())})")
    top = sorted((e for e in idx.values() if e["meta"] == "ladder"), key=lambda e: -e["win_rate"])[:12]
    print("best vs the ChoomBattler ladder:")
    for e in top:
        print(f"  {e['win_rate']:5.1f}%  {e['source']:11}  {' / '.join(e['legends'])}")
    if a.show:
        sys.path.insert(0, str(ROOT / "harness"))
        import build  # noqa: E402
        db = default_db()
        titles = [build.find_legend(db, q).title for q in a.show]
        print(json.dumps(lookup(idx, titles), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
