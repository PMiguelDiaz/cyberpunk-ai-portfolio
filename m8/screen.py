"""M8 step 1: screen every legal Legend trio against the meta, cheaply.

For each of the 20 colour patterns (RRR ... YYY, 2,850 trios in all) runs harness/build.py --colors:
2 generated decks per trio, played with the fast network-only pilot ("net") against the meta mix,
halving rounds 2,5,20 pairs (the best third goes on each round), no evolution; then the best 4 of the
pattern are re-checked at netsearch:16 and the best 2 deep-checked at netsearch:16.
Patterns already finished (report.md present) are skipped, so Ctrl+C and re-run to resume.

Then writes results/m8/screen/summary.md (+ trios.csv): every trio ranked by its best deck's win rate
vs the mix at "net" (shrunk toward 50% for decks with few games), and each pattern's re-checked winner.
The top trios are the ones worth full builds (step 2).

  python m8\\screen.py                     (all 20 patterns, ~5-7 h)
  python m8\\screen.py --only GBY RGB      (some patterns)
  python m8\\screen.py --summary           (just rebuild the summary)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = ["".join(p) for p in itertools.combinations_with_replacement("RGBY", 3)]
SHRINK = 16  # pseudo-games at 50% added to every deck's record when ranking


def run_pattern(p, a):
    out = Path(a.out) / f"colors-{p}"
    if (out / "report.md").exists():
        print(f"{p}: done already", flush=True)
        return
    cmd = [sys.executable, "-u", str(ROOT / "harness" / "build.py"), "--colors", p,
           "--decks", str(Path(a.meta) / "gauntlet"), "--weights", str(Path(a.meta) / "weights.json"),
           "--pilot", "net", "--rounds", "2,5,20", "--generations", "0",
           "--recheck", "4", "--recheck-pilot", "netsearch:16", "--recheck-pairs", "20",
           "--finalists", "2", "--deep-pilot", "netsearch:16", "--deep-pairs", "30",
           "--procs", str(a.procs), "--out", str(out)]
    print(f"\n=== {p} ===", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        print(f"{p}: build.py exited with {r.returncode} (skipped)", flush=True)
    else:
        print(f"{p}: {(time.time() - t0) / 60:.0f} min", flush=True)


def fair_line(report):
    for line in report.read_text(encoding="utf-8").splitlines():
        if line.startswith("**Fair win rate"):
            return line.split(":")[-1].split("**")[0].strip(" *")
    return ""


def best_line(report):
    for line in report.read_text(encoding="utf-8").splitlines():
        if line.startswith("**Best deck:"):
            return line.split(":", 1)[1].split("(")[0].strip(" *")
    return ""


def summary(a):
    weights = json.loads((Path(a.meta) / "weights.json").read_text(encoding="utf-8"))
    rows, pat_rows = [], []
    for p in PATTERNS:
        d = Path(a.out) / f"colors-{p}"
        g = d / "games.jsonl"
        if not g.exists():
            continue
        # per deck, per opponent: [points, games] at the screening pilot
        rec = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
        for line in g.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("pilot") != "net" or r["b"] not in weights:
                continue
            x = rec[r["a"]][r["b"]]
            x[0] += r["score_a"]
            x[1] += 1
        for deck, opp in rec.items():
            wsum = sum(weights[o] for o in opp)
            rate = sum(weights[o] * (pts / n) for o, (pts, n) in opp.items()) / wsum
            n = sum(n for _, n in opp.values())
            shrunk = (rate * n + 0.5 * SHRINK) / (n + SHRINK)
            rows.append({"pattern": p, "trio": deck.split("~")[0], "deck": deck, "games": n,
                         "win_rate": round(rate, 4), "ranked": round(shrunk, 4),
                         "file": str(d / "candidates" / f"{deck}.txt")})
        rep = d / "report.md"
        if rep.exists():
            pat_rows.append((p, best_line(rep), fair_line(rep)))
    best = {}
    for r in rows:
        k = (r["pattern"], r["trio"])  # a trio has one colour pattern; old names like "v" were shared
        if k not in best or r["ranked"] > best[k]["ranked"]:
            best[k] = r
    trios = sorted(best.values(), key=lambda r: -r["ranked"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trios.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trios[0].keys()) if trios else ["trio"])
        w.writeheader()
        w.writerows(trios)
    L = ["# M8 screen: every Legend trio vs the meta mix", "",
         f"Meta: {a.meta}. Patterns finished: {len(pat_rows)} of 20 · trios seen: {len(trios)} of 2,850.", "",
         "## Best trios (screening pilot \"net\"; ranked with a pull toward 50% for decks with few games)", "",
         "| # | Trio | Colours | Best deck | Games | Win rate vs mix |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(trios[:40], 1):
        L.append(f"| {i} | {r['trio']} | {r['pattern']} | {r['deck'].split('~')[1]} | {r['games']} | {r['win_rate']:.1%} |")
    L += ["", "## Each colour pattern's winner after the re-check (everyone at netsearch:16)", "",
          "| Colours | Best deck | Fair win rate vs mix |", "|---|---|---|"]
    for p, b, f in sorted(pat_rows, key=lambda x: -float(x[2].rstrip("%") or 0)):
        L.append(f"| {p} | {b} | {f} |")
    L += ["", "Screening win rates at \"net\" run a few points off netsearch:16 and are noisy below ~80 games;",
          "use this list to choose trios for full builds, not as final numbers."]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nwrote {out / 'summary.md'} and trios.csv ({len(trios)} trios)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", default="results/m7/round6", help="folder with gauntlet/ and weights.json")
    ap.add_argument("--out", default="results/m8/screen")
    ap.add_argument("--only", nargs="+", default=None, help="colour patterns to run, e.g. GBY RGB")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--summary", action="store_true", help="only rebuild the summary")
    a = ap.parse_args()
    os.chdir(ROOT)
    if not a.summary:
        order = [p for p in PATTERNS if not a.only or p in [x.upper() for x in a.only]]
        for p in order:
            run_pattern(p, a)
            summary(a)
    summary(a)


if __name__ == "__main__":
    main()
