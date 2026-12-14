"""M9: score decks against the real ChoomBattler ladder mix (decks-ladder/weights.json).

  python m9\\ladder_score.py --results results\\m9\\ladder-rr.jsonl [--md results\\m9\\ladder-score.md]

For every deck in the results: its win rate vs the ladder mix (weighted by field share; mirrors left out).
For the ladder decks it also prints the win rate ChoomBattler reports, so you can see how well our
simulator agrees with real games (the "calibration" check).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LADDER = ROOT / "decks-ladder"


def site_rate(name):
    f = LADDER / f"{name}.txt"
    if not f.exists():
        return None
    m = re.search(r": ([\d.]+)% win rate", f.read_text(encoding="utf-8").splitlines()[0])
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--weights", default=str(LADDER / "weights.json"))
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    w = json.loads(Path(a.weights).read_text(encoding="utf-8"))
    sc = defaultdict(lambda: [0.0, 0])  # (deck, opp) -> [score, games]
    first = [0.0, 0]
    for f in a.results:
        for line in open(f, encoding="utf-8-sig"):
            r = json.loads(line)
            for me, op, s in ((r["a"], r["b"], r["score_a"]), (r["b"], r["a"], 1 - r["score_a"])):
                sc[me, op][0] += s
                sc[me, op][1] += 1
            fw = r["score_a"] if r["a_went_first"] else 1 - r["score_a"]
            first[0] += fw
            first[1] += 1
    decks = sorted({d for d, _ in sc})
    rows = []
    for d in decks:
        tot = sw = 0.0
        var = 0.0
        for o, wo in w.items():
            if o == d or (d, o) not in sc:
                continue
            s, n = sc[d, o]
            p = s / n
            tot += wo * p
            sw += wo
            var += wo * wo * p * (1 - p) / n
        if sw == 0:
            continue
        rate = tot / sw
        se = math.sqrt(var) / sw
        rows.append((rate, se, d))
    rows.sort(reverse=True)
    out = ["# Win rate vs the ChoomBattler ladder mix (our simulator, netsearch:16 both sides)", "",
           f"Going first wins {100 * first[0] / max(first[1], 1):.1f}% here (ChoomBattler ladder: 59.4%).", "",
           "| # | Deck | Our sim vs ladder mix | ±95% | ChoomBattler real win rate |", "|---|---|---|---|---|"]
    for i, (rate, se, d) in enumerate(rows, 1):
        sr = site_rate(d)
        out.append(f"| {i} | {d} | {100 * rate:.1f}% | {196 * se:.1f} | {f'{sr:.1f}%' if sr else '–'} |")
    txt = "\n".join(out)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
