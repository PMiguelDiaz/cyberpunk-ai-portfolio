"""M9 overnight: re-screen every Legend trio against the real ChoomBattler ladder, then full-build the best.

  1. python m8/screen.py --meta results/m9/ladder-meta --out results/m9/screen     (~3-4 h, resumable)
  2. pick the top N trios of results/m9/screen/trios.csv that have no ladder build yet -> m9/top_ladder.json
  3. python m8/build_top.py --list m9/top_ladder.json --decks decks-ladder ... --tag ladder  (~15 min each)
  4. python tools/deck_index.py  (Deck Builder lookup + Top decks tab)

Every step skips finished work, so Ctrl+C and re-run to continue.

  python m9\\overnight.py [--top 30]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("CPBOT_ENGINE") or str(ROOT.parent / "cyberpunktcg_bott_trainer"))
META = "results/m9/ladder-meta"
SCREEN = ROOT / "results" / "m9" / "screen"


def sh(cmd):
    print("\n> " + " ".join(cmd[1:]), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        sys.exit(f"step failed ({r.returncode}): {' '.join(cmd[1:3])}")


def pick(n):
    from cpbot import default_db
    from cpbot.decklist import parse_file
    db = default_db()
    built = set()
    for rep in ROOT.glob("results/build-*-ladder/report.md"):
        best = rep.parent / "best.txt"
        if best.exists():
            d = parse_file(str(best), db)
            built.add(tuple(sorted(db.cards[i].title for i in d.legends)))
    out = []
    for r in csv.DictReader((SCREEN / "trios.csv").open(encoding="utf-8")):  # already ranked best first
        p = Path(r["file"])
        p = p if p.is_absolute() else ROOT / p
        if not p.exists():
            continue
        d = parse_file(str(p), db)
        legs = sorted(db.cards[i].title for i in d.legends)
        if len(legs) != 3 or tuple(legs) in built:
            continue
        out.append({"rank": len(out) + 1, "name": r["trio"].replace("+", "-") + "-" + r["pattern"].lower(),
                    "pattern": r["pattern"], "screen": float(r["win_rate"]), "legends": legs, "from": p.relative_to(ROOT).as_posix()})
        built.add(tuple(legs))
        if len(out) == n:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    py = sys.executable
    t0 = time.time()
    sh([py, "-u", "m8/screen.py", "--meta", META, "--out", str(SCREEN), "--procs", str(a.procs)])
    print(f"\n[overnight] screen done after {(time.time() - t0) / 3600:.1f} h", flush=True)
    lst = ROOT / "m9" / "top_ladder.json"
    if not lst.exists():
        lst.write_text(json.dumps(pick(a.top), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[overnight] building {len(json.loads(lst.read_text(encoding='utf-8')))} trios from {lst.name}", flush=True)
    sh([py, "-u", "m8/build_top.py", "--list", str(lst), "--decks", "decks-ladder",
        "--weights", "decks-ladder/weights.json", "--tag", "ladder", "--procs", str(a.procs)])
    sh([py, "-u", "tools/deck_index.py"])
    print(f"\n[overnight] all done in {(time.time() - t0) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
