"""M8 step 2: full builds of the top trios from the screen, one after another.

Reads m8/top_trios.json (written from results/m8/screen/trios.csv; see results/m8/build-plan.md) and runs
harness/build.py --legends for each trio against the M7 meta mix (net screening, netsearch:16 deep check).
Each build goes to results/build-<trio>-m8/. Finished builds (report.md present) are skipped, so Ctrl+C and
re-run to resume. ~25 min per trio on this PC.

  python m8\\build_top.py               (all trios in the list, in order)
  python m8\\build_top.py --first 8     (only the first 8: one evening)
  python m8\\build_top.py --plan        (print what would run)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", default=str(ROOT / "m8" / "top_trios.json"))
    ap.add_argument("--meta", default="results/m7/round6")
    ap.add_argument("--decks", default=None, help="gauntlet folder (default: <meta>/gauntlet)")
    ap.add_argument("--weights", default=None, help="meta mix (default: <meta>/weights.json)")
    ap.add_argument("--tag", default="m8", help="results go to results/build-<trio>-<tag>")
    ap.add_argument("--first", type=int, default=None, help="only the first N trios of the list")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()

    trios = json.loads(Path(a.list).read_text(encoding="utf-8"))[: a.first]
    t_all = time.time()
    for i, t in enumerate(trios, 1):
        label = t["name"]
        out = ROOT / "results" / f"build-{label}-{a.tag}"
        if (out / "report.md").exists():
            print(f"[{i}/{len(trios)}] {label}: done already", flush=True)
            continue
        cmd = [sys.executable, "-u", str(ROOT / "harness" / "build.py"), "--legends", *t["legends"],
               "--decks", a.decks or str(Path(a.meta) / "gauntlet"), "--weights", a.weights or str(Path(a.meta) / "weights.json"),
               "--pilot", "net", "--deep-pilot", "netsearch:16", "--procs", str(a.procs), "--out", str(out)]
        if t.get("from"):
            cmd += ["--from", t["from"], "--ref", t["from"]]
        if a.plan:
            print(f"[{i}/{len(trios)}] {label}  (screen {t['screen']:.1%})", flush=True)
            continue
        print(f"\n=== [{i}/{len(trios)}] {label} (screen {t['screen']:.1%}) ===", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode:
            print(f"[{i}/{len(trios)}] {label}: build.py exited with {r.returncode} (skipped)", flush=True)
        else:
            print(f"[{i}/{len(trios)}] {label}: {(time.time() - t0) / 60:.0f} min", flush=True)
    if not a.plan:
        print(f"\nall done in {(time.time() - t_all) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
