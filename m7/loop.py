"""M7: let the meta evolve.

Each round:
  1. Round robin: every deck in the pool plays every other (only missing games are played).
  2. Meta mix: m7/meta.py solves the matchup table (results/m7/round<N>/report.md).
  3. Counters: the deck builder plays against that mix (weighted), for
       - the top archetypes of the mix ("improve": start from their best list and adapt it), and
       - a few Legend pairs from a rotating list ("core": every legal third Legend is tried),
     so both the meta decks and new ideas get a chance.
  4. New decks that do well enough against the mix join the pool, and the next round starts.

Resumable: every step skips work already done. Stop with Ctrl+C; run the same command to continue.
Progress summary: results/m7/progress.md.

    python m7/loop.py --rounds 3

Needs CPBOT_ENGINE, the Rust module and the M5 network (CPAI_NET or m5/nets/round0/net.pt).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "harness"))
os.environ.setdefault("CPBOT_RUST", "1")

# Legend pairs to explore, in order; each round takes the next few (wrapping around).
CORES = [
    ("saburo arasaka", "adam smasher - ender"),
    ("v - corporate exile", "river ward"),
    ("dexter deshawn - off the grid", "v - streetkid"),
    ("goro takemura - hands", "hanako arasaka - daughter"),
    ("royce - psycho", "river ward"),
    ("panam palmer - nomad", "river ward"),
    ("johnny silverhand - rocking", "river ward"),
    ("kerry eurodyne", "adam smasher - ender"),
    ("judy", "jackie welles - pour"),
    ("dum dum", "river ward"),
    ("rogue", "river ward"),
    ("goro takemura - vengeful", "v - streetkid"),
    ("yorinobu arasaka - embracing", "goro takemura - hands"),
    ("evelyn parker", "dexter deshawn - off the grid"),
    ("wakako", "alt cunningham - soulkiller"),
]


def sh(cmd):
    print("\n> " + " ".join(f'"{c}"' if " " in c else c for c in cmd[1:]), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"step failed (exit code {r.returncode}): {' '.join(cmd[1:3])}")


def fair_rate(report: Path):
    """Deep-check win rate of the best AI-built deck (not a human reference list in the same build)."""
    if not report.exists():
        return None
    txt = report.read_text(encoding="utf-8")
    best_ai = report.parent / "best-ai.txt"
    if best_ai.exists():
        name = best_ai.read_text(encoding="utf-8").splitlines()[0].split(": ", 1)[-1].strip()
        m = re.search(r"^\| " + re.escape(name) + r" \| ([\d.]+)% \|", txt, re.M)
        if m:
            return float(m.group(1)) / 100
    m = re.search(r"\*\*Fair win rate vs .*?: ([\d.]+)%\*\*", txt)
    return float(m.group(1)) / 100 if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default="decks-m7", help="folder of decklists; new decks are added here")
    ap.add_argument("--results", default="results/m7-pool.jsonl", help="round-robin results of the pool")
    ap.add_argument("--out", default="results/m7")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--pilot", default="netsearch:16", help="pilot for the round robin and the builders' final checks")
    ap.add_argument("--pairs", type=int, default=20, help="pairs (2 games each) per matchup in the round robin")
    ap.add_argument("--improve", type=int, default=2, help="top archetypes of the mix to adapt each round")
    ap.add_argument("--cores", type=int, default=2, help="Legend pairs to explore each round")
    ap.add_argument("--generations", type=int, default=4, help="generations per build")
    ap.add_argument("--add-at", type=float, default=0.48,
                    help="a new deck joins the pool if its fair win rate vs the mix is at least this")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--build-extra", default="", help="extra build.py arguments, e.g. \"--children 8\" (for tests)")
    a = ap.parse_args()

    from gauntlet import ENGINE, load_decks  # noqa: F401
    from cpbot import default_db
    db = default_db()
    py = sys.executable
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.md"
    if not progress.exists():
        progress.write_text("# M7 progress\n", encoding="utf-8")

    for r in range(a.rounds + 1):
        rdir = out / f"round{r}"
        if r < a.rounds and (out / f"round{r + 1}" / "report.md").exists():
            print(f"(round {r} already finished: skipped)", flush=True)
            continue
        print(f"\n===== M7 round {r} =====", flush=True)
        # 1. round robin of the pool
        sh([py, "-u", "harness/gauntlet.py", "run", "--decks", a.pool, "--pilot", a.pilot, "--pairs", str(a.pairs),
            "--procs", str(a.procs), "--out", a.results])
        # 2. meta mix
        sh([py, "-u", "m7/meta.py", "--results", a.results, "--decks", a.pool, "--pilot", a.pilot, "--out", str(rdir)])
        if r == a.rounds:
            print(f"\nDone: final meta report {rdir / 'report.md'}; progress in {progress}")
            break
        weights = json.loads((rdir / "weights.json").read_text(encoding="utf-8"))
        pool = load_decks([a.pool])

        # 3. candidates
        jobs = []
        by_trio = defaultdict(float)
        best_of = {}
        for name, w in weights.items():
            t = tuple(sorted(pool[name].legends))
            by_trio[t] += w
            if t not in best_of or w > weights[best_of[t]]:
                best_of[t] = name
        for t, _ in sorted(by_trio.items(), key=lambda kv: -kv[1])[:a.improve]:
            src = best_of[t]
            legs = [db.cards[i].title for i in pool[src].legends]
            jobs.append((f"improve-{src}", ["--legends", *legs, "--from", str(Path(a.pool) / f"{src}.txt"),
                                            "--ref", str(Path(a.pool) / f"{src}.txt")]))
        for i in range(a.cores):
            c1, c2 = CORES[(r * a.cores + i) % len(CORES)]
            slug = re.sub(r"[^a-z0-9]+", "-", f"{c1}+{c2}").strip("-")
            jobs.append((f"core-{slug}", ["--core", c1, c2]))

        added = []
        lines = [f"\n## Round {r}", "", "Meta mix (top): " + ", ".join(f"{k} {v:.0%}" for k, v in list(weights.items())[:6]), "",
                 "| Build | Best deck | Fair win rate vs the mix | Joins the pool |", "|---|---|---|---|"]
        for tag, args in jobs:
            bdir = rdir / f"build-{tag}"
            if fair_rate(bdir / "report.md") is None:
                t0 = time.time()
                sh([py, "-u", "harness/build.py", *args, "--decks", str(rdir / "gauntlet"),
                    "--weights", str(rdir / "weights.json"), "--pilot", "net", "--deep-pilot", a.pilot,
                    "--recheck-pilot", a.pilot, "--generations", str(a.generations), "--procs", str(a.procs),
                    "--out", str(bdir), *a.build_extra.split()])
                print(f"  ({tag}: {(time.time() - t0) / 60:.0f} min)", flush=True)
            rate = fair_rate(bdir / "report.md")
            best = (bdir / "best-ai.txt").read_text(encoding="utf-8").splitlines()[0].split(": ", 1)[-1]
            new_name = f"m7r{r}-{tag}"[:90]
            joins = rate is not None and rate >= a.add_at
            if joins and not (Path(a.pool) / f"{new_name}.txt").exists():
                shutil.copy(bdir / "best-ai.txt", Path(a.pool) / f"{new_name}.txt")
                added.append(new_name)
            lines.append(f"| {tag} | {best} | {rate:.1%} | {'yes → ' + new_name if joins else 'no'} |")
        lines.append("")
        lines.append(f"Added to the pool: {', '.join(added) if added else 'none'}")
        if f"\n## Round {r}\n" not in progress.read_text(encoding="utf-8"):
            with open(progress, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
