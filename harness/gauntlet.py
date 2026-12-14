"""M1 benchmark harness: seeded, paired, resumable deck-vs-deck matchups.

    # round robin over every deck in a folder
    python harness/gauntlet.py run --decks decks/ --pilot ismcts:50 --pairs 20 --procs 2 --out results/rr.jsonl

    # report (win-rate matrix with 95% Wilson intervals, seat advantage, field average)
    python harness/gauntlet.py report --results results/rr.jsonl --md results/rr.md

    # compare two candidate decks against a gauntlet, paired by seed
    python harness/gauntlet.py compare --x cand1.txt --y cand2.txt --decks decks/ --pilot ismcts:50 --pairs 20

Design
- One "pair" = two games with the same seed and the seats swapped, so neither deck
  gains from going first or from a lucky shuffle. Within a pair both games share the
  seed (common random numbers), which cuts variance when comparing decks.
- Every game is appended as one JSON line. Re-running the same command skips games
  already in the file, so a run can be stopped and resumed or extended with --pairs.
- The pilot is the same agent spec for both sides (default ismcts:50), so differences
  come from the decks, not the pilots.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ENGINE = os.environ.get("CPBOT_ENGINE") or str(Path(__file__).resolve().parent.parent.parent / "cyberpunktcg_bott_trainer")
sys.path.insert(0, ENGINE)

from cpbot import Game, default_db  # noqa: E402
from cpbot.agents import EagerRandomAgent, RandomAgent  # noqa: E402
from cpbot.decklist import parse_file  # noqa: E402
from cpbot.search import ISMCTSAgent  # noqa: E402

# CPBOT_RUST=1: play games with the Rust port (cprust module, built from ../cprust with
# maturin). Same games move for move, ~18x faster. Decklists, results and everything else
# stay in Python; pilots Rust can't reproduce (time-limited search "s=") fall back to Python.
RUST = os.environ.get("CPBOT_RUST") == "1"
if RUST:
    import cprust  # noqa: E402
    RUST_DATA = str(Path(ENGINE) / "data")


# ------------------------------------------------------------------ agents / decks

def make_agent(spec: str, seed: int):
    """random | eager | ismcts[:iterations][:key=value,...]  (keys: it, d, s, c, v)"""
    name, *args = spec.split(":")
    if name == "random":
        return RandomAgent(seed)
    if name == "eager":
        return EagerRandomAgent(seed)
    if name == "ismcts":
        kw = {}
        for tok in ",".join(args).split(","):
            if not tok:
                continue
            if "=" not in tok:
                kw["iterations"] = int(tok)
                continue
            k, v = tok.split("=")
            key = {"it": "iterations", "d": "rollout_depth", "s": "seconds", "c": "c", "v": "value_fn"}[k]
            kw[key] = v if key == "value_fn" else (float(v) if key in ("seconds", "c") else int(v))
        return ISMCTSAgent(seed=seed, **kw)
    raise ValueError(spec)


def load_decks(paths: list[str]) -> dict[str, object]:
    """Deck name (file stem) -> engine deck. Accepts files and folders."""
    files: list[Path] = []
    for p in paths:
        p = Path(p)
        files += sorted(p.glob("*.txt")) if p.is_dir() else [p]
    out = {}
    for f in files:
        dl = parse_file(str(f))
        if dl.errors():
            sys.exit(f"{f} is not legal: {dl.errors()}")
        out[f.stem] = dl.deck
    return out


# ------------------------------------------------------------------ playing

_DECKS: dict = {}
_DB = None


def _init(decks):
    global _DECKS, _DB
    _DECKS, _DB = decks, default_db()


def play_one(job):
    """job = (deck_a, deck_b, seed, a_seat, pilot[, pilot_a, pilot_b]). Returns one result record.
    `pilot` is the label used for grouping/resuming; pilot_a / pilot_b (default: pilot)
    are the agent specs actually used by deck a and deck b."""
    a, b, seed, a_seat, pilot, *spec = job
    pa, pb = spec if spec else (pilot, pilot)
    seats = [_DECKS[a], _DECKS[b]] if a_seat == 0 else [_DECKS[b], _DECKS[a]]
    t = time.time()
    seat_specs = [pa, pb] if a_seat == 0 else [pb, pa]
    rust = RUST and all(cprust.supports(s) for s in seat_specs)
    if rust:
        r = cprust.play_game(RUST_DATA, seats[0].legends, seats[0].main, seats[1].legends, seats[1].main,
                             seed, seat_specs[0], seat_specs[1], seed * 7 + 1, seed * 7 + 2)
        winner, first, turns, end, decisions = (r["winner"], r["first_player"], r["turn_no"],
                                                r["end_reason"], r["decisions"])
    else:
        g = Game(seats[0], seats[1], seed=seed, db=_DB)
        agents = [make_agent(seat_specs[0], seed * 7 + 1), make_agent(seat_specs[1], seed * 7 + 2)]
        decisions = 0
        while not g.over:
            g.step(agents[g.current_player].act(g))
            decisions += 1
        winner, first, turns, end = g.winner, g.first_player, g.turn_no, g.end_reason
    if winner == "draw":
        score = 0.5
    else:
        score = float(winner == a_seat)
    rec = {"a": a, "b": b, "seed": seed, "a_seat": a_seat, "pilot": pilot,
           "pilot_a": pa, "pilot_b": pb,
           "score_a": score, "a_went_first": first == a_seat,
           "turns": turns, "end": end, "decisions": decisions,
           "secs": round(time.time() - t, 2)}
    if rust:
        rec["engine"] = "rust"
    return rec


def key(r):
    return (r["a"], r["b"], r["seed"], r["a_seat"], r["pilot"])


def read_results(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _is_net(spec) -> bool:
    return spec == "net" or str(spec).startswith("netsearch:")


def run_jobs(jobs, decks, out, procs):
    done = {key(r) for r in read_results(out)}
    todo = [j for j in jobs if (j[0], j[1], j[2], j[3], j[4]) not in done]
    print(f"{len(jobs)} games requested, {len(jobs) - len(todo)} already done, {len(todo)} to play"
          + (" [engine: Rust]" if RUST else ""), flush=True)
    if not todo:
        return
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    net_jobs = [j for j in todo if any(_is_net(s) for s in ([j[4]] + list(j[5:])))]
    if net_jobs:
        # network pilots ("net", "netsearch:N"): played by m5/netplay.py, many games per process
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m5"))
        from netplay import run_jobs_net
        run_jobs_net(net_jobs, decks, out, procs, RUST_DATA)
        todo = [j for j in todo if j not in net_jobs]
        if not todo:
            return
    t0 = time.time()
    with Pool(procs, initializer=_init, initargs=(decks,)) as pool, open(out, "a") as f:
        for i, rec in enumerate(pool.imap_unordered(play_one, todo), 1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % max(1, len(todo) // 20) == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)} games, {el:.0f}s elapsed, ~{el / i * (len(todo) - i):.0f}s left", flush=True)


def pair_jobs(a, b, pairs, pilot, seed0=0):
    """Both seat orders for each seed. Canonical order a<b is not required."""
    return [(a, b, seed0 + i, s, pilot) for i in range(pairs) for s in (0, 1)]


# ------------------------------------------------------------------ statistics

def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def matrix(results, pilot=None):
    """(row deck, col deck) -> [score sum for row, games]. Folds both directions."""
    m: dict[tuple, list] = {}
    for r in results:
        if pilot and r["pilot"] != pilot:
            continue
        for row, col, s in ((r["a"], r["b"], r["score_a"]), (r["b"], r["a"], 1 - r["score_a"])):
            cell = m.setdefault((row, col), [0.0, 0])
            cell[0] += s
            cell[1] += 1
    return m


def report(results, pilot=None) -> str:
    m = matrix(results, pilot)
    decks = sorted({k[0] for k in m})
    lines = []
    pilots = sorted({r["pilot"] for r in results})
    lines.append(f"Pilot: {pilot or ', '.join(pilots)} · games: {len(results)}")
    # field average (unweighted mean of matchup win rates, mirrors excluded)
    rows = []
    for d in decks:
        cells = [m[(d, o)] for o in decks if o != d and (d, o) in m]
        if not cells:
            continue
        k = sum(c[0] for c in cells)
        n = sum(c[1] for c in cells)
        mean = sum(c[0] / c[1] for c in cells) / len(cells)
        lo, hi = wilson(k, n)
        rows.append((mean, d, n, lo, hi))
    rows.sort(reverse=True)
    lines.append("\n## Field average (mean of matchup win rates)\n")
    lines.append("| Deck | Win rate | 95% CI (pooled) | Games |\n|---|---|---|---|")
    for mean, d, n, lo, hi in rows:
        lines.append(f"| {d} | {mean:.1%} | {lo:.0%}–{hi:.0%} | {n} |")
    order = [d for _, d, *_ in rows]
    lines.append("\n## Matchup matrix (row deck's win rate vs column deck)\n")
    lines.append("| | " + " | ".join(order) + " |\n|---|" + "---|" * len(order))
    for r in order:
        cells = []
        for c in order:
            if r == c or (r, c) not in m:
                cells.append("—")
                continue
            k, n = m[(r, c)]
            lo, hi = wilson(k, n)
            cells.append(f"{k / n:.0%} ({lo:.0%}–{hi:.0%}, n={n})")
        lines.append(f"| **{r}** | " + " | ".join(cells) + " |")
    first = [r for r in results if (not pilot or r["pilot"] == pilot) and r["score_a"] != 0.5]
    if first:
        fw = sum((r["score_a"] == 1) == r["a_went_first"] for r in first)
        lo, hi = wilson(fw, len(first))
        lines.append(f"\nFirst player wins {fw / len(first):.1%} ({lo:.0%}–{hi:.0%}) of {len(first)} decided games.")
    draws = sum(r["score_a"] == 0.5 for r in results)
    turns = sorted(r["turns"] for r in results)
    if turns:
        lines.append(f"Draws: {draws}. Median game length: {turns[len(turns) // 2]} turns.")
    return "\n".join(lines)


def paired_compare(results, x, y, pilot):
    """x and y each played the same gauntlet decks with the same seeds and seats.
    Returns mean difference in score (x - y) with a 95% CI over paired games."""
    sx = {(r["b"], r["seed"], r["a_seat"]): r["score_a"] for r in results if r["a"] == x and r["pilot"] == pilot}
    sy = {(r["b"], r["seed"], r["a_seat"]): r["score_a"] for r in results if r["a"] == y and r["pilot"] == pilot}
    common = sorted(set(sx) & set(sy))
    d = [sx[k] - sy[k] for k in common]
    n = len(d)
    if n < 2:
        return None
    mean = sum(d) / n
    var = sum((v - mean) ** 2 for v in d) / (n - 1)
    half = 1.96 * math.sqrt(var / n)
    return mean, mean - half, mean + half, n


def deck_scores(results, deck, pilot_label):
    """(opponent, seed, deck's seat) -> deck's score, from either side of the record."""
    out = {}
    for r in results:
        if r["pilot"] != pilot_label:
            continue
        if r["a"] == deck and r["b"] != deck:
            out[(r["b"], r["seed"], r["a_seat"])] = r["score_a"]
        elif r["b"] == deck and r["a"] != deck:
            out[(r["a"], r["seed"], 1 - r["a_seat"])] = 1 - r["score_a"]
    return out


def mean_ci(d):
    n = len(d)
    if n < 2:
        return None
    m = sum(d) / n
    var = sum((v - m) ** 2 for v in d) / (n - 1)
    h = 1.96 * math.sqrt(var / n)
    return m, m - h, m + h, n


def boost_report(boost_results, base_results, deck, boost_label, base_pilot) -> str:
    """How much does `deck` gain when only its own pilot thinks harder?
    Paired by (opponent, seed, seat) against the same games at the base setting."""
    hi = deck_scores(boost_results, deck, boost_label)
    lo = deck_scores(base_results, deck, base_pilot)
    common = sorted(set(hi) & set(lo))
    lines = [f"Deck: {deck} · boosted run: {boost_label} · baseline: {base_pilot}",
             f"Paired games (same opponent, seed and seat in both runs): {len(common)}", "",
             "| Opponent | Base win rate | Boosted win rate | Gain (95% CI) | n |", "|---|---|---|---|---|"]
    for opp in sorted({k[0] for k in common}):
        ks = [k for k in common if k[0] == opp]
        b = sum(lo[k] for k in ks) / len(ks)
        h = sum(hi[k] for k in ks) / len(ks)
        r = mean_ci([hi[k] - lo[k] for k in ks])
        ci = f"{r[0]:+.1%} ({r[1]:+.1%} to {r[2]:+.1%})" if r else "n/a"
        lines.append(f"| {opp} | {b:.1%} | {h:.1%} | {ci} | {len(ks)} |")
    r = mean_ci([hi[k] - lo[k] for k in common])
    if r:
        b = sum(lo[k] for k in common) / len(common)
        h = sum(hi[k] for k in common) / len(common)
        lines.append(f"| **all** | {b:.1%} | {h:.1%} | **{r[0]:+.1%} ({r[1]:+.1%} to {r[2]:+.1%})** | {r[3]} |")
    elif not common:
        lines.append("\nNo paired games found. Use the same --pairs (or fewer) and the same --base as the baseline run.")
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="round robin over the given decks")
    r.add_argument("--decks", nargs="+", required=True)
    r.add_argument("--pilot", default="ismcts:50")
    r.add_argument("--pairs", type=int, default=20)
    r.add_argument("--procs", type=int, default=os.cpu_count())
    r.add_argument("--out", required=True)
    r.add_argument("--mirrors", action="store_true", help="also play each deck against itself")
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    p.add_argument("--pilot", default=None)
    p.add_argument("--md", default=None)
    c = sub.add_parser("compare", help="two candidate decks vs the same gauntlet, paired by seed")
    c.add_argument("--x", required=True)
    c.add_argument("--y", required=True)
    c.add_argument("--decks", nargs="+", required=True)
    c.add_argument("--pilot", default="ismcts:50")
    c.add_argument("--pairs", type=int, default=20)
    c.add_argument("--procs", type=int, default=os.cpu_count())
    c.add_argument("--out", default="results/compare.jsonl")
    bo = sub.add_parser("boost", help="one deck's pilot thinks harder; everyone else stays at the base setting")
    bo.add_argument("--deck", required=True, help="deck file name without .txt, e.g. bbg-control")
    bo.add_argument("--decks", nargs="+", required=True)
    bo.add_argument("--boost", default="ismcts:600", help="pilot for the boosted deck")
    bo.add_argument("--base", default="ismcts:150", help="pilot for every opponent (match your baseline run)")
    bo.add_argument("--pairs", type=int, default=50)
    bo.add_argument("--procs", type=int, default=os.cpu_count())
    bo.add_argument("--out", required=True)
    bo.add_argument("--baseline", default=None, help="results file of the normal run at --base, for the paired gain")
    bo.add_argument("--md", default=None)
    a = ap.parse_args()

    if a.cmd == "boost":
        decks = load_decks(a.decks)
        if a.deck not in decks:
            sys.exit(f"{a.deck} not found; decks are: {', '.join(sorted(decks))}")
        label = f"{a.deck}@{a.boost}|rest@{a.base}"
        jobs = []
        # keep the same (a, b) orientation as the round robin so seeds and seats line up with the baseline
        for opp in sorted(decks):
            if opp == a.deck:
                continue
            x, y = sorted((a.deck, opp))
            pa, pb = (a.boost, a.base) if x == a.deck else (a.base, a.boost)
            jobs += [(x, y, i, s, label, pa, pb) for i in range(a.pairs) for s in (0, 1)]
        run_jobs(jobs, decks, a.out, a.procs)
        if a.baseline:
            text = boost_report(read_results(a.out), read_results(a.baseline), a.deck, label, a.base)
            print(text)
            if a.md:
                Path(a.md).write_text(text + "\n")
        return

    if a.cmd == "run":
        decks = load_decks(a.decks)
        names = sorted(decks)
        combos = list(itertools.combinations(names, 2)) + ([(n, n) for n in names] if a.mirrors else [])
        jobs = [j for x, y in combos for j in pair_jobs(x, y, a.pairs, a.pilot)]
        run_jobs(jobs, decks, a.out, a.procs)
        print(report(read_results(a.out), a.pilot))
    elif a.cmd == "report":
        text = report(read_results(a.results), a.pilot)
        print(text)
        if a.md:
            Path(a.md).write_text(text + "\n")
    elif a.cmd == "compare":
        gauntlet = load_decks(a.decks)
        cand = load_decks([a.x, a.y])
        x, y = Path(a.x).stem, Path(a.y).stem
        decks = {**gauntlet, **cand}
        jobs = [j for cnd in (x, y) for g in sorted(gauntlet) if g not in (x, y)
                for j in pair_jobs(cnd, g, a.pairs, a.pilot)]
        run_jobs(jobs, decks, a.out, a.procs)
        res = paired_compare(read_results(a.out), x, y, a.pilot)
        if res:
            mean, lo, hi, n = res
            verdict = "x better" if lo > 0 else "y better" if hi < 0 else "no significant difference"
            print(f"{x} minus {y}: {mean:+.1%} (95% CI {lo:+.1%} to {hi:+.1%}) over {n} paired games → {verdict}")


if __name__ == "__main__":
    main()
