"""M7: the balanced meta of a deck pool.

Reads gauntlet results (a round robin over a pool of decks), builds the matchup table and
solves it as a two-player zero-sum game. The answer is the **meta mix**: how often each deck
would be played if everyone picked decks as well as possible (a Nash equilibrium). No deck in
the pool beats the mix on average; the decks with weight are the real meta.

Also reports each deck's win rate against the mix (the best non-meta decks are the closest
counters), the mix by Legend trio, and how stable the mix is: the table is resampled from the
game results many times (bootstrap) and the mix solved again each time.

    python m7/meta.py --results results/m7-pool.jsonl --decks decks-m7 --pilot netsearch:16 --out results/m7/round0

Writes <out>/report.md, <out>/weights.json (the mix: deck -> weight, for build.py --weights)
and <out>/gauntlet/ (the decklists of the decks in the mix, for build.py --decks).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "harness"))


# ------------------------------------------------------------------ data

def load_table(results_path, names, pilot):
    """k[i, j] = points of deck i vs deck j (draw = 0.5), n[i, j] = games; both directions filled."""
    idx = {x: i for i, x in enumerate(names)}
    k = np.zeros((len(names), len(names)))
    n = np.zeros((len(names), len(names)))
    seen = set()
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("pilot") != pilot or r["a"] not in idx or r["b"] not in idx:
                continue
            key = (r["a"], r["b"], r["seed"], r["a_seat"]) if r["a"] < r["b"] else (r["b"], r["a"], r["seed"], 1 - r["a_seat"])
            if key in seen:  # the same game recorded from both sides counts once
                continue
            seen.add(key)
            i, j = idx[r["a"]], idx[r["b"]]
            k[i, j] += r["score_a"]
            k[j, i] += 1 - r["score_a"]
            n[i, j] += 1
            n[j, i] += 1
    return k, n


def win_matrix(k, n, prior=1.0):
    """Win rate table with a light pull toward 50% for thin cells; 0.5 on the diagonal and empty cells."""
    p = (k + prior) / (n + 2 * prior)
    np.fill_diagonal(p, 0.5)
    return p


# ------------------------------------------------------------------ solving

def solve_nash(p, iters=20000):
    """Symmetric zero-sum game with payoff p (row's win rate). Returns the mix x (maximin)."""
    A = p - 0.5
    m = A.shape[0]
    try:
        from scipy.optimize import linprog
        # maximise v s.t. (x^T A)_j >= v for all j, sum x = 1, x >= 0
        c = np.zeros(m + 1)
        c[-1] = -1
        A_ub = np.hstack([-A.T, np.ones((m, 1))])
        res = linprog(c, A_ub=A_ub, b_ub=np.zeros(m), A_eq=np.hstack([np.ones((1, m)), [[0]]]), b_eq=[1],
                      bounds=[(0, None)] * m + [(None, None)], method="highs")
        if res.success:
            x = np.clip(res.x[:m], 0, None)
            return x / x.sum()
    except Exception:  # noqa: BLE001  (no scipy: multiplicative weights below)
        pass
    x = np.ones(m) / m
    avg = np.zeros(m)
    eta = 0.5
    for t in range(1, iters + 1):
        g = A @ x                      # each pure deck's edge against the current mix
        x = x * np.exp(eta / math.sqrt(t) * g)
        x /= x.sum()
        avg += x
    return avg / avg.sum()


def exploitability(p, x):
    """How much the best single deck in the pool beats the mix by (0 = a true equilibrium)."""
    return float((p @ x).max() - 0.5)


# ------------------------------------------------------------------ helpers

def trio_of(name, decks, db):
    d = decks[name]
    return " / ".join(sorted(db.cards[i].title for i in d.legends))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True, help="gauntlet result files (JSONL)")
    ap.add_argument("--decks", nargs="+", required=True, help="the pool: decklist folders")
    ap.add_argument("--pilot", default="netsearch:16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-weight", type=float, default=0.02, help="decks under this share are dropped from weights.json")
    ap.add_argument("--max-decks", type=int, default=8, help="at most this many decks in weights.json (the builder's gauntlet)")
    ap.add_argument("--boot", type=int, default=200, help="bootstrap resamples for the stability check")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from gauntlet import ENGINE, load_decks, wilson  # noqa: F401
    from cpbot import default_db
    db = default_db()
    decks = load_decks(a.decks)
    names = sorted(decks)
    m = len(names)
    k = np.zeros((m, m))
    n = np.zeros((m, m))
    for rp in a.results:
        kk, nn = load_table(rp, names, a.pilot)
        k += kk
        n += nn
    off = ~np.eye(m, dtype=bool)
    missing = int(((n == 0) & off).sum() // 2)
    p = win_matrix(k, n)
    x = solve_nash(p)
    expl = exploitability(p, x)
    vs_mix = p @ x                     # each deck's win rate against the mix
    field = np.where(off, p, np.nan)
    field_avg = np.nanmean(field, axis=1)

    # bootstrap: resample each matchup's results, solve again
    rng = np.random.default_rng(a.seed)
    support = np.zeros(m)
    wsum = np.zeros(m)
    for _ in range(a.boot):
        rate = np.where(n > 0, k / np.maximum(n, 1), 0.5)
        kb = np.triu(rng.binomial(n.astype(int), np.clip(rate, 0, 1)), 1).astype(float)
        nb = np.triu(n, 1)
        kb = kb + (nb - kb).T        # mirror: j's points vs i = games - i's points
        nb = nb + nb.T
        xb = solve_nash(win_matrix(kb, nb))
        support += xb > 0.01
        wsum += xb
    support /= a.boot
    wmean = wsum / a.boot

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # the builder plays against the resample-averaged mix: steadier than the exact solution, which
    # can hinge on a few lucky games
    keep = {names[i]: float(wmean[i]) for i in range(m) if wmean[i] >= a.min_weight}
    keep = dict(sorted(keep.items(), key=lambda t: -t[1])[:a.max_decks])
    tot = sum(keep.values())
    keep = {kk: v / tot for kk, v in sorted(keep.items(), key=lambda t: -t[1])}
    (out / "weights.json").write_text(json.dumps(keep, indent=1), encoding="utf-8")
    gdir = out / "gauntlet"
    if gdir.exists():
        shutil.rmtree(gdir)
    gdir.mkdir()
    files = {}
    for d in a.decks:
        for f in Path(d).glob("*.txt"):
            files[f.stem] = f
    for name in keep:
        shutil.copy(files[name], gdir / f"{name}.txt")

    # ---------------------------------------------------------------- report
    order = sorted(range(m), key=lambda i: (-x[i], -vs_mix[i]))
    games = int(n[off].sum() // 2)
    L = ["# M7 meta report", "",
         f"Pool: {m} decks ({', '.join(a.decks)}) · pilot {a.pilot} · {games:,} games"
         + (f" · **{missing} matchups not played yet**" if missing else ""), "",
         "## The meta mix", "",
         "How often each deck would be played if everyone picked as well as possible (Nash equilibrium of the "
         "matchup table). No deck in the pool beats this mix on average.",
         f"Exploitability: the best deck in the pool beats the mix by {expl:+.1%} (0 = solved exactly).", "",
         "| Deck | Legends | Share of the mix | In the mix in resamples | Avg share in resamples | Win rate vs the mix | Field average |",
         "|---|---|---|---|---|---|---|"]
    for i in order:
        if x[i] < 0.005 and support[i] < 0.1:
            continue
        L.append(f"| {names[i]} | {trio_of(names[i], decks, db)} | {x[i]:.1%} | {support[i]:.0%} | {wmean[i]:.1%} | "
                 f"{vs_mix[i]:.1%} | {field_avg[i]:.1%} |")
    # by trio
    tw = defaultdict(float)
    tb = defaultdict(float)
    for i in range(m):
        tw[trio_of(names[i], decks, db)] += x[i]
        tb[trio_of(names[i], decks, db)] += wmean[i]
    L += ["", "## The meta by Legend trio", "", "| Legends | Share of the mix | Avg share in resamples |", "|---|---|---|"]
    for t, w in sorted(tw.items(), key=lambda t: (-t[1], -tb[t[0]])):
        if w < 0.005 and tb[t] < 0.01:
            continue
        L.append(f"| {t} | {w:.1%} | {tb[t]:.1%} |")
    # all decks vs the mix
    L += ["", "## Every deck against the mix", "",
          "Win rate vs the meta mix (50% = as good as the meta itself; the best decks outside the mix are its "
          "closest counters) and the plain field average (every other deck counted once).", "",
          "| Deck | Legends | Win rate vs the mix | Field average | Games |", "|---|---|---|---|---|"]
    for i in sorted(range(m), key=lambda i: -vs_mix[i]):
        L.append(f"| {names[i]} | {trio_of(names[i], decks, db)} | {vs_mix[i]:.1%} | {field_avg[i]:.1%} | {int(n[i].sum())} |")
    # matchups among the mix
    sup = [names.index(nm) for nm in keep]
    if len(sup) > 1:
        L += ["", "## Matchups inside the mix (row deck's win rate)", "",
              "| | " + " | ".join(names[j] for j in sup) + " |", "|---" * (len(sup) + 1) + "|"]
        for i in sup:
            cells = []
            for j in sup:
                if i == j:
                    cells.append("—")
                else:
                    cells.append(f"{k[i, j] / n[i, j]:.0%} (n={int(n[i, j])})" if n[i, j] else "–")
            L.append(f"| **{names[i]}** | " + " | ".join(cells) + " |")
    L += ["", "Notes: the mix is solved on the measured table, nudged slightly toward 50% where few games were played. "
          "'In the mix in resamples' = how often the deck kept a share above 1% when each matchup's games were "
          "resampled; low values mean its place in the mix is down to noise. weights.json (for the deck builder) "
          f"uses the average share over the resamples, keeping decks with at least {a.min_weight:.0%}, at most "
          f"{a.max_decks} (renormalised) and gauntlet/ holds their lists, for build.py --weights / --decks."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    np.savez(out / "table.npz", names=np.array(names), k=k, n=n, mix=x)
    print("\n".join(L[:12 + len([i for i in order if x[i] >= 0.005 or support[i] >= 0.1])]))
    print(f"\nWrote {out / 'report.md'}, {out / 'weights.json'} ({len(keep)} decks) and {gdir}/")


if __name__ == "__main__":
    main()
