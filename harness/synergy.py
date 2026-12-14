"""M2 synergy model: which cards, and which pairs of cards, raise the win rate?

    python harness/synergy.py --data data/selfplay.jsonl --md results/synergy.md --json data/synergy.json

Model (logistic regression with L2 penalty, fitted by Newton's method):

    logit P(variant wins) = base deck + opponent + went first
                            + sum_c  beta_c * copies_c
                            + sum_pairs gamma_cd * copies_c * copies_d

- "base deck" and "opponent" terms absorb how strong the starting list and the matchup
  are, so card terms are learned from the random swaps, i.e. from what changes.
- beta_c: effect of one more copy of card c. Reported as an approximate win-rate change
  per copy (beta/4, the slope of the logistic curve at 50%).
- gamma_cd: synergy. Positive = the two cards win more together than their separate
  effects predict. Only pairs that appear together in at least --min-pair games (with
  varying counts) are fitted; the rest would be noise.
Standard errors come from the inverse Hessian. Treat |estimate| < 2 SE as noise.

Also reported, without a model: "played win rate", the variant's win rate in games
where it played the card vs games where the card was in the deck but not played.
That one is biased (you play more cards when winning) but is a useful sanity check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gauntlet import ENGINE  # noqa: E402,F401
from cpbot import default_db  # noqa: E402


def load(path, pilot=None):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return [r for r in rows if pilot is None or r["pilot"] == pilot]


def build(rows, min_card, min_pair):
    counts = [dict((int(c), n) for c, n in r["main"]) for r in rows]
    card_games = Counter(c for cnt in counts for c in cnt)
    cards = sorted(c for c, k in card_games.items() if k >= min_card)
    # a card only gets a term if its count actually varies inside some base deck
    by_base = defaultdict(lambda: defaultdict(set))
    for r, cnt in zip(rows, counts):
        for c in cards:
            by_base[r["base"]][c].add(cnt.get(c, 0))
    cards = [c for c in cards if any(len(v[c]) > 1 for v in by_base.values())]
    pair_games = Counter()
    pair_vals = defaultdict(set)
    for cnt in counts:
        present = sorted(c for c in cnt if c in set(cards))
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                pair_games[(a, b)] += 1
                pair_vals[(a, b)].add(cnt[a] * cnt[b])
    pairs = sorted(p for p, k in pair_games.items() if k >= min_pair and len(pair_vals[p]) > 2)
    bases = sorted({r["base"] for r in rows})
    opps = sorted({r["opp"] for r in rows})
    cols = (["intercept", "went_first"] + [f"base:{b}" for b in bases[1:]] + [f"opp:{o}" for o in opps[1:]]
            + [f"card:{c}" for c in cards] + [f"pair:{a}:{b}" for a, b in pairs])
    X = np.zeros((len(rows), len(cols)))
    ci = {c: i for i, c in enumerate(cols)}
    y = np.array([r["score"] for r in rows], dtype=float)
    for k, (r, cnt) in enumerate(zip(rows, counts)):
        X[k, 0] = 1
        X[k, 1] = float(r["went_first"])
        if r["base"] != bases[0]:
            X[k, ci[f"base:{r['base']}"]] = 1
        if r["opp"] != opps[0]:
            X[k, ci[f"opp:{r['opp']}"]] = 1
        for c in cards:
            X[k, ci[f"card:{c}"]] = cnt.get(c, 0)
        for a, b in pairs:
            if a in cnt and b in cnt:
                X[k, ci[f"pair:{a}:{b}"]] = cnt[a] * cnt[b]
    return X, y, cols, cards, pairs, card_games, pair_games


def fit(X, y, l2=1.0, unpenalized=2, iters=50):
    n, d = X.shape
    w = np.zeros(d)
    pen = np.full(d, l2)
    pen[:unpenalized] = 0.0
    for _ in range(iters):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) + pen * w
        W = p * (1 - p)
        H = (X * W[:, None]).T @ X + np.diag(pen) + 1e-9 * np.eye(d)
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    cov = np.linalg.inv(H)
    return w, np.sqrt(np.diag(cov))


def played_wr(rows, db):
    """Per card: win rate when played vs in deck but not played (unmodelled, biased)."""
    PLAY = {"played_unit", "played_gear", "played_program"}
    stat = defaultdict(lambda: [0.0, 0, 0.0, 0])
    for r in rows:
        played = {e[3] for e in r["events"] if e[2] in PLAY and e[1] == r["seat"]}
        for c, _n in r["main"]:
            s = stat[int(c)]
            if int(c) in played:
                s[0] += r["score"]
                s[1] += 1
            else:
                s[2] += r["score"]
                s[3] += 1
    return stat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pilot", default=None)
    ap.add_argument("--min-card", type=int, default=30, help="games a card must appear in to get a term")
    ap.add_argument("--min-pair", type=int, default=150, help="games a pair must appear in to get a synergy term")
    ap.add_argument("--l2", type=float, default=2.0)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    db = default_db()
    rows = load(a.data, a.pilot)
    # Two fits: card effects from a cards-only model (pair terms are strongly correlated
    # with their cards' counts and would blur the card estimates), then pair effects from
    # the full model, which adds the pair terms on top of the card terms.
    X, y, cols, cards, pairs, card_games, pair_games = build(rows, a.min_card, a.min_pair)
    keep = [i for i, c in enumerate(cols) if not c.startswith("pair:")]
    w1, se1 = fit(X[:, keep], y, a.l2)
    w2, se2 = fit(X, y, a.l2) if pairs else (w1, se1)
    w = np.zeros(len(cols))
    se = np.zeros(len(cols))
    for j, i in enumerate(keep):
        w[i], se[i] = w1[j], se1[j]
    for i, c in enumerate(cols):
        if c.startswith("pair:"):
            w[i], se[i] = w2[i], se2[i]
    ci = {c: i for i, c in enumerate(cols)}
    name = lambda c: db.cards[c].title  # noqa: E731
    pw = played_wr(rows, db)
    out = [f"Games: {len(rows)} · pilot: {a.pilot or ', '.join(sorted({r['pilot'] for r in rows}))} · "
           f"card terms: {len(cards)} · pair terms: {len(pairs)} · L2: {a.l2}",
           f"Variant win rate overall: {y.mean():.1%}. Going first: {w[1] / 4:+.1%} (logit {w[1]:+.2f} ± {se[1]:.2f}).",
           "", "Effect per extra copy ≈ β/4 (win-rate points at 50%). **Bold** = more than 2 standard errors from zero.", ""]

    def fmt(b, s):
        t = f"{b / 4:+.1%} ± {2 * s / 4:.1%}"
        return f"**{t}**" if abs(b) > 2 * s else t

    card_rows = sorted(((w[ci[f'card:{c}']], se[ci[f'card:{c}']], c) for c in cards), reverse=True)
    out += ["## Cards: effect of one more copy", "",
            "| Card | Effect per copy | Games in deck | Win rate when played / not played |", "|---|---|---|---|"]
    for b, s, c in card_rows:
        p = pw[c]
        wr = (f"{p[0] / p[1]:.0%} (n={p[1]}) / {p[2] / p[3]:.0%} (n={p[3]})" if p[1] and p[3]
              else "—")
        out.append(f"| {name(c)} | {fmt(b, s)} | {card_games[c]} | {wr} |")
    if pairs:
        pr = sorted(((w[ci[f'pair:{x}:{z}']], se[ci[f'pair:{x}:{z}']], x, z) for x, z in pairs), reverse=True)
        out += ["", f"With {len(pairs)} pairs tested, about {round(0.05 * len(pairs))} will look 'bold' by chance alone. "
                "Trust a pair when it stays near the top as more games come in, and check it against the card text.",
                "", f"## Synergy: top {a.top} pairs (per copy × copy)", "",
                "| Pair | Synergy | Games together |", "|---|---|---|"]
        for b, s, x, z in pr[:a.top]:
            out.append(f"| {name(x)} + {name(z)} | {fmt(b, s)} | {pair_games[(x, z)]} |")
        out += ["", f"## Anti-synergy: bottom {a.top} pairs", "", "| Pair | Synergy | Games together |", "|---|---|---|"]
        for b, s, x, z in pr[::-1][:a.top]:
            out.append(f"| {name(x)} + {name(z)} | {fmt(b, s)} | {pair_games[(x, z)]} |")
    else:
        out += ["", f"No pair had enough games for a synergy term (need {a.min_pair} games together with varying counts)."]
    text = "\n".join(out)
    print(text)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(text + "\n")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({
            "games": len(rows), "l2": a.l2,
            "cards": {str(c): {"title": name(c), "beta": float(w[ci[f'card:{c}']]), "se": float(se[ci[f'card:{c}']])}
                      for c in cards},
            "pairs": [{"a": x, "b": z, "gamma": float(w[ci[f'pair:{x}:{z}']]), "se": float(se[ci[f'pair:{x}:{z}']])}
                      for x, z in pairs]}, indent=1))


if __name__ == "__main__":
    main()
