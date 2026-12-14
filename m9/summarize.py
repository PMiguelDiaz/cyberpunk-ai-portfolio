"""Table of every build vs the ChoomBattler ladder -> results/m9/builds-summary.md"""
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for rep in sorted(ROOT.glob("results/build-*-ladder/report.md")):
    txt = rep.read_text(encoding="utf-8")
    fair = re.search(r"\*\*Fair win rate.*?: ([\d.]+)%\*\*", txt)
    best = re.search(r"\*\*Best deck: (\S+)\*\*", txt)
    if not (fair and best):
        continue
    ci = re.search(r"^\| " + re.escape(best.group(1)) + r" \| [\d.]+% \| ([^|]+) \|", txt, re.M)
    legs = [l.strip()[2:] for l in (rep.parent / "best.txt").read_text(encoding="utf-8").split("// Legends")[1].split("//")[0].strip().splitlines()]
    rows.append((float(fair.group(1)), " / ".join(l.split(" - ")[0] + (" (" + "".join(w[0] for w in l.split(" - ")[1].split()) + ")" if l.split(" - ")[0] in ("V", "Jackie Welles", "Goro Takemura") else "") for l in legs),
                 ci.group(1).strip() if ci else "", "ladder list" if "~ref-ladder" in best.group(1) else "AI-built/tuned",
                 (rep.parent / "best.txt").relative_to(ROOT).as_posix()))
rows.sort(reverse=True)
out = ["# M9: every full build vs the real ChoomBattler ladder mix", "",
       "15 ladder lists (decks-ladder/, 77% of ranked games, weighted by field share), netsearch:16 on both sides.",
       "Sim-vs-real agreement is only moderate (correlation 0.55): treat ±3 points as noise.", "",
       "| # | Legends | Win rate vs ladder | List | Deck file |", "|---|---|---|---|---|"]
for i, (f, n, ci, src, p) in enumerate(rows, 1):
    out.append(f"| {i} | {n} | **{f}%**{' ✅' if f >= 50 else ''} | {src} | `{p}` |")
(ROOT / "results/m9/builds-summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out[:20 + 6]))
print(len(rows), "builds,", sum(r[0] >= 50 for r in rows), ">=50%")
