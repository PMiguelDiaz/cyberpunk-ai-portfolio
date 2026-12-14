# Cyberpunk TCG Deck-Building AI

Pick any three Legends and this AI builds a deck around them, then helps you learn to play it. It generates hundreds
of candidate decklists for the trio, plays them against a model of the real ranked meta with a search-based bot and
a neural-network pilot, and keeps the ones that score best. Its top decks score 53–59% against the ChoomBattler
ladder mix in simulation. The simulator only partly predicts real results (see [Honest limits](#results)). A browser
UI lets you play a deck against the AI with move hints, undo and a post-game review of every decision you made.

> Fan project. Not affiliated with or endorsed by CD PROJEKT RED or WeirdCo. The game engine is
> [Sorris's open-source simulator](https://github.com/Sorris/cyberpunktcg_bott_trainer) and is **not** included here;
> see [Setup](#setup).

## How it works

1. **Search bot (ISMCTS).** The base player is Information Set Monte Carlo Tree Search: hidden cards (the opponent's
   hand, both decks) are re-sampled on every iteration, so the bot plans against what it could plausibly be facing
   instead of cheating with perfect information.
2. **Deck builder** (`harness/build.py`). For a Legend trio it generates varied legal decks (aggro / gear / midrange /
   control shapes, card weights from roles and Legend synergies), runs successive halving against a meta gauntlet, then
   evolves the survivors for several generations (mutations and crossovers, with duplicates rejected) and re-checks the
   finalists with a stronger pilot on fresh games.
3. **Learned pilot (M5)** (`m5/`). A ~0.5M-parameter PyTorch transformer (PilotNet) trained on 50,000 search games. It
   reads the cards on the table as tokens and outputs a move policy plus a win-probability value. Alone it is a fast
   pilot (0.2 ms per decision). Inside a PUCT search, where it replaces random rollouts (`netsearch:N`), it beats
   ISMCTS at 150 iterations 65.5% of the time at similar cost per move. A round of expert iteration followed.
4. **Self-play meta (M7)** (`m7/`). A loop of round robin → Nash equilibrium over the matchup table → new decks built
   against that mix. The result was a rock-paper-scissors meta of three archetypes.
5. **Every trio (M8)** (`m8/`). A cheap network-only screen of all **2,850 Legend trios**, followed by full builds of
   the most promising ones.
6. **Recalibration to the real ladder (M9)** (`m9/`). The self-play meta turned out not to be the real one (the M8 decks
   lost online). So the target became **15 standard decklists from the ChoomBattler ladder covering 77% of ranked games**,
   weighted by field share (`decks-ladder/weights.json`). The screen and 40 builds were re-run against that mix.
7. **Winner's-curse correction.** A deck chosen as the best of many noisy candidates looks better than it is. The top
   10 builds were therefore re-tested together with the ladder lists in one **final round robin** on fresh games, and
   that table is the one reported below.

## Results

From `results/m9/final-score.md`: each deck against the weighted ChoomBattler ladder mix, network-guided search
(`netsearch:16`) on both sides. "Real" is the deck's ChoomBattler ladder win rate, where it is a ladder list.

| # | Deck (Legends) | Kind | Sim vs ladder mix | ±95% | Real |
|---|---|---|---|---|---|
| 1 | Dexter DeShawn / Jackie Welles (MF) / Padre | Build finalist | **58.9%** | 4.4 | – |
| 2 | Adam Smasher / River Ward / Viktor Vektor | Build finalist | **56.2%** | 4.4 | – |
| 3 | GGR Hanako | Ladder list | 56.0% | 4.6 | 51.6% |
| 4 | YYR Adam Smasher | Ladder list | 56.0% | 4.3 | 54.9% |
| 5 | GGR Jackie / Dexter | Ladder list | 55.8% | 4.5 | 55.2% |
| 6 | Alt Cunningham / Hanako / Jackie Welles (POOFM) | Build finalist | **55.0%** | 4.4 | – |
| 7 | RRG Padre / Dexter | ChoomBattler list | 54.4% | 5.4 | – |
| 8 | Adam Smasher / Dexter DeShawn / Padre | Build finalist | **54.1%** | 4.4 | – |
| 9 | Muamar Reyes / Rogue Amendiar / V (S) | Build finalist | **53.8%** | 4.5 | – |
| 10 | Judy Álvarez / Lucyna Kushina / Rogue Amendiar | Build finalist | **53.6%** | 4.4 | – |
| 11 | RRG Padre | Ladder list | 53.3% | 4.7 | 58.0% |
| 12 | Kerry Eurodyne / Lucyna Kushina / V (CE) | Build finalist | **52.8%** | 4.4 | – |

The finalist decklists are in `decks-final/`. The full 32-deck table, the build summaries and the screens of all
2,850 trios are under `results/`.

**Honest limits**

- **The simulator only partly agrees with real games.** Across the ladder lists, simulated and real win rates
  correlate at just **0.55**.
- **The AI underrates blue control** and the Jackie MaxTac lists. For example, the ladder BBG Padre list wins 57.9% on
  ChoomBattler but 49.0% here, and GGR Jackie wins 59.0% vs 52.5%. It also overrates some lists, such as YYR Rogue
  (37.6% real vs 49.3% here).
- **Noise is ±3–4 points between runs.** The top few decks are statistically tied.
- **Build scores are inflated (winner's curse).** For example, Jackie Welles (MF) / Padre / V (S) scored 58.9% in its
  own build but 48.8% in the final round robin. That's why only the final round robin is reported above.
- **The search knows the opponent's decklist** (not their hand). That's fine for evaluating decks, but it isn't how
  a human plays.

## Performance work

- **Rust port of the engine** (~7,000 lines, PyO3 bindings, built with maturin). It replays the Python engine **game
  for game**: same seed, same moves, same result, verified on 16,300 fully scripted games and 1.4M decisions, and on
  Windows as well as Linux. It's about **25× faster** per process. On a Ryzen 7 3700X it runs **~35 games/s** at
  ISMCTS 50 iterations. The network pilot reaches **40+ games/s** on an RTX 2060.
- **Network search loop in Rust** plus GPU batching (512 live games per process, 3 processes): network-guided search
  went from 4.2 to **12.1 games/s**. Verified identical to the Python search on ~3,300 decisions.
- **The Rust port is not included in this repository.** It is a translation of the upstream engine, which has no
  license, so it can't be redistributed. The harness keeps a pure-Python path (`CPBOT_RUST` unset).

## Setup

Requirements: Python 3.10+ (developed on 3.14, Windows), `numpy`, `torch` (CUDA optional), and `tkinter` for the GUI.

```powershell
# 1. Get the upstream engine and put it next to this repo (or point CPBOT_ENGINE at it)
git clone https://github.com/Sorris/cyberpunktcg_bott_trainer
git clone https://github.com/PMiguelDiaz/cyberpunk-ai-portfolio
pip install numpy torch

# 2. Every PowerShell session
$env:CPBOT_ENGINE = "<path-to>\cyberpunktcg_bott_trainer"
$env:PYTHONUTF8 = "1"
cd <path-to>\cyberpunk-ai-portfolio
```

| Variable | Meaning |
|---|---|
| `CPBOT_ENGINE` | Path to the upstream engine folder (default: `cyberpunktcg_bott_trainer` next to this repo). Missing → `No module named 'cpbot'`. |
| `PYTHONUTF8` | Set to `1` on Windows (card names contain non-ASCII characters). |
| `CPBOT_RUST` | `1` = play games with the Rust module `cprust` (not included). Leave unset for the pure-Python engine. |
| `CPAI_NET` | Network weights for the learned pilot (default `m5/nets/round0/net.pt`). |
| `CPAI_NET_PROCS`, `CPAI_NET_BATCH` | Processes and live games per process for network pilots (tuned defaults: 3 and 512). |
| `CPAI_SEARCH` | `python` forces the Python network-search loop instead of the Rust one. |
| `CPAI_PYTHON` | Python executable that `DeckBuilder.pyw` uses to launch jobs. |
| `CPAI_BENCH_A`, `CPAI_BENCH_B` | Decklists for `tools/bench.py` and `tools/prof.py`. |

**What runs with only the upstream engine:** the gauntlet and the deck builder with the ISMCTS or random pilots.

```powershell
# Plan and time estimate for one trio against the ladder mix
python harness\build.py --legends "viktor vektor - sit" "river ward" "adam smasher - ender" `
    --decks decks-ladder --weights decks-ladder\weights.json --plan

# Build it (drop --plan); output goes to results\build-<trio>\ (report.md, best.txt)
python harness\build.py --legends "viktor vektor - sit" "river ward" "adam smasher - ender" `
    --decks decks-ladder --weights decks-ladder\weights.json --procs 8

# Round robin of the ladder lists
python harness\gauntlet.py run --decks decks-ladder --pilot ismcts:50 --pairs 10
```

**What also needs the Rust module and trained weights:** the network pilots (`--pilot net`, `netsearch:N`), `m5/`
training and data generation, the M7–M9 pipelines, `tools/play.py` (play vs the AI) and `tools/record_replay.py`
(replays). The full commands I used:

```powershell
python m8\screen.py                                   # all 2,850 trios, network pilot
python m8\build_top.py --list m9\top_ladder.json --decks decks-ladder --weights decks-ladder\weights.json --tag ladder
python m9\ladder_score.py --results <round-robin.jsonl> --weights decks-ladder\weights.json --md results\m9\final-score.md
python tools\play.py --you decks-final\top01-dexter-jackie-mf-padre.txt --bot decks-ladder\ladder-ggr-hanako.txt
pythonw DeckBuilder.pyw                               # GUI: build, look up best known deck, play it
```

**Trained weights are not in the repo.** The network pilots load `m5/nets/round0/net.pt` (or the file in
`CPAI_NET`), and that file doesn't exist in a fresh clone, so they stop with a missing-file error. Download `net.pt`
(~4 MB) from this repo's [Releases](https://github.com/PMiguelDiaz/cyberpunk-ai-portfolio/releases) page if it is
attached there, and put it at that path. The network pilots also need the Rust module (see above).

**Card art:** `tools/play.html` and `tools/replay_viewer.html` show cards as text. Official card images are neither
included nor linked. The `ART_BASE` setting at the top of each file can point at an image source you're allowed to use.

## Repository layout

```
harness/        build.py (deck builder), gauntlet.py (round robins), cardroles.py, selfplay.py + synergy.py (M2)
m5/             PilotNet model, data generation, training, evaluation, netsearch / netplay (learned pilot)
m7/             loop.py + meta.py: self-play meta evolution, Nash mix, exploitability
m8/             screen.py (all 2,850 trios), build_top.py (full builds of a trio list)
m9/             ladder_score.py, overnight.py, summarize.py: scoring against the real ladder mix
tools/          play.py/.html (play vs AI), record_replay.py + replay_viewer.html, deck_report.py, deck_index.py,
                rust_check.py / vanilla_record.py / replay_check.py (engine-equivalence checks), bench/profiling
DeckBuilder.pyw Tkinter GUI: build a trio, look up the best known deck, "Top decks" tab, play a deck
decks-extra/    named decks (tuned BBG, AI MaxTac, AI Adam/Muamar/V, a tournament brawl list, ...)
decks-ladder/   the 15 ChoomBattler ladder lists + weights.json (field share); raw/ = lists as scraped
decks-final/    the 10 finalists of the final round robin
results/        summary reports only (M7 final meta, M8 and M9 screens and builds, final score)
```

## Credits

- **Game engine:** [cyberpunktcg_bott_trainer](https://github.com/Sorris/cyberpunktcg_bott_trainer) by **Sorris**, the
  rules simulator and card scripts this project builds on.
- **Decklists and ladder statistics:** [ChoomBattler](https://choombattler.com/meta) (Core BO1 ladder, 30 days to
  2026-11-24).
- **Cyberpunk TCG** is © CD PROJEKT RED / WeirdCo. This is a non-commercial fan project, not affiliated with or
  endorsed by them. Card names appear in decklists for identification only.
- Built with the help of [Claude Code](https://www.anthropic.com/claude-code).

## License

My code in this repository is released under the [MIT License](LICENSE). It doesn't cover the upstream engine,
card data, card names or artwork, which belong to their respective owners.

## Author

**Paulo Miguel T. Diaz**, [github.com/PMiguelDiaz](https://github.com/PMiguelDiaz)
