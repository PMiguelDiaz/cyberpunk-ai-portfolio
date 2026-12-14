import sys, time
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("CPBOT_ENGINE") or str(ROOT.parent / "cyberpunktcg_bott_trainer"))
DECK_A = os.environ.get("CPAI_BENCH_A") or str(ROOT / "decks-ladder" / "ladder-yyr-dumdum.txt")
DECK_B = os.environ.get("CPAI_BENCH_B") or str(ROOT / "decks-ladder" / "ladder-bbg-alt.txt")
from cpbot import Game, default_db
from cpbot.decklist import parse_file
from cpbot.agents import EagerRandomAgent
from cpbot.search import ISMCTSAgent
db = default_db()
A = parse_file(DECK_A).deck
B = parse_file(DECK_B).deck
def run(mk, seeds):
    t=time.time(); dec=0
    for s in seeds:
        g=Game(A,B,seed=s,db=db); ag=[mk(s*2+1),mk(s*2+2)]
        while not g.over:
            g.step(ag[g.current_player].act(g)); dec+=1
    dt=time.time()-t
    return dt/len(seeds), dt/dec*1000
for name,mk,n in [("eager",lambda s:EagerRandomAgent(s),200),
                  ("ismcts:50",lambda s:ISMCTSAgent(iterations=50,seed=s),4),
                  ("ismcts:150",lambda s:ISMCTSAgent(iterations=150,seed=s),3),
                  ("ismcts:300",lambda s:ISMCTSAgent(iterations=300,seed=s),2)]:
    pg,pd=run(mk,range(n)); print(f"{name:11s} {pg:7.3f} s/game  {pd:7.2f} ms/decision", flush=True)
