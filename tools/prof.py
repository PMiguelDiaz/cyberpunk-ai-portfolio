import sys, cProfile, pstats
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("CPBOT_ENGINE") or str(ROOT.parent / "cyberpunktcg_bott_trainer"))
DECK_A = os.environ.get("CPAI_BENCH_A") or str(ROOT / "decks-ladder" / "ladder-yyr-dumdum.txt")
DECK_B = os.environ.get("CPAI_BENCH_B") or str(ROOT / "decks-ladder" / "ladder-bbg-alt.txt")
from cpbot import Game, default_db
from cpbot.decklist import parse_file
from cpbot.search import ISMCTSAgent
db=default_db()
A=parse_file(DECK_A).deck; B=parse_file(DECK_B).deck
def go():
    g=Game(A,B,seed=3,db=db); ag=[ISMCTSAgent(iterations=50,seed=1),ISMCTSAgent(iterations=50,seed=2)]
    while not g.over: g.step(ag[g.current_player].act(g))
cProfile.run('go()','p.out')
s=pstats.Stats('p.out'); s.sort_stats('tottime').print_stats(14)
