"""Play Cyberpunk TCG against the network AI in your browser, with hints.

  python tools\\play.py                     (then pick decks in the page: Decks button)
  python tools\\play.py --you decks-extra\\bbg-tuned.txt --bot decks-extra\\maxtac-ai.txt
  python tools\\play.py --you <deck> --bot <deck> --bot-pilot netsearch:64 --hint-pilot netsearch:256

Then open http://127.0.0.1:8765 (it opens by itself). Ctrl+C here to stop.

You are P1, the bot is P2. The bot's hand, face-down Legends and both decks stay hidden from the page.
Hint: the AI searches your position from your side (it guesses the bot's hidden hand; it knows both
decklists, as you do) and rates your options. Undo takes back your last decision. After the game,
Review rates every decision you made against what the AI would have done.
Decks: a decklist .txt file, or a deck name from the M7 pool.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "m5"))
os.environ.setdefault("CPBOT_RUST", "1")

from gauntlet import RUST_DATA, load_decks  # noqa: E402  (first: it puts the engine folder on the path)
import torch  # noqa: E402
import cprust  # noqa: E402
from cpbot import default_db  # noqa: E402
from cpbot.decklist import parse_file  # noqa: E402
from evaluate import load_net  # noqa: E402
from netplay import net_path  # noqa: E402
from netsearch import _evaluate_raw, search_many  # noqa: E402

YOU, BOT = 0, 1


DECK_SOURCES = [   # (group shown in the picker, glob relative to cpai)
    ("Your saved decks", "decks-extra/*.txt"),
    ("Deck Builder results (best AI deck)", "results/build-*/best-ai.txt"),
    ("Deck Builder results (best overall)", "results/build-*/best.txt"),
    ("M8 screen winners", "results/m8/screen/colors-*/best-ai.txt"),
    ("M7 meta (final mix)", "results/m7/round6/gauntlet/*.txt"),
    ("M7 deck pool", "decks-m7/*.txt"),
    ("Tournament lists", "decks-winners/*.txt"),
]


def deck_catalogue():
    out, seen = [], set()
    for group, pat in DECK_SOURCES:
        newest_first = group.startswith(("Deck Builder", "M8"))
        for f in sorted(ROOT.glob(pat), key=(lambda x: -x.stat().st_mtime) if newest_first else (lambda x: x.as_posix().lower())):
            rel = f.relative_to(ROOT).as_posix()
            if rel in seen or f.stat().st_size == 0:
                continue
            seen.add(rel)
            name = f.parent.name.replace("build-", "") if f.stem in ("best", "best-ai") else f.stem
            out.append({"path": rel, "name": name, "group": group})
    return out


def load_deck_file(path):
    p = (ROOT / path).resolve()
    if ROOT.resolve() not in p.parents or p.suffix != ".txt" or not p.exists():
        raise ValueError(f"not a deck file: {path}")
    dl = parse_file(str(p))          # (load_decks would exit the server on a bad list)
    if dl.errors():
        raise ValueError("; ".join(dl.errors()))
    return dl.deck


def get_deck(spec, pool):
    p = Path(spec)
    if p.suffix == ".txt" and p.exists():
        return p.stem, load_decks([str(p)])[p.stem]
    if spec in pool:
        return spec, pool[spec]
    sys.exit(f"Deck not found: {spec} (give a .txt file or one of: {', '.join(sorted(pool))})")


def sims_of(spec):
    if not spec.startswith("netsearch:"):
        sys.exit(f"pilot must be netsearch:N, got {spec}")
    return int(spec.split(":")[1])


class Session:
    def __init__(self, a):
        self.a = a
        pool = {}
        for d in ["results/m7/round6/gauntlet", "decks-m7", "decks-extra"]:
            if Path(d).exists():
                pool.update(load_decks([d]))
        self.you_name, self.you_deck = get_deck(a.you, pool)
        self.bot_name, self.bot_deck = get_deck(a.bot, pool)
        self.you_path = a.you if a.you.endswith(".txt") else None
        self.bot_path = a.bot if a.bot.endswith(".txt") else None
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = load_net(net_path(), self.dev)
        self.db = default_db()
        self.bot_sims = sims_of(a.bot_pilot)
        self.hint_sims = sims_of(a.hint_pilot)
        self.lock = threading.Lock()
        self.cards = self._card_table()
        self.new_game(a.seed)

    def set_decks(self, you=None, bot=None, you_text=None):
        """Change decks (paths from the catalogue, or a pasted decklist saved to decks-extra/)."""
        if you_text:
            lines = you_text.strip().splitlines()
            name = "pasted-" + time.strftime("%m%d-%H%M%S")
            f = ROOT / "decks-extra" / f"{name}.txt"
            f.parent.mkdir(exist_ok=True)
            f.write_text("# pasted in the play page\n" + "\n".join(lines) + "\n", encoding="utf-8")
            try:
                load_deck_file(f.relative_to(ROOT).as_posix())
            except Exception as ex:
                f.unlink(missing_ok=True)
                raise ValueError(f"couldn't read that decklist: {ex}")
            you = f.relative_to(ROOT).as_posix()
        if you:
            self.you_deck, self.you_path = load_deck_file(you), you
            self.you_name = self._label(you)
        if bot:
            self.bot_deck, self.bot_path = load_deck_file(bot), bot
            self.bot_name = self._label(bot)
        self.cards = self._card_table()

    @staticmethod
    def _label(path):
        p = Path(path)
        return p.parent.name.replace("build-", "") if p.stem in ("best", "best-ai") else p.stem

    def _card_table(self):
        out = {}
        for cid in sorted(set(self.you_deck.legends) | set(self.you_deck.main) | set(self.bot_deck.legends) | set(self.bot_deck.main)):
            c = self.db.cards[cid]
            out[cid] = {"title": c.title, "slug": c.slug, "name": c.name, "subtitle": c.subtitle, "type": c.type,
                        "color": c.color, "cost": c.cost, "power": c.power, "ram": c.ram_cost,
                        "ram_provided": c.ram_provided, "sell": c.sell, "keywords": sorted(c.keywords),
                        "tags": sorted(c.tags), "text": c.text}
        return out

    # ------------------------------------------------------------------ game flow
    def new_game(self, seed=None):
        self.seed = seed if seed is not None else random.randrange(10 ** 9)
        self.rng = random.Random(self.seed)
        y, b = self.you_deck, self.bot_deck
        self.env = cprust.Env(RUST_DATA, list(y.legends), list(y.main), list(b.legends), list(b.main), self.seed)
        self.env.enable_trace()
        self.log = []          # every event so far (+ "you"/"bot" decision notes)
        self.evals = []        # [(n_log, P1 win chance)] from the bot's searches and your hints
        self.snaps = []        # before each of your decisions: (env copy, len(log), len(evals), chosen index)
        self.hint = None
        self.review = None
        self._run_bot()

    def _drain(self):
        for e in json.loads(self.env.take_trace()):
            self.log.append(e)

    def _skip_forced(self):
        e = self.env
        while not e.over() and e.n_options() == 1:
            e.step(0)
            self._drain()

    def _run_bot(self):
        """Play the bot (and forced moves) until you must decide or the game ends."""
        e = self.env
        self._skip_forced()
        while not e.over() and e.player() == BOT:
            if e.kind() == "go_first":
                i = e.options().index("True")
                v = None
            else:
                ((i, visits, q, v),) = search_many(self.net, [e], self.bot_sims, self.dev, 1.5, self.rng, full=True)
                self.evals.append((len(self.log), round(1 - v, 4)))
            st = json.loads(e.state_json())
            self.log.append({"e": "_decision", "who": BOT, "kind": st["decision"]["kind"],
                             "opt": st["decision"]["options"][i], "t": st["turn"]})
            e.step(i)
            self._drain()
            self._skip_forced()

    def choose(self, i):
        e = self.env
        if e.over() or e.player() != YOU:
            return
        if not 0 <= i < e.n_options():
            raise ValueError("bad option")
        st = json.loads(e.state_json())
        self.snaps.append((e.clone_env(), len(self.log), len(self.evals), i))
        self.log.append({"e": "_decision", "who": YOU, "kind": st["decision"]["kind"],
                         "opt": st["decision"]["options"][i], "t": st["turn"]})
        self.hint = None
        e.step(i)
        self._drain()
        self._run_bot()

    def undo(self):
        if not self.snaps:
            return
        env, n_log, n_ev, _ = self.snaps.pop()
        self.env = env.clone_env()
        self.env.enable_trace()
        del self.log[n_log:]
        del self.evals[n_ev:]
        self.hint = None
        self.review = None

    def get_hint(self):
        e = self.env
        if e.over() or e.player() != YOU:
            return None
        ((best, visits, q, v),) = search_many(self.net, [e], self.hint_sims, self.dev, 1.5,
                                              random.Random(self.rng.random()), full=True)
        self.hint = {"best": best, "visits": list(visits), "q": [round(x, 4) for x in q], "v": round(v, 4),
                     "sims": self.hint_sims}
        self.evals.append((len(self.log), round(v, 4)))
        return self.hint

    def _value_after(self, env_before, i):
        """Network's win chance for you right after option i (forced follow-ups played)."""
        g = env_before.clone_env()
        g.step_auto(i)
        if g.over():
            w = g.winner()
            return 0.5 if w == -1 else float(w == YOU)
        buf = cprust.observe_many([g])
        _, vals = _evaluate_raw(self.net, buf, self.dev)
        v = float(vals[0])
        return v if g.player() == YOU else 1 - v

    def get_review(self):
        if self.review is not None:
            return self.review
        rows = []
        envs = [s[0] for s in self.snaps]
        res = []
        for k in range(0, len(envs), 64):   # batched searches over all your past decisions
            res += search_many(self.net, envs[k:k + 64], 64, self.dev, 1.5, random.Random(7), full=True)
        for n, ((env, n_log, _, chosen), (best, visits, q, v)) in enumerate(zip(self.snaps, res)):
            st = json.loads(env.state_json())
            dec = st["decision"]
            if len(dec["options"]) < 2:
                continue
            q_best = q[best] if visits[best] else self._value_after(env, best)
            q_you = q[chosen] if visits[chosen] else self._value_after(env, chosen)
            rows.append({"n": n, "turn": st["turn"], "kind": dec["kind"], "you": dec["options"][chosen],
                         "ai": dec["options"][best], "same": best == chosen, "q_you": round(q_you, 3),
                         "q_ai": round(q_best, 3), "loss": round(max(0.0, q_best - q_you), 3),
                         "state": self.public(st)})
        self.review = rows
        return rows

    # ------------------------------------------------------------------ what the page may see
    @staticmethod
    def public(st):
        """Hide what P1 can't see: both decks, all Eddies (face-down), the bot's hand and face-down Legends,
        and the bot's options."""
        for c in st["cards"]:
            owner, zone, face_up = c[1], c[2], c[4]
            if zone in ("deck", "eddies") or (owner == BOT and zone == "hand") or \
                    (owner == BOT and zone == "legends" and not face_up):
                c[0] = -1
        if st.get("decision") and st["decision"]["player"] != YOU:
            st["decision"]["options"] = []
        return st

    def view(self):
        st = self.public(json.loads(self.env.state_json()))
        return {"state": st, "cards": self.cards, "log": self.log, "evals": self.evals, "hint": self.hint,
                "can_undo": bool(self.snaps), "seed": self.seed, "decks": [self.you_name, self.bot_name],
                "over": self.env.over(), "bot_pilot": self.a.bot_pilot, "hint_pilot": self.a.hint_pilot}


def make_handler(S: Session, page: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            b = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                return self._send(200, page, "text/html")
            if self.path == "/api/cards":
                return self._send(200, json.dumps(S.cards))
            if self.path == "/api/decks":
                return self._send(200, json.dumps({"decks": deck_catalogue(), "you": S.you_path, "bot": S.bot_path}))
            if self.path == "/api/state":
                with S.lock:
                    return self._send(200, json.dumps(S.view()))
            self._send(404, '{"error":"not found"}')

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            try:
                with S.lock:
                    if self.path == "/api/choose":
                        S.choose(int(body["i"]))
                    elif self.path == "/api/hint":
                        S.get_hint()
                    elif self.path == "/api/undo":
                        S.undo()
                    elif self.path == "/api/new":
                        if body.get("swap"):
                            S.you_name, S.bot_name = S.bot_name, S.you_name
                            S.you_deck, S.bot_deck = S.bot_deck, S.you_deck
                            S.you_path, S.bot_path = S.bot_path, S.you_path
                        if body.get("you") or body.get("bot") or body.get("you_text"):
                            S.set_decks(body.get("you"), body.get("bot"), body.get("you_text"))
                        S.new_game()
                    elif self.path == "/api/review":
                        return self._send(200, json.dumps({"review": S.get_review(), "view": S.view()}))
                    else:
                        return self._send(404, '{"error":"not found"}')
                    return self._send(200, json.dumps(S.view()))
            except (Exception, SystemExit) as ex:  # keep the server alive; show the error on the page
                import traceback
                traceback.print_exc()
                return self._send(500, json.dumps({"error": f"{type(ex).__name__}: {ex}"}))
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--you", default="decks-extra/bbg-tuned.txt", help="your deck (.txt file or deck name); change it in the page too")
    ap.add_argument("--bot", default="decks-extra/maxtac-ai.txt", help="the bot's deck")
    ap.add_argument("--bot-pilot", default="netsearch:64", help="how hard the bot thinks (netsearch:N)")
    ap.add_argument("--hint-pilot", default="netsearch:256", help="how hard the hint thinks")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    print("Loading the engine and the AI...", flush=True)
    S = Session(a)
    page = (ROOT / "tools" / "play.html").read_text(encoding="utf-8")
    # one thread: the engine objects must stay on the thread that made them
    srv = HTTPServer(("127.0.0.1", a.port), make_handler(S, page))
    url = f"http://127.0.0.1:{a.port}"
    print(f"\nYou: {S.you_name}  vs  bot: {S.bot_name} ({a.bot_pilot})\nOpen {url}  (Ctrl+C here to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
