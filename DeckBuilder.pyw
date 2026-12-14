"""Deck Builder window: pick 3 Legends (or a color pattern), press Build, watch progress,
see the best deck. A simple front end for harness/build.py.

Double-click this file (Windows opens .pyw files without a console), or run:
    python DeckBuilder.pyw

It sets CPBOT_ENGINE (../cyberpunktcg_bott_trainer next to this folder), PYTHONUTF8 and,
when the Rust module is installed, CPBOT_RUST=1 for the build it starts. "AI player" picks who
plays the games: Fast (network alone + a re-check with network search), Full (network search
throughout) or Classic (the old search bot). Network modes use $CPAI_NET or m5/nets/round0/net.pt.
Builds are the same as from the command line: resumable, saved under
results/build-<name>-fast / -full / results/build-<name> (classic).

"Look up best known deck" answers instantly from results/m8/deck_index.json (results vs the ChoomBattler ladder first, then the
quick screen; refresh it with python tools\\deck_index.py). "Play this deck" opens tools/play.py with it.
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

HERE = Path(__file__).resolve().parent
ENGINE = os.environ.get("CPBOT_ENGINE") or str(HERE.parent / "cyberpunktcg_bott_trainer")
PYTHON = os.environ.get("CPAI_PYTHON") or sys.executable.replace("pythonw.exe", "python.exe")
COLOR_NAMES = {"red": "R", "green": "G", "blue": "B", "yellow": "Y"}
NET = os.environ.get("CPAI_NET") or str(HERE / "m5" / "nets" / "round0" / "net.pt")
# AI player modes: label -> (build.py arguments, results-folder tag, needs the network)
MODES = {
    "Fast: network player (~20 min with 8 generations)": (["--pilot", "net", "--deep-pilot", "netsearch:32"], "fast", True),
    "Full: network + search (~1.5 h with 8 generations, a bit stronger)": (
        ["--pilot", "netsearch:16", "--deep-pilot", "netsearch:32"], "full", True),
    "Classic: old search bot (fast but over-rates decks)": ([], "", False),
}


def load_legends():
    """[(display, title, color letter)] for every legal Legend, sorted by color then name."""
    sys.path.insert(0, ENGINE)
    try:
        from cpbot.cards import default_db
        db = default_db()
    except Exception as e:  # noqa: BLE001
        return [], f"Can't read the card list from {ENGINE}: {e}"
    out = []
    for c in db.legends():
        letter = COLOR_NAMES.get(c.color or "", "?")
        out.append((f"{c.title}  [{letter}]", c.title, letter))
    out.sort(key=lambda x: (x[2], x[1]))
    return out, None


def rust_available():
    try:
        r = subprocess.run([PYTHON, "-c", "import cprust"], capture_output=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


class App:
    def __init__(self, root):
        self.root = root
        root.title("Cyberpunk TCG Deck Builder")
        root.geometry("980x760")
        root.minsize(820, 600)
        self.proc = None
        self.q = queue.Queue()
        self.t0 = None
        self.report_path = None
        self.legends, err = load_legends()
        self.by_display = {d: t for d, t, _ in self.legends}
        self.rust = rust_available()

        pad = {"padx": 8, "pady": 4}
        self.main_nb = ttk.Notebook(root)
        self.main_nb.pack(fill="both", expand=True, padx=8, pady=(8, 4))
        self.build_tab = ttk.Frame(self.main_nb)
        topf = ttk.Frame(self.main_nb)
        self.main_nb.add(self.build_tab, text="  What to build  ")
        self.main_nb.add(topf, text="  Top decks  ")
        top = ttk.Frame(self.build_tab)
        top.pack(fill="x", **pad)

        # ---- what to build
        # what to build (3 Legends / color pattern); self.mode below is the AI player
        self.build_mode = tk.StringVar(value="legends")
        mf = ttk.LabelFrame(top, text="Legends")
        mf.pack(fill="x")
        ttk.Radiobutton(mf, text="3 Legends", variable=self.build_mode, value="legends",
                        command=self._mode_changed).grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Radiobutton(mf, text="Color pattern (every trio)", variable=self.build_mode, value="colors",
                        command=self._mode_changed).grid(row=0, column=1, sticky="w", padx=6, pady=4)

        self.leg_frame = ttk.Frame(mf)
        self.leg_frame.grid(row=1, column=0, columnspan=4, sticky="we", padx=6, pady=4)
        self.leg_boxes = []
        names = [d for d, _, _ in self.legends]
        for i in range(3):
            ttk.Label(self.leg_frame, text=f"Legend {i + 1}").grid(row=i, column=0, sticky="w")
            cb = ttk.Combobox(self.leg_frame, values=names, width=70)
            cb.grid(row=i, column=1, sticky="we", padx=6, pady=2)
            cb.bind("<KeyRelease>", lambda e, c=cb: self._filter(c))
            self.leg_boxes.append(cb)
        ttk.Label(self.leg_frame, text="Type part of a name to filter. [R]ed [G]reen [B]lue [Y]ellow.",
                  foreground="gray").grid(row=3, column=1, sticky="w", padx=6)

        self.col_frame = ttk.Frame(mf)
        ttk.Label(self.col_frame, text="Colors (3 letters from R G B Y, e.g. YYR):").grid(row=0, column=0, sticky="w")
        self.colors = tk.StringVar(value="YYR")
        ttk.Entry(self.col_frame, textvariable=self.colors, width=8).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(self.col_frame, text="Tries every legal trio with these colors (a broad scan).",
                  foreground="gray").grid(row=1, column=0, columnspan=2, sticky="w")

        # ---- options
        of = ttk.LabelFrame(top, text="Options")
        of.pack(fill="x", pady=(6, 0))
        ttk.Label(of, text="Generations").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        self.gens = tk.StringVar(value="")
        ttk.Spinbox(of, from_=1, to=20, textvariable=self.gens, width=5).grid(row=0, column=1, sticky="w")
        ttk.Label(of, text="(blank = default: 4 for Legends, 2 for colors)", foreground="gray").grid(row=0, column=2, sticky="w", padx=4)
        ttk.Label(of, text="Processes").grid(row=0, column=3, sticky="w", padx=(16, 6))
        self.procs = tk.StringVar(value=str(max(1, (os.cpu_count() or 4) - 2)))
        ttk.Spinbox(of, from_=1, to=64, textvariable=self.procs, width=5).grid(row=0, column=4, sticky="w")
        self.use_rust = tk.BooleanVar(value=self.rust)
        rb = ttk.Checkbutton(of, text="Rust engine (25x faster)" if self.rust else "Rust engine (not installed)",
                             variable=self.use_rust)
        rb.grid(row=0, column=5, sticky="w", padx=16)
        if not self.rust:
            rb.state(["disabled"])
        ttk.Label(of, text="AI player").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        self.has_net = Path(NET).exists() and self.rust
        modes = list(MODES) if self.has_net else [m for m in MODES if not MODES[m][2]]
        self.mode = tk.StringVar(value=modes[0])
        ttk.Combobox(of, textvariable=self.mode, values=modes, state="readonly", width=58).grid(
            row=1, column=1, columnspan=5, sticky="w")
        ttk.Label(of, text="Generations: 8 recommended with the network player." if self.has_net else
                  f"Network player not found ({NET}); only the classic bot is available.",
                  foreground="gray").grid(row=2, column=1, columnspan=5, sticky="w")

        # ---- buttons
        bf = ttk.Frame(top)
        bf.pack(fill="x", pady=6)
        self.btn_plan = ttk.Button(bf, text="Plan / time estimate", command=lambda: self.start(plan=True))
        self.btn_plan.pack(side="left")
        self.btn_build = ttk.Button(bf, text="Build", command=lambda: self.start(plan=False))
        self.btn_build.pack(side="left", padx=6)
        self.btn_stop = ttk.Button(bf, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left")
        self.btn_lookup = ttk.Button(bf, text="Look up best known deck (instant)", command=self.lookup)
        self.btn_lookup.pack(side="left", padx=(18, 0))
        ttk.Button(bf, text="Open results folder", command=lambda: self._open(HERE / "results")).pack(side="right")

        # ---- progress
        pf = ttk.Frame(self.build_tab)
        pf.pack(fill="x", **pad)
        self.stage = tk.StringVar(value="Ready." if not err else err)
        ttk.Label(pf, textvariable=self.stage, font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.bar = ttk.Progressbar(pf, mode="determinate", maximum=100)
        self.bar.pack(fill="x", pady=3)
        self.detail = tk.StringVar(value="")
        ttk.Label(pf, textvariable=self.detail, foreground="gray").pack(anchor="w")

        # ---- result + log
        nb = ttk.Notebook(self.build_tab)
        nb.pack(fill="both", expand=True, **pad)
        res = ttk.Frame(nb)
        logf = ttk.Frame(nb)
        nb.add(res, text="Result")
        nb.add(logf, text="Log")
        self.nb = nb
        self.headline = tk.StringVar(value="Build a deck to see the result here.")
        ttk.Label(res, textvariable=self.headline, wraplength=900, font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=4)
        rbf = ttk.Frame(res)
        rbf.pack(fill="x")
        self.btn_report = ttk.Button(rbf, text="Open full report", state="disabled",
                                     command=lambda: self._open(self.report_path))
        self.btn_report.pack(side="left")
        self.btn_deck = ttk.Button(rbf, text="Open decklist file", state="disabled",
                                   command=lambda: self._open(self.deck_path))
        self.btn_deck.pack(side="left", padx=6)
        self.btn_folder = ttk.Button(rbf, text="Open build folder", state="disabled",
                                     command=lambda: self._open(self.report_path.parent))
        self.btn_folder.pack(side="left")
        self.btn_play = ttk.Button(rbf, text="▶ Play this deck vs the AI", state="disabled", command=self.play)
        self.btn_play.pack(side="left", padx=(18, 0))
        self.deck_path = None
        self.deck_text = tk.Text(res, height=20, wrap="word", font=("Consolas", 10))
        self.deck_text.pack(fill="both", expand=True, pady=4)
        self.log = tk.Text(logf, wrap="none", font=("Consolas", 9))
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)

        self._build_top_tab(topf)
        self._mode_changed()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(200, self.poll)

    # ------------------------------------------------------------------ inputs
    def _mode_changed(self):
        if self.build_mode.get() == "legends":
            self.col_frame.grid_forget()
            self.leg_frame.grid(row=1, column=0, columnspan=4, sticky="we", padx=6, pady=4)
            self.btn_lookup.state(["!disabled"])
        else:
            self.leg_frame.grid_forget()
            self.col_frame.grid(row=1, column=0, columnspan=4, sticky="we", padx=6, pady=4)
            self.btn_lookup.state(["disabled"])

    def _titles(self):
        """The 3 chosen Legend titles, or ValueError with a message for the user."""
        titles = []
        for cb in self.leg_boxes:
            v = cb.get().strip()
            if v in self.by_display:
                titles.append(self.by_display[v])
            elif v:
                hits = [t for d, t, _ in self.legends if v.lower() in d.lower()]
                if len(hits) != 1:
                    raise ValueError(f"'{v}' matches {len(hits)} Legends; pick one from the list.")
                titles.append(hits[0])
        if len(titles) != 3:
            raise ValueError("Pick 3 Legends.")
        if len(set(titles)) != 3:
            raise ValueError("Pick 3 different Legends.")
        return titles

    def _filter(self, cb):
        txt = cb.get().lower()
        cb["values"] = [d for d, _, _ in self.legends if txt in d.lower()] or [d for d, _, _ in self.legends]

    def _args(self, plan):
        args = [PYTHON, "-u", str(HERE / "harness" / "build.py")]
        if self.build_mode.get() == "legends":
            args += ["--legends", *self._titles()]
        else:
            c = self.colors.get().strip().upper()
            if not re.fullmatch(r"[RGBY]{3}", c):
                raise ValueError("Colors must be 3 letters from R, G, B, Y (for example YYR).")
            args += ["--colors", c]
        if self.gens.get().strip():
            args += ["--generations", str(int(self.gens.get()))]
        args += ["--procs", str(int(self.procs.get()))]
        # M9: build against the real ChoomBattler ladder mix
        args += ["--decks", str(HERE / "decks-ladder"), "--weights", str(HERE / "decks-ladder" / "weights.json")]
        extra, tag, _ = MODES[self.mode.get()]
        args += extra + (["--tag", tag] if tag else [])
        if plan:
            args.append("--plan")
        return args

    # ------------------------------------------------------------------ running
    def start(self, plan):
        if self.proc:
            return
        try:
            args = self._args(plan)
        except ValueError as e:
            messagebox.showerror("Deck Builder", str(e))
            return
        env = dict(os.environ, CPBOT_ENGINE=ENGINE, PYTHONUTF8="1")
        env.pop("CPBOT_RUST", None)
        if self.use_rust.get() or MODES[self.mode.get()][2]:
            env["CPBOT_RUST"] = "1"
        if MODES[self.mode.get()][2]:
            env["CPAI_NET"] = NET
        self.log.delete("1.0", "end")
        self._log("> " + " ".join(f'"{a}"' if " " in a else a for a in args[1:]) + "\n")
        self.report_path = None
        self.deck_path = None
        for b in (self.btn_report, self.btn_deck, self.btn_folder, self.btn_play):
            b.state(["disabled"])
        self.bar["value"] = 0
        self.stage.set("Planning..." if plan else "Starting...")
        self.detail.set("")
        self.t0 = time.time()
        self.plan_mode = plan
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(args, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self.btn_build.state(["disabled"])
        self.btn_plan.state(["disabled"])
        self.btn_stop.state(["!disabled"])
        self.nb.select(1 if plan else 1)

    def _reader(self, proc):
        for line in proc.stdout:
            self.q.put(line)
        proc.wait()
        self.q.put(None)

    def stop(self):
        if not self.proc:
            return
        pid = self.proc.pid
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            self.proc.terminate()
        self.stage.set("Stopped. Press Build again with the same choices to continue where it left off.")

    def poll(self):
        try:
            while True:
                line = self.q.get_nowait()
                if line is None:
                    self._finished()
                    break
                self._log(line)
                self._parse(line)
        except queue.Empty:
            pass
        if self.proc and self.t0:
            el = int(time.time() - self.t0)
            self.root.title(f"Cyberpunk TCG Deck Builder - running {el // 60}:{el % 60:02d}")
        self.root.after(200, self.poll)

    def _parse(self, line):
        s = line.strip()
        m = re.match(r"(\d+)/(\d+) games, (\d+)s elapsed, ~(\d+)s left", s)
        if m:
            i, n, el, left = map(int, m.groups())
            self.bar["value"] = 100 * i / max(1, n)
            self.detail.set(f"{i:,} of {n:,} games in this step · about {left // 60}m {left % 60}s left in this step")
            return
        if re.match(r"(Screening|Generation \d+) round \d+:", s) or s.startswith(("Deep check at", "Re-check at")):
            self.stage.set("Deep check (fair test at the strong setting)" if s.startswith("Deep") else
                           "Re-check (best decks replayed with the stronger player)" if s.startswith("Re-check") else
                           s.split(":")[0])
            self.bar["value"] = 0
            self.detail.set(s)
        elif s.startswith("best after generation"):
            self.detail.set(s)
        elif s.startswith("estimated time"):
            self.stage.set("Plan: " + s)
        elif s.startswith("Report:"):
            self.report_path = (HERE / s.split("Report:", 1)[1].strip()).resolve()

    def _finished(self):
        code = self.proc.returncode if self.proc else None
        self.proc = None
        self.btn_build.state(["!disabled"])
        self.btn_plan.state(["!disabled"])
        self.btn_stop.state(["disabled"])
        self.root.title("Cyberpunk TCG Deck Builder")
        if self.plan_mode:
            if code == 0:
                self.headline.set("Plan shown in the Log tab. Press Build to run it.")
            return
        if self.report_path and self.report_path.exists():
            self.bar["value"] = 100
            self.stage.set("Done.")
            self._show_result()
            self._show_result_tab()
        elif code not in (0, None) and not self.stage.get().startswith("Stopped"):
            self.stage.set(f"The build stopped with an error (code {code}). See the Log tab.")

    def _show_result(self):
        rep = self.report_path.read_text(encoding="utf-8")
        best = re.search(r"\*\*Best deck: (.+?)\*\*", rep)
        fair = re.search(r"\*\*Fair win rate vs the meta[^*]*\*\*[^\n]*", rep)
        lines = []
        if best:
            lines.append(f"Best deck: {best.group(1)}")
        if fair:
            lines.append(fair.group(0).replace("**", ""))
        self.headline.set("\n".join(lines) or "Done.")
        deck = (self.report_path.parent / "best.txt")
        txt = deck.read_text(encoding="utf-8") if deck.exists() else ""
        mt = re.search(r"\| Opponent \| Win rate \| Games \|\n\|---\|---\|---\|\n((?:\|.*\|\n)+)", rep)
        if mt:
            txt += "\n// Matchups at the strong setting\n"
            for row in mt.group(1).strip().splitlines():
                cells = [c.strip() for c in row.strip("|").split("|")]
                txt += f"//   {cells[0]}: {cells[1]} ({cells[2]} games)\n"
        self.deck_text.delete("1.0", "end")
        self.deck_text.insert("1.0", txt)
        self.deck_path = deck if deck.exists() else None
        for b in (self.btn_report, self.btn_folder):
            b.state(["!disabled"])
        for b in (self.btn_deck, self.btn_play):
            b.state(["!disabled"] if self.deck_path else ["disabled"])

    # ------------------------------------------------------------------ M8 lookup + play
    def lookup(self):
        """Show the best known deck for the 3 chosen Legends from results/m8/deck_index.json."""
        try:
            titles = self._titles()
        except ValueError as e:
            messagebox.showerror("Deck Builder", str(e))
            return
        idx = self._load_index()
        if idx is None:
            return
        self.show_entry(idx.get("|".join(sorted(titles))), titles)

    def _load_index(self):
        idx_file = HERE / "results" / "m8" / "deck_index.json"
        if not idx_file.exists():
            messagebox.showerror("Deck Builder", "No deck index yet. Run:  python tools\\deck_index.py")
            return None
        return json.loads(idx_file.read_text(encoding="utf-8"))

    def show_entry(self, e, titles):
        """Show one deck_index entry on the Result tab."""
        self.report_path = None
        for b in (self.btn_report, self.btn_folder):
            b.state(["disabled"])
        if not e:
            self.headline.set("No deck known for these Legends (not a legal trio?). Press Build to make one.")
            self.deck_path = None
            for b in (self.btn_deck, self.btn_play):
                b.state(["disabled"])
            self.deck_text.delete("1.0", "end")
            self._show_result_tab()
            return
        wr = e["win_rate"]
        verdict = "meets the 50% goal" if wr >= 50 else "below the 50% goal"
        if e.get("meta") == "ladder" and e["source"] == "quick screen":
            head = (f"Rough estimate: {wr:.1f}% vs the real ChoomBattler ladder (quick screen, fast player, "
                    f"{e.get('games', '?')} games, no tuning). Press Build for a tuned deck (Fast mode, ~15-20 min).")
        elif e.get("meta", "old") == "ladder":
            ci = f", 95% range {e['ci']}" if e.get("ci") else ""
            how = "full build" if e["source"] == "full build" else f"ladder test, {e.get('games', '?')} games"
            head = f"Best known deck: {wr:.1f}% vs the real ChoomBattler ladder ({how}{ci}) → {verdict}."
        elif e["source"] == "quick screen":
            head = (f"Old estimate only: {wr:.1f}% vs our old self-play meta (quick screen), NOT the real ladder. "
                    "Press Build for a deck tuned vs the ladder (Fast mode, ~15-20 min).")
        else:
            ci = f", 95% range {e['ci']}" if e.get("ci") else ""
            head = (f"{wr:.1f}% vs our OLD self-play meta ({e['source']}{ci}), not tested vs the real ladder. "
                    "Press Build for a deck tuned vs the ladder (Fast mode, ~15-20 min).")
        if e.get("folder"):
            rep = HERE / "results" / e["folder"] / "report.md"
            if rep.exists():
                self.report_path = rep
                for b in (self.btn_report, self.btn_folder):
                    b.state(["!disabled"])
        self.headline.set(head)
        self.deck_path = HERE / e["file"]
        txt = self.deck_path.read_text(encoding="utf-8") if self.deck_path.exists() else "(deck file missing)"
        self.deck_text.delete("1.0", "end")
        self.deck_text.insert("1.0", f"// {e['file']}\n" + txt)
        for b in (self.btn_deck, self.btn_play):
            b.state(["!disabled"] if self.deck_path.exists() else ["disabled"])
        self.stage.set("Looked up: " + " / ".join(t.split(" - ")[0] for t in titles))
        self._show_result_tab()

    def _show_result_tab(self):
        self.main_nb.select(self.build_tab)
        self.nb.select(0)

    # ------------------------------------------------------------------ Top decks tab
    def _build_top_tab(self, f):
        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=4)
        ttk.Label(bar, text="Best decks vs the real ChoomBattler ladder mix (our simulator, strong AI on both sides)",
                  font=("TkDefaultFont", 10, "bold")).pack(side="left")
        self.top_old = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Also show old-meta builds", variable=self.top_old,
                        command=self.refresh_top).pack(side="right")
        ttk.Button(bar, text="Refresh", command=self.refresh_top).pack(side="right", padx=6)

        pw = ttk.PanedWindow(f, orient="vertical")
        pw.pack(fill="both", expand=True)
        tf = ttk.Frame(pw)
        cols = ("rank", "legends", "rate", "ci", "how")
        self.top_tree = ttk.Treeview(tf, columns=cols, show="headings", height=9, selectmode="browse")
        for c, txt, w, anchor in (("rank", "#", 36, "center"), ("legends", "Legends", 520, "w"),
                                  ("rate", "Win rate", 80, "center"), ("ci", "95% range", 90, "center"),
                                  ("how", "Measured by", 190, "w")):
            self.top_tree.heading(c, text=txt)
            self.top_tree.column(c, width=w, anchor=anchor, stretch=(c == "legends"))
        ysb = ttk.Scrollbar(tf, command=self.top_tree.yview)
        self.top_tree.configure(yscrollcommand=ysb.set)
        ysb.pack(side="right", fill="y")
        self.top_tree.pack(fill="both", expand=True)
        self.top_tree.bind("<<TreeviewSelect>>", self._top_selected)
        self.top_tree.bind("<Double-1>", lambda ev: self._top_open_result())
        pw.add(tf, weight=1)

        df = ttk.Frame(pw)
        bf = ttk.Frame(df)
        bf.pack(fill="x", pady=4)
        self.top_btns = [
            ttk.Button(bf, text="▶ Play this deck vs the AI", command=self._top_play),
            ttk.Button(bf, text="Copy decklist for ChoomBattler", command=self._top_copy),
            ttk.Button(bf, text="Show on Result tab", command=self._top_open_result),
            ttk.Button(bf, text="Open full report", command=self._top_report),
        ]
        for i, b in enumerate(self.top_btns):
            b.pack(side="left", padx=(0 if i == 0 else 6, 0))
            b.state(["disabled"])
        self.top_text = tk.Text(df, height=14, wrap="word", font=("Consolas", 10))
        self.top_text.pack(fill="both", expand=True)
        pw.add(df, weight=1)
        self.top_entries = {}
        self.refresh_top()

    def refresh_top(self):
        f = HERE / "results" / "m8" / "deck_index.json"
        idx = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        show_old = self.top_old.get()
        rows = [e for e in idx.values() if e["source"] != "quick screen"
                and (e.get("meta") == "ladder" or show_old)]
        rows.sort(key=lambda e: (e.get("meta") != "ladder", -e["win_rate"]))
        self.top_tree.delete(*self.top_tree.get_children())
        self.top_entries = {}
        for i, e in enumerate(rows, 1):
            if e.get("meta") == "ladder":
                how = ("full build (1,200 games)" if e["source"] == "full build"
                       else f"ladder test ({e.get('games', '?')} games)")
            else:
                how = f"OLD meta: {e['source']}"
            iid = self.top_tree.insert("", "end", values=(i, " / ".join(e["legends"]), f"{e['win_rate']:.1f}%",
                                                          e.get("ci", ""), how))
            self.top_entries[iid] = e
        self.top_text.delete("1.0", "end")
        self.top_text.insert("1.0", f"{len(rows)} decks. Click one to see its list; double-click to open it on the "
                                    "Result tab.\nAfter new builds: run  python tools\\deck_index.py  and press Refresh.")
        for b in self.top_btns:
            b.state(["disabled"])

    def _top_entry(self):
        sel = self.top_tree.selection()
        return self.top_entries.get(sel[0]) if sel else None

    def _top_selected(self, _ev=None):
        e = self._top_entry()
        if not e:
            return
        p = HERE / e["file"]
        ok = p.exists()
        self.top_text.delete("1.0", "end")
        self.top_text.insert("1.0", f"// {e['file']}\n" + (p.read_text(encoding="utf-8") if ok else "(deck file missing)"))
        for b in self.top_btns[:2]:
            b.state(["!disabled"] if ok else ["disabled"])
        self.top_btns[2].state(["!disabled"])
        rep = HERE / "results" / e["folder"] / "report.md" if e.get("folder") else None
        self.top_btns[3].state(["!disabled"] if rep and rep.exists() else ["disabled"])

    def _top_open_result(self):
        e = self._top_entry()
        if e:
            self.show_entry(e, e["legends"])

    def _top_play(self):
        e = self._top_entry()
        if e:
            self.deck_path = HERE / e["file"]
            self.play()

    def _top_report(self):
        e = self._top_entry()
        if e and e.get("folder"):
            self._open(HERE / "results" / e["folder"] / "report.md")

    def _top_copy(self):
        """Copy the list as plain text in ChoomBattler's naming style ("Padre: Man of the Cross")."""
        e = self._top_entry()
        p = HERE / e["file"] if e else None
        if not p or not p.exists():
            return
        lines = []
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or (ln.startswith("//") and "Legends" not in ln and "(" not in ln
                                                 and len(ln) > 40):
                continue
            if ln.startswith("//"):
                lines.append(ln)
                continue
            n, _, name = ln.partition(" ")
            lines.append(f"{n} {name.replace(' - ', ': ', 1)}")
        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(lines) + "\n")
        self.stage.set("Decklist copied - paste it into ChoomBattler's deck builder (Import).")

    def play(self):
        """Open tools/play.py (play vs the AI in the browser) with the shown deck as your deck."""
        if not self.deck_path or not Path(self.deck_path).exists():
            return
        if self.proc and not messagebox.askyesno(
                "Deck Builder", "A build is running and also uses the GPU, so the AI will think slowly. Play anyway?"):
            return
        env = dict(os.environ, CPBOT_ENGINE=ENGINE, PYTHONUTF8="1", CPBOT_RUST="1", CPAI_NET=NET)
        # own console window: close it to stop the game server
        subprocess.Popen([PYTHON, str(HERE / "tools" / "play.py"), "--you", str(self.deck_path)], cwd=HERE, env=env,
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        self.stage.set("Starting the game in your browser... (close the black console window to stop it)")

    def _log(self, text):
        at_end = self.log.yview()[1] > 0.98
        self.log.insert("end", text)
        if at_end:
            self.log.see("end")

    def _open(self, path):
        if not path:
            return
        path = Path(path)
        if os.name == "nt":
            os.startfile(path)  # noqa: S606
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def on_close(self):
        if self.proc and not messagebox.askyesno("Deck Builder", "A build is running. Stop it and close? "
                                                 "(You can continue it later with the same choices.)"):
            return
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista" if os.name == "nt" else "clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()
