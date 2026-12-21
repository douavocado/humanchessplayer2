"""Tkinter GUI for the human-likeness diagnostic, simulator, and off-policy tools.

Run:  venv/bin/python -m cheat_detection.gui

Tabs:
- **Diagnostic**: profile a Lichess or Chess.com account (or local PGN) against
  a human baseline with z-score overview and per-feature distribution drill-down.
- **Simulation**: configure self-play or human-seeded branch rollouts
  (`simulation.run --seed-pgn`) and hand finished PGNs straight to Diagnostic.
- **Sessions**: slice real bot games from `logs/game_history.jsonl` by session,
  date, site, or git commit (`analyze session`), and load the report into
  Diagnostic.
- **Off-Policy & Suite**: run teacher-forcing replay on real human games
  (`analyze replay`) or the fast position Monte Carlo regression suite
  (`analyze suite`).
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from common.platform_compat import process_group_popen_kwargs, terminate_process_group
from common.window_icon import apply_window_icon

from .analyze import parse_tc_seconds
from .config import AnalysisConfig  # noqa: E402
from .fetch_session import parse_iso_timestamp
from .orchestrate import DiagnosticSpec, run_diagnostic, save_result  # noqa: E402
from .pgn_loader import TimeControlMismatchError
from .position_suite import DEFAULT_SUITE_PATH
from .report import FEATURE_META  # noqa: E402

_HERE = os.path.dirname(__file__)


class DiagnosticGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Bot human-likeness diagnostic")
        self.root.geometry("1150x780")
        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.last_result = None
        self.sim_proc: subprocess.Popen | None = None
        self.sess_proc: subprocess.Popen | None = None
        self.off_proc: subprocess.Popen | None = None
        self.sess_report_json: str = ""
        self.off_report_json: str = ""

        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True)
        self.nb = nb
        self.tab_diag = ttk.Frame(nb)
        self.tab_sim = ttk.Frame(nb)
        self.tab_sess = ttk.Frame(nb)
        self.tab_off = ttk.Frame(nb)
        nb.add(self.tab_diag, text="Diagnostic")
        nb.add(self.tab_sim, text="Simulation")
        nb.add(self.tab_sess, text="Sessions (Real Games)")
        nb.add(self.tab_off, text="Off-Policy & Suite")

        self._build_inputs()
        self._build_examples()
        self._build_body()
        self._build_sim_tab()
        self._build_session_tab()
        self._build_offpolicy_tab()
        self.root.after(120, self._drain_queue)

    # ---------------------------------------------------------------- inputs
    def _build_inputs(self):
        f = ttk.LabelFrame(self.tab_diag, text="Configuration", padding=8)
        f.pack(fill="x", padx=8, pady=(8, 4))

        self.v_user = tk.StringVar(value="JXu2019")
        self.v_site = tk.StringVar(value="lichess")
        self.v_since = tk.StringVar(value="")
        self.v_until = tk.StringVar(value="")
        self.v_rmin = tk.StringVar(value="2300")
        self.v_rmax = tk.StringVar(value="9999")
        self.v_perf = tk.StringVar(value="bullet")
        self.v_tc = tk.StringVar(value="60+0")
        # Defaults = the 2300+ any-player corpus/baseline (51.3k units, 60+0).
        self.v_baseline = tk.StringVar(
            value=os.path.join(_HERE, "baselines", "bullet_1plus0_2300_plus.json"))
        self.v_corpus = tk.StringVar(
            value=os.path.join(_HERE, "corpora", "bullet_1plus0_2300_plus.pgn"))
        self.v_botpgn = tk.StringVar(value="")
        self.v_botmax = tk.StringVar(value="300")
        # Blank = use the whole corpus. A cap starves *filtered* baselines:
        # 250 games hold only ~a dozen units of a narrow opponent/diff slice.
        self.v_basemax = tk.StringVar(value="")
        self.v_depth = tk.StringVar(value="10")
        self.v_multipv = tk.StringVar(value="5")
        self.v_workers = tk.StringVar(value="1")
        self.v_test = tk.StringVar(value="effect-size")
        self.v_alpha = tk.StringVar(value="0.05")
        self.v_oppmin = tk.StringVar(value="")
        self.v_oppmax = tk.StringVar(value="")
        self.v_diffmin = tk.StringVar(value="")
        self.v_diffmax = tk.StringVar(value="")

        def row(r, label, var, width=22, browse=None):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", padx=4, pady=2)
            e = ttk.Entry(f, textvariable=var, width=width)
            e.grid(row=r, column=1, sticky="w", padx=4, pady=2)
            if browse:
                ttk.Button(f, text="...", width=3,
                           command=browse).grid(row=r, column=2, sticky="w")
            return e

        ttk.Label(f, text="Account / Site").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        acc = ttk.Frame(f)
        acc.grid(row=0, column=1, columnspan=2, sticky="w", padx=4, pady=2)
        ttk.Entry(acc, textvariable=self.v_user, width=20).pack(side="left")
        ttk.Label(acc, text="  site").pack(side="left")
        ttk.Combobox(acc, textvariable=self.v_site, width=10, state="readonly",
                     values=["lichess", "chess_com"]).pack(side="left", padx=(4, 0))
        ttk.Label(acc, text="  since").pack(side="left")
        ttk.Entry(acc, textvariable=self.v_since, width=11).pack(side="left", padx=(4, 0))
        ttk.Label(acc, text="until").pack(side="left", padx=(6, 0))
        ttk.Entry(acc, textvariable=self.v_until, width=11).pack(side="left", padx=(4, 0))
        ttk.Label(acc, text="(YYYY-MM-DD, optional)", foreground="#888").pack(side="left", padx=(4, 0))
        ttk.Label(f, text="Rating band").grid(row=1, column=0, sticky="w", padx=4)
        rb = ttk.Frame(f)
        rb.grid(row=1, column=1, sticky="w")
        ttk.Entry(rb, textvariable=self.v_rmin, width=6).pack(side="left")
        ttk.Label(rb, text=" to ").pack(side="left")
        ttk.Entry(rb, textvariable=self.v_rmax, width=6).pack(side="left")
        ttk.Label(f, text="Time control").grid(row=2, column=0, sticky="w", padx=4)
        tcf = ttk.Frame(f)
        tcf.grid(row=2, column=1, sticky="w", padx=4)
        ttk.Combobox(tcf, textvariable=self.v_perf, width=12, state="readonly",
                     values=["bullet", "blitz", "rapid", "classical"]).pack(side="left")
        ttk.Label(tcf, text="  exact clock").pack(side="left")
        ttk.Entry(tcf, textvariable=self.v_tc, width=8).pack(side="left", padx=(4, 0))
        ttk.Label(tcf, text="(e.g. 60+0; blank = whole category)",
                  foreground="#888").pack(side="left", padx=(4, 0))

        row(3, "Baseline JSON", self.v_baseline, 48,
            browse=lambda: self._pick(self.v_baseline, [("JSON", "*.json")]))
        row(4, "Corpus PGN (to build baseline)", self.v_corpus, 48,
            browse=lambda: self._pick(self.v_corpus, [("PGN", "*.pgn")]))
        row(5, "Bot PGN (blank = fetch)", self.v_botpgn, 48,
            browse=lambda: self._pick(self.v_botpgn, [("PGN", "*.pgn")]))

        adv = ttk.Frame(f)
        adv.grid(row=6, column=0, columnspan=3, sticky="w", pady=(4, 0))
        for lbl, var, w in [("Bot games", self.v_botmax, 6),
                            ("Baseline games", self.v_basemax, 6),
                            ("Depth", self.v_depth, 5),
                            ("MultiPV", self.v_multipv, 5),
                            # parallel engine processes; ~cores/2 is a good max
                            ("Workers", self.v_workers, 5)]:
            ttk.Label(adv, text=lbl).pack(side="left", padx=(8, 2))
            ttk.Entry(adv, textvariable=var, width=w).pack(side="left")
        # effect-size: flag |z| >= 2 vs human spread (sample-size independent).
        # Welch t-test: flag p < alpha; sensitivity grows with more games.
        ttk.Label(adv, text="Test").pack(side="left", padx=(8, 2))
        ttk.Combobox(adv, textvariable=self.v_test, width=11, state="readonly",
                     values=["effect-size", "Welch t-test"]).pack(side="left")
        ttk.Label(adv, text="α").pack(side="left", padx=(8, 2))
        ttk.Entry(adv, textvariable=self.v_alpha, width=5).pack(side="left")

        # Optional pair-level unit filters; applied to BOTH the human baseline
        # (when it's built this run) and the bot's games, so the populations
        # stay comparable. Blank = off.
        flt = ttk.Frame(f)
        flt.grid(row=7, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(flt, text="Filters (optional):  opponent Elo").pack(side="left")
        for lbl, var in (("min", self.v_oppmin), ("max", self.v_oppmax)):
            ttk.Label(flt, text=lbl, foreground="#888").pack(side="left", padx=(4, 1))
            ttk.Entry(flt, textvariable=var, width=6).pack(side="left")
        ttk.Label(flt, text="Elo diff (self−opp)").pack(side="left", padx=(10, 0))
        for lbl, var in (("min", self.v_diffmin), ("max", self.v_diffmax)):
            ttk.Label(flt, text=lbl, foreground="#888").pack(side="left", padx=(4, 1))
            ttk.Entry(flt, textvariable=var, width=6).pack(side="left")
        ttk.Label(flt, text="blank = open end; e.g. diff max −200 = outrated by ≥200",
                  foreground="#888").pack(side="left", padx=(8, 0))

        btns = ttk.Frame(f)
        btns.grid(row=8, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.run_btn = ttk.Button(btns, text="Run diagnostic", command=self._on_run)
        self.run_btn.pack(side="left", padx=4)
        ttk.Button(btns, text="Open report JSON...",
                   command=self._open_report).pack(side="left", padx=4)
        ttk.Button(btns, text="Save report...",
                   command=self._save_report).pack(side="left", padx=4)
        self.phase_lbl = ttk.Label(btns, text="idle", foreground="#888")
        self.phase_lbl.pack(side="left", padx=12)

    def _pick(self, var, types):
        path = filedialog.askopenfilename(filetypes=types + [("All", "*.*")])
        if path:
            var.set(path)

    # -------------------------------------------------------------- examples
    def _build_examples(self):
        f = ttk.LabelFrame(
            self.tab_diag,
            text="Data source examples — read-only, copy/paste (shows the granularity needed)",
            padding=8)
        f.pack(fill="x", padx=8, pady=(0, 4))
        f.columnconfigure(1, weight=1)

        # Bot games: Lichess user API, built live from the fields above.
        ttk.Label(f, text="Bot games (Lichess API):").grid(row=0, column=0, sticky="w", padx=4)
        self.v_apilink = tk.StringVar()
        ttk.Entry(f, textvariable=self.v_apilink, state="readonly").grid(
            row=0, column=1, sticky="we", padx=4)
        ttk.Button(f, text="Copy", width=6,
                   command=lambda: self._copy(self.v_apilink.get())).grid(row=0, column=2, padx=2)

        # Human corpus: raw database dump (filtered later by fetch_corpus).
        ttk.Label(f, text="Human corpus (DB dump):").grid(row=1, column=0, sticky="w", padx=4)
        self.v_dumplink = tk.StringVar(
            value="https://database.lichess.org/standard/"
                  "lichess_db_standard_rated_2026-05.pgn.zst")
        ttk.Entry(f, textvariable=self.v_dumplink, state="readonly").grid(
            row=1, column=1, sticky="we", padx=4)
        ttk.Button(f, text="Copy", width=6,
                   command=lambda: self._copy(self.v_dumplink.get())).grid(row=1, column=2, padx=2)

        ttk.Label(
            f, foreground="#888",
            text="API link returns full PGNs with clocks for one account+speed. "
                 "The dump is every rated game — fetch_corpus filters it to your "
                 "rating band + time control before it becomes a baseline.",
        ).grid(row=2, column=1, sticky="w", padx=4, pady=(2, 0))

        for v in (self.v_user, self.v_site, self.v_perf, self.v_botmax):
            v.trace_add("write", lambda *_: self._refresh_links())
        self._refresh_links()

    def _refresh_links(self):
        user = self.v_user.get().strip() or "<username>"
        if self.v_site.get() == "chess_com":
            self.v_apilink.set(
                f"https://api.chess.com/pub/player/{user.lower()}/games/archives")
        else:
            self.v_apilink.set(
                f"https://lichess.org/api/games/user/{user}"
                f"?rated=true&perfType={self.v_perf.get()}&clocks=true"
                f"&max={self.v_botmax.get()}")

    def _copy(self, text: str):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    # ------------------------------------------------------------------ body
    def _build_body(self):
        body = ttk.Frame(self.tab_diag)
        body.pack(fill="both", expand=True, padx=8, pady=4)

        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        self.verdict = ttk.Label(left, text="", font=("TkDefaultFont", 11, "bold"))
        self.verdict.pack(anchor="w")
        chart_bar = ttk.Frame(left)
        chart_bar.pack(anchor="w", pady=(2, 0))
        ttk.Button(chart_bar, text="⟵ Overview",
                   command=self._show_overview).pack(side="left")
        self.chart_hint = ttk.Label(
            chart_bar, foreground="#888",
            text="  click a feature in the table to see its distribution")
        self.chart_hint.pack(side="left")
        self.fig = Figure(figsize=(5.5, 5.2), dpi=96)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._draw_empty()

        right = ttk.Frame(body)
        right.pack(side="right", fill="both", expand=True, padx=(8, 0))
        cols = ("feature", "human", "bot", "z", "p", "vratio", "vp")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=16)
        for c, txt, w in [("feature", "Feature", 200), ("human", "Human m±sd", 115),
                          ("bot", "Bot", 75), ("z", "z", 55), ("p", "p (Welch)", 75),
                          ("vratio", "σ ratio", 60), ("vp", "var p", 65)]:
            self.tree.heading(c, text=txt)
            self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_feature_select)

        logf = ttk.LabelFrame(self.tab_diag, text="Log", padding=4)
        logf.pack(fill="x", padx=8, pady=(0, 8))
        self.log = tk.Text(logf, height=8, wrap="word")
        self.log.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        sb.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=sb.set)

    def _draw_empty(self):
        self.ax.clear()
        self.ax.text(0.5, 0.5, "Run a diagnostic to see divergences",
                     ha="center", va="center", color="#999")
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw()

    # ---------------------------------------------------------- simulation tab
    def _build_sim_tab(self):
        from common.constants import DIFFICULTY, MOUSE_QUICKNESS, QUICKNESS
        t = self.tab_sim

        gen = ttk.LabelFrame(t, text="Match", padding=8)
        gen.pack(fill="x", padx=8, pady=(8, 4))
        self.s_games = tk.StringVar(value="20")
        self.s_tc = tk.StringVar(value="60+0")
        self.s_seed = tk.StringVar(value="0")
        self.s_workers = tk.StringVar(value="5")
        self.s_sides = tk.StringVar(value="alternate")
        self.s_out = tk.StringVar(value="")
        self.s_full = tk.BooleanVar(value=False)
        self.s_seedpgn = tk.StringVar(value="")
        self.s_seedrmin = tk.StringVar(value="2500")
        self.s_seedrmax = tk.StringVar(value="2800")
        self.s_bplymin = tk.StringVar(value="16")
        self.s_bplymax = tk.StringVar(value="36")
        row = ttk.Frame(gen)
        row.pack(anchor="w")
        for lbl, var, w in [("Games", self.s_games, 6), ("TC", self.s_tc, 7),
                            ("Seed", self.s_seed, 7), ("Workers", self.s_workers, 5)]:
            ttk.Label(row, text=lbl).pack(side="left", padx=(8, 2))
            ttk.Entry(row, textvariable=var, width=w).pack(side="left")
        ttk.Label(row, text="Sides").pack(side="left", padx=(8, 2))
        ttk.Combobox(row, textvariable=self.s_sides, width=10, state="readonly",
                     values=["fixed", "alternate"]).pack(side="left")
        ttk.Checkbutton(row, text="Simulate full (no adjudication)",
                        variable=self.s_full).pack(side="left", padx=(10, 0))
        row2 = ttk.Frame(gen)
        row2.pack(anchor="w", fill="x", pady=(4, 0))
        ttk.Label(row2, text="Output PGN (blank = auto)").pack(side="left", padx=(8, 2))
        ttk.Entry(row2, textvariable=self.s_out, width=52).pack(side="left")
        ttk.Label(row2, foreground="#888",
                  text="  workers each own an engine pair — keep ≲ cores/3"
                  ).pack(side="left")
        row3 = ttk.Frame(gen)
        row3.pack(anchor="w", fill="x", pady=(4, 0))
        ttk.Label(row3, text="Human-seed PGN (optional)").pack(side="left", padx=(8, 2))
        ttk.Entry(row3, textvariable=self.s_seedpgn, width=36).pack(side="left")
        ttk.Button(row3, text="...", width=3,
                   command=lambda: self._pick(self.s_seedpgn, [("PGN", "*.pgn")])).pack(side="left", padx=2)
        ttk.Label(row3, text="Elo").pack(side="left", padx=(6, 2))
        ttk.Entry(row3, textvariable=self.s_seedrmin, width=5).pack(side="left")
        ttk.Label(row3, text="-").pack(side="left")
        ttk.Entry(row3, textvariable=self.s_seedrmax, width=5).pack(side="left")
        ttk.Label(row3, text="Branch ply").pack(side="left", padx=(6, 2))
        ttk.Entry(row3, textvariable=self.s_bplymin, width=4).pack(side="left")
        ttk.Label(row3, text="-").pack(side="left")
        ttk.Entry(row3, textvariable=self.s_bplymax, width=4).pack(side="left")

        # Per-bot personas. Blank fields fall back to common.constants defaults.
        bots = ttk.Frame(t)
        bots.pack(fill="x", padx=8, pady=4)
        self.s_bot = {}
        defaults = {"name": ("SimBotWhite", "SimBotBlack"), "rating": ("2450", "2450"),
                    "difficulty": ("", ""), "quickness": ("", ""), "mouse": ("", "")}
        hints = {"difficulty": f"blank = {DIFFICULTY}",
                 "quickness": f"blank = {QUICKNESS}",
                 "mouse": f"blank = {MOUSE_QUICKNESS}"}
        for i, tag in enumerate(("a", "b")):
            lf = ttk.LabelFrame(
                bots, padding=8,
                text=f"Bot {tag.upper()}"
                     + (" (white when sides=fixed)" if tag == "a" else ""))
            lf.pack(side="left", fill="both", expand=True, padx=(0 if i == 0 else 8, 0))
            self.s_bot[tag] = {}
            for r, field in enumerate(("name", "rating", "difficulty",
                                       "quickness", "mouse")):
                var = tk.StringVar(value=defaults[field][i])
                self.s_bot[tag][field] = var
                ttk.Label(lf, text=field.capitalize()).grid(
                    row=r, column=0, sticky="w", padx=2, pady=1)
                ttk.Entry(lf, textvariable=var, width=14).grid(
                    row=r, column=1, sticky="w", padx=2, pady=1)
                if field in hints:
                    ttk.Label(lf, text=hints[field], foreground="#888").grid(
                        row=r, column=2, sticky="w", padx=4)

        btns = ttk.Frame(t)
        btns.pack(anchor="w", padx=8, pady=4)
        self.sim_run_btn = ttk.Button(btns, text="Run simulation",
                                      command=self._on_sim_run)
        self.sim_run_btn.pack(side="left", padx=4)
        self.sim_stop_btn = ttk.Button(btns, text="Stop", state="disabled",
                                       command=self._on_sim_stop)
        self.sim_stop_btn.pack(side="left", padx=4)
        self.sim_analyze_btn = ttk.Button(btns, text="Analyze in Diagnostic tab →",
                                          state="disabled",
                                          command=self._sim_to_diagnostic)
        self.sim_analyze_btn.pack(side="left", padx=12)
        self.sim_status = ttk.Label(btns, text="idle", foreground="#888")
        self.sim_status.pack(side="left", padx=12)

        logf = ttk.LabelFrame(t, text="Simulation log", padding=4)
        logf.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.sim_log = tk.Text(logf, height=18, wrap="word")
        self.sim_log.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(logf, command=self.sim_log.yview)
        sb.pack(side="right", fill="y")
        self.sim_log.configure(yscrollcommand=sb.set)

    def _sim_cmd(self) -> tuple[list[str], str]:
        """Build the simulation.run argv from the fields; returns (argv, out_path)."""
        tc = self.s_tc.get().strip()
        seed = int(self.s_seed.get())
        out = self.s_out.get().strip() or os.path.join(
            os.path.dirname(_HERE), "simulation", "games",
            f"gui_{tc.replace('+', 'plus')}_seed{seed}.pgn")
        argv = [sys.executable, "-u", "-m", "simulation.run", "--plain",
                "--games", str(int(self.s_games.get())),
                "--tc", tc, "--seed", str(seed),
                "--workers", str(int(self.s_workers.get())),
                "--sides", self.s_sides.get(), "--out", out]
        if self.s_full.get():
            argv.append("--simulate-full")
        seed_pgn = self.s_seedpgn.get().strip()
        if seed_pgn:
            argv += [
                "--seed-pgn", seed_pgn,
                "--seed-rating", str(int(self.s_seedrmin.get())), str(int(self.s_seedrmax.get())),
                "--branch-ply", str(int(self.s_bplymin.get())), str(int(self.s_bplymax.get())),
            ]
        for tag in ("a", "b"):
            for field, flag in [("name", "name"), ("rating", "rating"),
                                ("difficulty", "difficulty"),
                                ("quickness", "quickness"), ("mouse", "mouse")]:
                v = self.s_bot[tag][field].get().strip()
                if v:
                    argv += [f"--{tag}-{flag}", v]
        return argv, out

    def _on_sim_run(self):
        if self.sim_proc and self.sim_proc.poll() is None:
            messagebox.showinfo("Busy", "A simulation is already running.")
            return
        try:
            argv, out = self._sim_cmd()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        self.sim_out_path = out
        self.sim_log.delete("1.0", "end")
        self.q.put(("simlog", "$ " + " ".join(argv[3:])))  # skip python -u -m
        self.sim_run_btn.configure(state="disabled")
        self.sim_stop_btn.configure(state="normal")
        self.sim_analyze_btn.configure(state="disabled")
        self.sim_status.configure(text="running...")
        # Subprocess (not a thread): engines are heavy and crash-isolated this
        # way, and --plain progress streams line-by-line on stderr.
        self.sim_proc = subprocess.Popen(
            argv, cwd=os.path.dirname(_HERE),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, **process_group_popen_kwargs())

        def pump(proc):
            for line in proc.stdout:
                self.q.put(("simlog", line.rstrip("\n")))
            self.q.put(("simdone", proc.wait()))

        threading.Thread(target=pump, args=(self.sim_proc,), daemon=True).start()

    def _on_sim_stop(self):
        if self.sim_proc and self.sim_proc.poll() is None:
            # Kill the whole group: run.py spawns worker processes + Stockfish.
            terminate_process_group(self.sim_proc)
            self.q.put(("simlog", "[stopped by user]"))

    def _sim_to_diagnostic(self):
        self.v_botpgn.set(self.sim_out_path)
        self.v_user.set(self.s_bot["a"]["name"].get().strip() or "SimBotWhite")
        self.nb.select(self.tab_diag)
        self._log("Loaded simulation PGN into Bot PGN; account set to bot A "
                  "(rerun with bot B's name to profile the other side).")

    # ------------------------------------------------------------ session tab
    def _build_session_tab(self):
        t = self.tab_sess
        f = ttk.LabelFrame(t, text="Real-Game Session Slicing (logs/game_history.jsonl)", padding=8)
        f.pack(fill="x", padx=8, pady=(8, 4))

        self.se_last = tk.StringVar(value="3")
        self.se_ids = tk.StringVar(value="")
        self.se_commit = tk.StringVar(value="")
        self.se_site = tk.StringVar(value="all")
        self.se_tc = tk.StringVar(value="60+0")
        self.se_ccuser = tk.StringVar(value="")
        self.se_since = tk.StringVar(value="")
        self.se_until = tk.StringVar(value="")
        self.se_workers = tk.StringVar(value="4")
        self.se_baseline = tk.StringVar(
            value=os.path.join(_HERE, "baselines", "bullet_1plus0_2500_2800.json"))
        self.se_dispersion = tk.StringVar(
            value=os.path.join(_HERE, "baselines", "dispersion_2500_2800.json"))

        r0 = ttk.Frame(f)
        r0.pack(anchor="w", pady=2)
        ttk.Label(r0, text="Last N sessions").pack(side="left", padx=(4, 2))
        ttk.Entry(r0, textvariable=self.se_last, width=5).pack(side="left")
        ttk.Label(r0, text="  Session ID(s)").pack(side="left")
        ttk.Entry(r0, textvariable=self.se_ids, width=26).pack(side="left", padx=(4, 0))
        ttk.Label(r0, text="  Commit SHA").pack(side="left")
        ttk.Entry(r0, textvariable=self.se_commit, width=10).pack(side="left", padx=(4, 0))
        ttk.Label(r0, text="  Site").pack(side="left")
        ttk.Combobox(r0, textvariable=self.se_site, width=10, state="readonly",
                     values=["all", "lichess", "chess_com"]).pack(side="left", padx=(4, 0))

        r1 = ttk.Frame(f)
        r1.pack(anchor="w", pady=2)
        ttk.Label(r1, text="TC").pack(side="left", padx=(4, 2))
        ttk.Entry(r1, textvariable=self.se_tc, width=7).pack(side="left")
        ttk.Label(r1, text="  Since").pack(side="left")
        ttk.Entry(r1, textvariable=self.se_since, width=11).pack(side="left", padx=(4, 0))
        ttk.Label(r1, text="Until").pack(side="left", padx=(6, 0))
        ttk.Entry(r1, textvariable=self.se_until, width=11).pack(side="left", padx=(4, 0))
        ttk.Label(r1, text="  Chess.com user").pack(side="left")
        ttk.Entry(r1, textvariable=self.se_ccuser, width=16).pack(side="left", padx=(4, 0))
        ttk.Label(r1, text="  Workers").pack(side="left")
        ttk.Entry(r1, textvariable=self.se_workers, width=4).pack(side="left", padx=(4, 0))

        for lbl, var in (("Baseline JSON", self.se_baseline),
                         ("Dispersion JSON", self.se_dispersion)):
            rf = ttk.Frame(f)
            rf.pack(anchor="w", pady=2)
            ttk.Label(rf, text=lbl, width=15).pack(side="left", padx=(4, 2))
            ttk.Entry(rf, textvariable=var, width=56).pack(side="left")
            ttk.Button(rf, text="...", width=3,
                       command=lambda v=var: self._pick(v, [("JSON", "*.json")])).pack(side="left", padx=2)

        btns = ttk.Frame(t)
        btns.pack(anchor="w", padx=8, pady=4)
        self.sess_run_btn = ttk.Button(btns, text="Run session audit", command=self._on_sess_run)
        self.sess_run_btn.pack(side="left", padx=4)
        self.sess_stop_btn = ttk.Button(btns, text="Stop", state="disabled", command=self._on_sess_stop)
        self.sess_stop_btn.pack(side="left", padx=4)
        self.sess_open_btn = ttk.Button(
            btns, text="View in Diagnostic tab →", state="disabled",
            command=lambda: self._load_report_to_diag(self.sess_report_json))
        self.sess_open_btn.pack(side="left", padx=12)
        self.sess_status = ttk.Label(btns, text="idle", foreground="#888")
        self.sess_status.pack(side="left", padx=8)

        logf = ttk.LabelFrame(t, text="Session audit output", padding=4)
        logf.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.sess_log = tk.Text(logf, height=22, wrap="word")
        self.sess_log.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(logf, command=self.sess_log.yview)
        sb.pack(side="right", fill="y")
        self.sess_log.configure(yscrollcommand=sb.set)

    def _session_cmd(self) -> tuple[list[str], str]:
        workdir = os.path.join(_HERE, "runs", "gui_session")
        out_json = os.path.join(workdir, "session_report.json")
        out_md = os.path.join(workdir, "session_report.md")
        argv = [
            sys.executable, "-u", "-m", "cheat_detection.analyze", "session",
            "--tc", self.se_tc.get().strip() or "60+0",
            "--site", self.se_site.get(),
            "--baseline", self.se_baseline.get().strip(),
            "--workers", str(int(self.se_workers.get() or 1)),
            "--workdir", workdir,
            "--out-json", out_json,
            "--out-md", out_md,
        ]
        disp = self.se_dispersion.get().strip()
        if disp:
            argv += ["--dispersion", disp]
        if self.se_last.get().strip():
            argv += ["--last-sessions", str(int(self.se_last.get().strip()))]
        for sid in self.se_ids.get().strip().split():
            argv += ["--session", sid]
        if self.se_commit.get().strip():
            argv += ["--commit", self.se_commit.get().strip()]
        if self.se_since.get().strip():
            argv += ["--since", self.se_since.get().strip()]
        if self.se_until.get().strip():
            argv += ["--until", self.se_until.get().strip()]
        if self.se_ccuser.get().strip():
            argv += ["--chesscom-user", self.se_ccuser.get().strip()]
        return argv, out_json

    def _on_sess_run(self):
        if self.sess_proc and self.sess_proc.poll() is None:
            messagebox.showinfo("Busy", "A session audit is already running.")
            return
        try:
            argv, out_json = self._session_cmd()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        self.sess_report_json = out_json
        self.sess_log.delete("1.0", "end")
        self.q.put(("sesslog", "$ " + " ".join(argv[3:])))
        self.sess_run_btn.configure(state="disabled")
        self.sess_stop_btn.configure(state="normal")
        self.sess_open_btn.configure(state="disabled")
        self.sess_status.configure(text="running...")
        self.sess_proc = subprocess.Popen(
            argv, cwd=os.path.dirname(_HERE),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, **process_group_popen_kwargs())

        def pump(proc):
            for line in proc.stdout:
                self.q.put(("sesslog", line.rstrip("\n")))
            self.q.put(("sessdone", proc.wait()))

        threading.Thread(target=pump, args=(self.sess_proc,), daemon=True).start()

    def _on_sess_stop(self):
        if self.sess_proc and self.sess_proc.poll() is None:
            terminate_process_group(self.sess_proc)
            self.q.put(("sesslog", "[stopped by user]"))

    # ------------------------------------------------- off-policy & suite tab
    def _build_offpolicy_tab(self):
        t = self.tab_off

        rf = ttk.LabelFrame(t, text="Off-Policy Replay (Teacher Forcing on Real Human Games)", padding=8)
        rf.pack(fill="x", padx=8, pady=(8, 4))
        self.op_pgn = tk.StringVar(
            value=os.path.join(_HERE, "corpora", "bullet_1plus0_2300_plus.pgn"))
        self.op_rmin = tk.StringVar(value="2500")
        self.op_rmax = tk.StringVar(value="2800")
        self.op_tc = tk.StringVar(value="60+0")
        self.op_units = tk.StringVar(value="20")
        self.op_workers = tk.StringVar(value="4")
        self.op_seed = tk.StringVar(value="1")
        self.op_from_jsonl = tk.StringVar(value="")
        self.op_baseline = tk.StringVar(
            value=os.path.join(_HERE, "baselines", "bullet_1plus0_2500_2800.json"))
        self.op_dispersion = tk.StringVar(
            value=os.path.join(_HERE, "baselines", "dispersion_2500_2800.json"))

        r0 = ttk.Frame(rf)
        r0.pack(anchor="w", pady=2)
        ttk.Label(r0, text="Corpus PGN", width=13).pack(side="left", padx=(4, 2))
        ttk.Entry(r0, textvariable=self.op_pgn, width=54).pack(side="left")
        ttk.Button(r0, text="...", width=3,
                   command=lambda: self._pick(self.op_pgn, [("PGN", "*.pgn")])).pack(side="left", padx=2)

        r1 = ttk.Frame(rf)
        r1.pack(anchor="w", pady=2)
        ttk.Label(r1, text="Elo").pack(side="left", padx=(4, 2))
        ttk.Entry(r1, textvariable=self.op_rmin, width=5).pack(side="left")
        ttk.Label(r1, text="-").pack(side="left")
        ttk.Entry(r1, textvariable=self.op_rmax, width=5).pack(side="left")
        for lbl, var, w in [("TC", self.op_tc, 6), ("Units", self.op_units, 5),
                            ("Workers", self.op_workers, 4), ("Seed", self.op_seed, 5)]:
            ttk.Label(r1, text=f"  {lbl}").pack(side="left")
            ttk.Entry(r1, textvariable=var, width=w).pack(side="left", padx=(3, 0))
        ttk.Label(r1, text="  From JSONL (optional)").pack(side="left")
        ttk.Entry(r1, textvariable=self.op_from_jsonl, width=22).pack(side="left", padx=(3, 0))
        ttk.Button(r1, text="...", width=3,
                   command=lambda: self._pick(self.op_from_jsonl, [("JSONL", "*.jsonl")])).pack(side="left", padx=2)

        r2 = ttk.Frame(rf)
        r2.pack(anchor="w", pady=2)
        ttk.Label(r2, text="Baseline JSON", width=13).pack(side="left", padx=(4, 2))
        ttk.Entry(r2, textvariable=self.op_baseline, width=30).pack(side="left")
        ttk.Label(r2, text="  Dispersion").pack(side="left")
        ttk.Entry(r2, textvariable=self.op_dispersion, width=30).pack(side="left", padx=(3, 0))

        sf = ttk.LabelFrame(t, text="Curated Position Monte Carlo Regression Suite", padding=8)
        sf.pack(fill="x", padx=8, pady=4)
        self.su_path = tk.StringVar(value=DEFAULT_SUITE_PATH)
        self.su_draws = tk.StringVar(value="10")
        self.su_tc = tk.StringVar(value="60+0")
        sr = ttk.Frame(sf)
        sr.pack(anchor="w")
        ttk.Label(sr, text="Suite JSON", width=13).pack(side="left", padx=(4, 2))
        ttk.Entry(sr, textvariable=self.su_path, width=48).pack(side="left")
        ttk.Button(sr, text="...", width=3,
                   command=lambda: self._pick(self.su_path, [("JSON", "*.json")])).pack(side="left", padx=2)
        ttk.Label(sr, text="  Draws").pack(side="left")
        ttk.Entry(sr, textvariable=self.su_draws, width=4).pack(side="left", padx=(3, 0))
        ttk.Label(sr, text="  TC").pack(side="left")
        ttk.Entry(sr, textvariable=self.su_tc, width=6).pack(side="left", padx=(3, 0))

        btns = ttk.Frame(t)
        btns.pack(anchor="w", padx=8, pady=4)
        self.op_run_btn = ttk.Button(btns, text="Run off-policy replay", command=self._on_replay_run)
        self.op_run_btn.pack(side="left", padx=4)
        self.su_run_btn = ttk.Button(btns, text="Run position suite", command=self._on_suite_run)
        self.su_run_btn.pack(side="left", padx=4)
        self.off_stop_btn = ttk.Button(btns, text="Stop", state="disabled", command=self._on_off_stop)
        self.off_stop_btn.pack(side="left", padx=4)
        self.off_open_btn = ttk.Button(
            btns, text="View baseline report in Diagnostic →", state="disabled",
            command=lambda: self._load_report_to_diag(self.off_report_json))
        self.off_open_btn.pack(side="left", padx=10)
        self.off_status = ttk.Label(btns, text="idle", foreground="#888")
        self.off_status.pack(side="left", padx=8)

        logf = ttk.LabelFrame(t, text="Off-policy / Suite output", padding=4)
        logf.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.off_log = tk.Text(logf, height=18, wrap="word")
        self.off_log.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(logf, command=self.off_log.yview)
        sb.pack(side="right", fill="y")
        self.off_log.configure(yscrollcommand=sb.set)

    def _replay_cmd(self) -> tuple[list[str], str]:
        workdir = os.path.join(_HERE, "runs", "gui_offpolicy")
        out_json = os.path.join(workdir, "replay_report.json")
        out_jsonl = os.path.join(workdir, "replays.jsonl")
        argv = [
            sys.executable, "-u", "-m", "cheat_detection.analyze", "replay",
            "--tc", self.op_tc.get().strip() or "60+0",
            "--max-units", str(int(self.op_units.get())),
            "--workers", str(int(self.op_workers.get() or 1)),
            "--seed", str(int(self.op_seed.get() or 1)),
            "--out-json", out_json,
        ]
        from_jsonl = self.op_from_jsonl.get().strip()
        if from_jsonl:
            argv += ["--from-jsonl", from_jsonl]
        else:
            argv += [
                "--pgn", self.op_pgn.get().strip(),
                "--rating", str(int(self.op_rmin.get())), str(int(self.op_rmax.get())),
                "--out-jsonl", out_jsonl,
            ]
        if self.op_baseline.get().strip():
            argv += ["--baseline", self.op_baseline.get().strip()]
        if self.op_dispersion.get().strip():
            argv += ["--dispersion", self.op_dispersion.get().strip()]
        return argv, out_json

    def _suite_cmd(self) -> list[str]:
        return [
            sys.executable, "-u", "-m", "cheat_detection.analyze", "suite",
            "--suite", self.su_path.get().strip() or DEFAULT_SUITE_PATH,
            "--draws", str(int(self.su_draws.get() or 10)),
            "--tc", self.su_tc.get().strip() or "60+0",
        ]

    def _start_off_proc(self, argv: list[str], report_json: str = ""):
        if self.off_proc and self.off_proc.poll() is None:
            messagebox.showinfo("Busy", "An off-policy or suite job is already running.")
            return
        self.off_report_json = report_json
        self.off_log.delete("1.0", "end")
        self.q.put(("offlog", "$ " + " ".join(argv[3:])))
        self.op_run_btn.configure(state="disabled")
        self.su_run_btn.configure(state="disabled")
        self.off_stop_btn.configure(state="normal")
        self.off_open_btn.configure(state="disabled")
        self.off_status.configure(text="running...")
        self.off_proc = subprocess.Popen(
            argv, cwd=os.path.dirname(_HERE),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, **process_group_popen_kwargs())

        def pump(proc):
            for line in proc.stdout:
                self.q.put(("offlog", line.rstrip("\n")))
            self.q.put(("offdone", proc.wait()))

        threading.Thread(target=pump, args=(self.off_proc,), daemon=True).start()

    def _on_replay_run(self):
        try:
            argv, out_json = self._replay_cmd()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        self._start_off_proc(argv, report_json=out_json)

    def _on_suite_run(self):
        try:
            argv = self._suite_cmd()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        self._start_off_proc(argv, report_json="")

    def _on_off_stop(self):
        if self.off_proc and self.off_proc.poll() is None:
            terminate_process_group(self.off_proc)
            self.q.put(("offlog", "[stopped by user]"))

    def _load_report_to_diag(self, path: str):
        if not path or not os.path.exists(path):
            messagebox.showinfo("No report", "Report JSON not found.")
            return
        import json
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            report = data.get("baseline_report", data)
            self._render(report)
            self.nb.select(self.tab_diag)
            self._log(f"Loaded {os.path.basename(path)}")
        except (OSError, ValueError, KeyError) as e:
            messagebox.showerror("Cannot open", str(e))

    # ------------------------------------------------------------- run/thread
    def _log(self, msg): self.q.put(("log", msg))

    def _cfg(self) -> AnalysisConfig:
        cfg = AnalysisConfig()
        cfg.depth = int(self.v_depth.get())
        cfg.multipv = int(self.v_multipv.get())
        cfg.workers = int(self.v_workers.get() or 1)
        cfg.test_mode = "welch" if self.v_test.get() == "Welch t-test" else "effect_size"
        cfg.flag_pvalue = float(self.v_alpha.get())
        # Without this, the GUI's own TC field (self.v_tc) only ever fed the
        # fetch, so a non-bullet TC entered there got scored with bullet's
        # hardcoded-equivalent 2.0s/10.0s thresholds. parse_tc_seconds raises
        # ValueError on garbage; the caller (_on_run) catches it the same way
        # it catches every other bad-input path.
        cfg.initial_time = parse_tc_seconds(self.v_tc.get().strip() or "60+0")
        return cfg

    def _on_run(self):
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Busy", "A diagnostic is already running.")
            return
        def band(vmin, vmax):
            """(min, max) from two entry fields; blank pair = None, blank end = open."""
            a, b = vmin.get().strip().replace("−", "-"), vmax.get().strip().replace("−", "-")
            if not a and not b:
                return None
            return (int(a) if a else -9999, int(b) if b else 9999)

        try:
            since = parse_iso_timestamp(self.v_since.get()) if self.v_since.get().strip() else None
            until = parse_iso_timestamp(self.v_until.get()) if self.v_until.get().strip() else None
            spec = DiagnosticSpec(
                username=self.v_user.get().strip(),
                rating_band=(int(self.v_rmin.get()), int(self.v_rmax.get())),
                site=self.v_site.get(),
                perf=self.v_perf.get(),
                time_control=self.v_tc.get().strip() or None,
                bot_pgn=self.v_botpgn.get().strip() or None,
                baseline_path=self.v_baseline.get().strip(),
                corpus_pgn=self.v_corpus.get().strip() or None,
                bot_max_games=int(self.v_botmax.get()),
                baseline_max_games=int(self.v_basemax.get()) if self.v_basemax.get() else None,
                fetch_max_games=int(self.v_botmax.get()),
                since=since,
                until=until,
                opponent_band=band(self.v_oppmin, self.v_oppmax),
                diff_range=band(self.v_diffmin, self.v_diffmax),
            )
            if spec.time_control:
                from .fetch_lichess import parse_time_control
                parse_time_control(spec.time_control)  # fail fast on bad input
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        try:
            cfg = self._cfg()
        except ValueError as e:
            messagebox.showerror("Bad input", str(e))
            return
        workdir = os.path.join(_HERE, "runs")
        self.run_btn.configure(state="disabled")
        self.log.delete("1.0", "end")

        def work():
            try:
                result = run_diagnostic(
                    cfg, spec, workdir,
                    on_log=lambda m: self.q.put(("log", m)),
                    on_progress=lambda n: self.q.put(("progress", n)),
                    on_phase=lambda p: self.q.put(("phase", p)),
                )
                self.q.put(("done", result))
            except TimeControlMismatchError as e:
                # A mixed-clock corpus, raised from inside collect_units
                # (sequential or parallel). Report it as the actionable
                # message it already is, not a bare exception name.
                self.q.put(("error", str(e)))
            except Exception as e:  # surface any other failure to the UI
                self.q.put(("error", f"{type(e).__name__}: {e}"))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _drain_queue(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", payload + "\n")
                    self.log.see("end")
                elif kind == "progress":
                    self.phase_lbl.configure(text=f"analysing game {payload}...")
                elif kind == "phase":
                    self.phase_lbl.configure(text=f"phase: {payload}")
                elif kind == "error":
                    self.run_btn.configure(state="normal")
                    self.phase_lbl.configure(text="error")
                    messagebox.showerror("Diagnostic failed", payload)
                elif kind == "done":
                    self.run_btn.configure(state="normal")
                    self.phase_lbl.configure(text="done")
                    self.last_result = payload
                    self._render(payload.report)
                elif kind == "simlog":
                    self.sim_log.insert("end", payload + "\n")
                    self.sim_log.see("end")
                    if payload.startswith("[progress]"):
                        self.sim_status.configure(text=payload[len("[progress] "):])
                elif kind == "simdone":
                    self.sim_run_btn.configure(state="normal")
                    self.sim_stop_btn.configure(state="disabled")
                    ok = payload == 0
                    self.sim_status.configure(
                        text="done" if ok else f"exited with code {payload}")
                    if ok:
                        self.sim_analyze_btn.configure(state="normal")
                elif kind == "sesslog":
                    self.sess_log.insert("end", payload + "\n")
                    self.sess_log.see("end")
                elif kind == "sessdone":
                    self.sess_run_btn.configure(state="normal")
                    self.sess_stop_btn.configure(state="disabled")
                    ok = payload == 0
                    self.sess_status.configure(
                        text="done" if ok else f"exited with code {payload}")
                    if ok and os.path.exists(self.sess_report_json):
                        self.sess_open_btn.configure(state="normal")
                elif kind == "offlog":
                    self.off_log.insert("end", payload + "\n")
                    self.off_log.see("end")
                elif kind == "offdone":
                    self.op_run_btn.configure(state="normal")
                    self.su_run_btn.configure(state="normal")
                    self.off_stop_btn.configure(state="disabled")
                    ok = payload == 0
                    self.off_status.configure(
                        text="done" if ok else f"exited with code {payload}")
                    if ok and self.off_report_json and os.path.exists(self.off_report_json):
                        self.off_open_btn.configure(state="normal")
        except queue.Empty:
            pass
        self.root.after(120, self._drain_queue)

    # -------------------------------------------------------------- rendering
    def _render(self, report: dict):
        self.current_report = report
        feats = report["features"]
        scored = [f for f in feats if f.get("zscore") is not None]
        mean_abs_z = sum(abs(f["zscore"]) for f in scored) / len(scored) if scored else 0.0
        verdict = ("within normal human variation" if mean_abs_z < 1
                   else "noticeably distinguishable" if mean_abs_z < 2
                   else "strongly distinguishable")
        n_flag = sum(1 for f in feats if f.get("flagged"))
        welch = report.get("test_mode") == "welch"
        if welch:
            alpha = report.get("flag_pvalue", 0.05)
            flag_desc = f"{n_flag} feature(s) significant at p<{alpha:g} (Welch)"
        else:
            flag_desc = f"{n_flag} feature(s) beyond 2σ"
        n_vflag = sum(1 for f in feats if f.get("var_flagged"))
        self.verdict.configure(
            text=f"Overall divergence: mean |z| = {mean_abs_z:.2f}  ({verdict}); "
                 f"{flag_desc}; {n_vflag} with un-human game-to-game variance")

        self._draw_overview()

        # table (row iid = feature key, so selection can drill down)
        self.tree.delete(*self.tree.get_children())
        if welch:
            order = sorted(feats, key=lambda f: f.get("p_value")
                           if f.get("p_value") is not None else 2.0)
        else:
            order = sorted(feats, key=lambda f: -(abs(f["zscore"]) if f.get("zscore") is not None else -1))
        for f in order:
            label = FEATURE_META.get(f["key"], (f["key"],))[0]
            hm, hs = f.get("human_mean"), f.get("human_std")
            human = f"{hm:.3f}±{hs:.3f}" if hm is not None and hs is not None else "n/a"
            bot = "n/a" if f.get("bot_value") is None else f"{f['bot_value']:.3f}"
            z = "n/a" if f.get("zscore") is None else f"{f['zscore']:.2f}"
            p = "n/a" if f.get("p_value") is None else f"{f['p_value']:.4f}"
            vr = "n/a" if f.get("var_ratio") is None else f"{f['var_ratio']:.2f}"
            vp = "n/a" if f.get("var_pvalue") is None else f"{f['var_pvalue']:.4f}"
            tag = ("flag" if f.get("flagged")
                   else "varflag" if f.get("var_flagged") else "")
            self.tree.insert("", "end", iid=f["key"],
                             values=(label, human, bot, z, p, vr, vp), tags=(tag,))
        self.tree.tag_configure("flag", background="#ffe0e0")
        self.tree.tag_configure("varflag", background="#fff2d8")

    def _draw_overview(self):
        """Horizontal z-score bars for all features, sorted by |z|."""
        report = getattr(self, "current_report", None)
        if not report:
            self._draw_empty()
            return
        scored = [f for f in report["features"] if f.get("zscore") is not None]
        rows = sorted(scored, key=lambda f: abs(f["zscore"]))
        labels = [FEATURE_META.get(f["key"], (f["key"],))[0] for f in rows]
        zs = [f["zscore"] for f in rows]
        # Red = flagged by the active test; orange = large-ish effect anyway.
        colors = ["#d62728" if f.get("flagged")
                  else "#ff7f0e" if abs(f["zscore"]) >= 1 else "#4c78a8"
                  for f in rows]
        self.ax.clear()
        self.ax.barh(range(len(zs)), zs, color=colors)
        self.ax.set_yticks(range(len(zs)))
        self.ax.set_yticklabels(labels, fontsize=7)
        self.ax.axvline(0, color="#333", lw=0.8)
        for x in (-2, 2):
            self.ax.axvline(x, color="#d62728", lw=0.7, ls="--", alpha=0.6)
        self.ax.set_xlabel("z-score vs human baseline  (0 = perfectly human)")
        self.ax.set_title("Divergence per feature")
        self.fig.tight_layout()
        self.canvas.draw()

    def _show_overview(self):
        for sel in self.tree.selection():
            self.tree.selection_remove(sel)
        self._draw_overview()

    def _on_feature_select(self, _event=None):
        sel = self.tree.selection()
        if sel:
            self._draw_drilldown(sel[0])

    def _draw_drilldown(self, key: str):
        """Distribution view for one feature: human histogram vs bot per-game values."""
        report = getattr(self, "current_report", None)
        if not report:
            return
        feat = next((f for f in report["features"] if f["key"] == key), None)
        if feat is None:
            return
        label, meaning = FEATURE_META.get(key, (key, ""))
        hvals = (report.get("human_values") or {}).get(key) or []
        bvals = (report.get("bot_values") or {}).get(key) or []
        hmean, hstd = feat.get("human_mean"), feat.get("human_std")
        bval, z = feat.get("bot_value"), feat.get("zscore")
        pval = feat.get("p_value")

        self.ax.clear()
        if hvals:
            self.ax.hist(hvals, bins=30, density=True, color="#4c78a8", alpha=0.55,
                         label=f"human per-game ({len(hvals)})")
        elif hmean is not None and hstd:
            # Old baseline without raw values: show the fitted normal instead.
            import math
            xs = [hmean + hstd * (i / 25 - 4) for i in range(201)]
            ys = [math.exp(-((x - hmean) ** 2) / (2 * hstd ** 2))
                  / (hstd * math.sqrt(2 * math.pi)) for x in xs]
            self.ax.plot(xs, ys, color="#4c78a8",
                         label="human (normal fit; rebuild baseline for histogram)")
        if bvals:
            self.ax.hist(bvals, bins=30, density=True, color="#ff7f0e", alpha=0.55,
                         label=f"bot per-game ({len(bvals)})")
        if hmean is not None:
            self.ax.axvline(hmean, color="#4c78a8", lw=1.4, ls="--", label="human mean")
            if hstd:
                for k in (-2, 2):
                    self.ax.axvline(hmean + k * hstd, color="#d62728", lw=0.8,
                                    ls=":", alpha=0.7)
        if bval is not None:
            self.ax.axvline(bval, color="#ff7f0e", lw=1.8, label="bot mean")
        ztxt = "n/a" if z is None else f"{z:+.2f}"
        ptxt = "" if pval is None else f", p = {pval:.4f}"
        self.ax.set_title(f"{label}   (z = {ztxt}{ptxt})", fontsize=10)
        self.ax.set_xlabel(meaning, fontsize=8)
        self.ax.set_ylabel("density")
        self.ax.legend(fontsize=7)
        self.fig.tight_layout()
        self.canvas.draw()

    # ---------------------------------------------------------------- io
    def _open_report(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if not path:
            return
        import json
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            report = data.get("baseline_report", data)
            self._render(report)
            self._log(f"Loaded {os.path.basename(path)}")
        except (OSError, ValueError, KeyError) as e:
            messagebox.showerror("Cannot open", str(e))

    def _save_report(self):
        if not self.last_result:
            messagebox.showinfo("Nothing to save", "Run a diagnostic first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".md",
                                            filetypes=[("Markdown", "*.md")])
        if not path:
            return
        save_result(self.last_result, path, os.path.splitext(path)[0] + ".json")
        self._log(f"Saved report to {path}")


def main():
    root = tk.Tk(className="hcp-cheat-detection")
    apply_window_icon(root, "cheat_detection.png")
    DiagnosticGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
