"""100% local Game History tab (KPIs, rating chart, and clickable URL table)."""
from __future__ import annotations

import csv
import time
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Dict, List, Optional

from common.game_history import DEFAULT_HISTORY_FILE, GameRecord, load_game_history


class HistoryTab(ttk.Frame):
    """Displays locally recorded games, rating progression, and local Chrome URLs."""

    def __init__(
        self,
        parent: tk.Widget,
        colors: Dict[str, str],
        get_extra_profile_dirs: Callable[[], List[str]],
        history_file: Path = DEFAULT_HISTORY_FILE,
    ) -> None:
        super().__init__(parent, padding=10)
        self.colors = colors
        self.get_extra_profile_dirs = get_extra_profile_dirs
        self.history_file = history_file

        self._all_records: List[GameRecord] = []
        self._filtered_records: List[GameRecord] = []
        self._row_to_record: Dict[str, GameRecord] = {}
        self._last_mtime: float = -1.0

        self.var_site_filter = tk.StringVar(value="All Sites")
        self.var_range_filter = tk.StringVar(value="All Time")

        self._style_treeview()
        self._build_ui()
        self.refresh()
        self._poll_history_file()

    def _style_treeview(self) -> None:
        style = ttk.Style(self)
        c = self.colors
        style.configure(
            "History.Treeview",
            background=c["console_bg"],
            fieldbackground=c["console_bg"],
            foreground=c["fg"],
            bordercolor=c["border"],
            rowheight=24,
            font=("DejaVu Sans", 9),
        )
        style.configure(
            "History.Treeview.Heading",
            background=c["panel_alt"],
            foreground=c["fg"],
            bordercolor=c["border"],
            font=("DejaVu Sans", 9, "bold"),
            padding=(6, 4),
        )
        style.map(
            "History.Treeview",
            background=[("selected", c["accent"])],
            foreground=[("selected", "#ffffff")],
        )

    def _build_ui(self) -> None:
        c = self.colors

        # ---- Top filter & action bar ----
        bar = ttk.Frame(self)
        bar.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(bar, text="Site:").pack(side=tk.LEFT)
        cmb_site = ttk.Combobox(
            bar,
            textvariable=self.var_site_filter,
            values=["All Sites", "lichess", "chess_com"],
            state="readonly",
            width=11,
        )
        cmb_site.pack(side=tk.LEFT, padx=(6, 12))
        cmb_site.bind("<<ComboboxSelected>>", lambda _e: self._apply_filters())

        ttk.Label(bar, text="Range:").pack(side=tk.LEFT)
        cmb_range = ttk.Combobox(
            bar,
            textvariable=self.var_range_filter,
            values=["All Time", "Today", "Last 24h", "Last 7d"],
            state="readonly",
            width=10,
        )
        cmb_range.pack(side=tk.LEFT, padx=(6, 12))
        cmb_range.bind("<<ComboboxSelected>>", lambda _e: self._apply_filters())

        ttk.Button(bar, text="↻ Refresh", style="Small.TButton", command=self.refresh).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(bar, text="Export CSV", style="Small.TButton", command=self._export_csv).pack(side=tk.RIGHT)
        ttk.Button(bar, text="Copy URL", style="Small.TButton", command=self._copy_selected_url).pack(
            side=tk.RIGHT, padx=(0, 6)
        )
        ttk.Button(bar, text="Open URL", style="Small.TButton", command=self._open_selected_url).pack(
            side=tk.RIGHT, padx=(0, 6)
        )

        # ---- KPI Summary Cards ----
        kpi_row = ttk.Frame(self)
        kpi_row.pack(fill=tk.X, pady=(0, 8))
        for i in range(4):
            kpi_row.columnconfigure(i, weight=1)

        self.lbl_kpi_games = self._make_kpi_card(kpi_row, 0, "Games")
        self.lbl_kpi_wdl = self._make_kpi_card(kpi_row, 1, "Record (W-D-L)")
        self.lbl_kpi_delta = self._make_kpi_card(kpi_row, 2, "Net Rating Δ")
        self.lbl_kpi_rating = self._make_kpi_card(kpi_row, 3, "Latest Rating")

        # ---- Rating Progression Canvas ----
        chart_frame = ttk.LabelFrame(self, text=" Rating Progression (100% Local) ", padding=6)
        chart_frame.pack(fill=tk.X, pady=(0, 8))
        self.canvas = tk.Canvas(
            chart_frame,
            height=135,
            bg=c["console_bg"],
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.X, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._draw_chart())

        # ---- Games Table ----
        table_frame = ttk.Frame(self)
        table_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("time", "site", "side", "tc", "result", "rating", "delta", "opp", "moves", "mode", "url")
        self.tree = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            style="History.Treeview",
            selectmode="browse",
        )

        headings = {
            "time": ("Date / Time", 122, tk.W),
            "site": ("Site", 74, tk.W),
            "side": ("Side", 54, tk.CENTER),
            "tc": ("TC", 48, tk.CENTER),
            "result": ("Result", 66, tk.CENTER),
            "rating": ("Rating", 60, tk.E),
            "delta": ("Δ", 46, tk.E),
            "opp": ("Opp", 60, tk.E),
            "moves": ("Moves", 52, tk.E),
            "mode": ("Mode", 82, tk.CENTER),
            "url": ("Game URL (double-click to open)", 260, tk.W),
        }
        for col, (text, width, anchor) in headings.items():
            self.tree.heading(col, text=text, anchor=anchor)
            self.tree.column(col, width=width, minwidth=40, anchor=anchor, stretch=(col == "url"))

        self.tree.tag_configure("win", foreground="#4ade80")
        self.tree.tag_configure("loss", foreground="#f87171")
        self.tree.tag_configure("draw", foreground="#fbbf24")
        self.tree.tag_configure("unknown", foreground=c["muted"])

        scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.tree.bind("<Double-1>", lambda _e: self._open_selected_url())

    def _make_kpi_card(self, parent: ttk.Frame, col: int, title: str) -> tk.Label:
        c = self.colors
        frame = tk.Frame(
            parent,
            bg=c["panel"],
            highlightthickness=1,
            highlightbackground=c["border"],
            padx=10,
            pady=6,
        )
        frame.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 6, 0))
        tk.Label(frame, text=title, bg=c["panel"], fg=c["muted"], font=("DejaVu Sans", 8)).pack(anchor=tk.W)
        val = tk.Label(frame, text="—", bg=c["panel"], fg=c["fg"], font=("DejaVu Sans", 11, "bold"))
        val.pack(anchor=tk.W, pady=(2, 0))
        return val

    # ------------------------------------------------------------------
    # Data Loading & Rendering
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        try:
            self._last_mtime = self.history_file.stat().st_mtime if self.history_file.is_file() else -1.0
        except OSError:
            self._last_mtime = -1.0
        extra_dirs = self.get_extra_profile_dirs()
        self._all_records = load_game_history(
            history_file=self.history_file,
            enrich_urls=True,
            extra_profile_dirs=extra_dirs,
        )
        self._apply_filters()

    def _poll_history_file(self) -> None:
        try:
            mtime = self.history_file.stat().st_mtime if self.history_file.is_file() else -1.0
            if mtime != self._last_mtime:
                self.refresh()
        except OSError:
            pass
        self.after(3000, self._poll_history_file)

    def _apply_filters(self) -> None:
        site_f = self.var_site_filter.get()
        range_f = self.var_range_filter.get()
        now = time.time()

        min_ts = 0.0
        if range_f == "Today":
            today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            min_ts = today.timestamp()
        elif range_f == "Last 24h":
            min_ts = now - 86400
        elif range_f == "Last 7d":
            min_ts = now - 7 * 86400

        filtered: List[GameRecord] = []
        for rec in self._all_records:
            if site_f != "All Sites" and rec.site != site_f:
                continue
            if rec.started_at < min_ts:
                continue
            filtered.append(rec)

        self._filtered_records = filtered
        self._render_kpis()
        self._render_table()
        self._draw_chart()

    def _render_kpis(self) -> None:
        c = self.colors
        recs = self._filtered_records
        total = len(recs)
        caps_cnt = sum(1 for r in recs if r.caps_lock_used)

        wins = sum(1 for r in recs if r.result == "win")
        draws = sum(1 for r in recs if r.result == "draw")
        losses = sum(1 for r in recs if r.result == "loss")
        decided = wins + draws + losses

        games_txt = f"{total}" + (f"  ({caps_cnt} Caps)" if caps_cnt else "")
        self.lbl_kpi_games.configure(text=games_txt, fg=c["fg"])

        if decided > 0:
            pct = 100.0 * (wins + 0.5 * draws) / decided
            self.lbl_kpi_wdl.configure(text=f"{wins}-{draws}-{losses} ({pct:.0f}%)", fg=c["fg"])
        else:
            self.lbl_kpi_wdl.configure(text="0-0-0", fg=c["muted"])

        rated = [r for r in recs if r.self_rating is not None]
        if rated:
            latest = rated[-1].self_rating
            assert latest is not None
            lo = min(r.self_rating for r in rated if r.self_rating is not None)
            hi = max(r.self_rating for r in rated if r.self_rating is not None)
            self.lbl_kpi_rating.configure(text=f"{latest}  ({lo}–{hi})", fg=c["fg"])

            deltas = [r.rating_delta for r in recs if r.rating_delta is not None]
            if deltas:
                net = sum(deltas)
                sign = "+" if net > 0 else ""
                color = "#4ade80" if net > 0 else ("#f87171" if net < 0 else c["fg"])
                self.lbl_kpi_delta.configure(text=f"{sign}{net}", fg=color)
            elif len(rated) >= 2 and rated[0].self_rating is not None:
                net = latest - rated[0].self_rating
                sign = "+" if net > 0 else ""
                color = "#4ade80" if net > 0 else ("#f87171" if net < 0 else c["fg"])
                self.lbl_kpi_delta.configure(text=f"{sign}{net}", fg=color)
            else:
                self.lbl_kpi_delta.configure(text="—", fg=c["muted"])
        else:
            self.lbl_kpi_rating.configure(text="—", fg=c["muted"])
            self.lbl_kpi_delta.configure(text="—", fg=c["muted"])

    def _render_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._row_to_record.clear()

        # Most recent games first
        for rec in reversed(self._filtered_records):
            ts_str = rec.started_dt.strftime("%Y-%m-%d %H:%M")
            delta_str = ""
            if rec.rating_delta is not None:
                delta_str = f"{rec.rating_delta:+d}"
            mode_str = "Caps Lock" if rec.caps_lock_used else "Bot"
            res_str = rec.result.capitalize()
            tag = rec.result if rec.result in ("win", "loss", "draw") else "unknown"

            iid = self.tree.insert(
                "",
                tk.END,
                values=(
                    ts_str,
                    rec.site,
                    rec.side.capitalize(),
                    rec.time_control or "—",
                    res_str,
                    rec.self_rating if rec.self_rating is not None else "—",
                    delta_str or "—",
                    rec.opp_rating if rec.opp_rating is not None else "—",
                    rec.bot_moves,
                    mode_str,
                    rec.url or "—",
                ),
                tags=(tag,),
            )
            self._row_to_record[iid] = rec

    def _draw_chart(self) -> None:
        cv = self.canvas
        cv.delete("all")
        c = self.colors

        w = cv.winfo_width()
        h = cv.winfo_height()
        if w < 50:
            w = 800
        if h < 50:
            h = 135

        rated = [r for r in self._filtered_records if r.self_rating is not None]
        if not rated:
            cv.create_text(
                w // 2,
                h // 2,
                text="No rated games recorded yet — finished games will appear here automatically.",
                fill=c["muted"],
                font=("DejaVu Sans", 9),
            )
            return

        # Group rated games by site so Lichess and Chess.com never mix on one Y-axis.
        by_site: Dict[str, List[GameRecord]] = {}
        for rec in rated:
            by_site.setdefault(rec.site or "unknown", []).append(rec)

        site_order = [s for s in ("lichess", "chess_com") if s in by_site]
        for s in by_site:
            if s not in site_order:
                site_order.append(s)

        num_panels = len(site_order)
        gap = 12 if num_panels > 1 else 0
        panel_w = (w - gap * (num_panels - 1)) / num_panels

        site_titles = {"lichess": "Lichess", "chess_com": "Chess.com"}
        site_line_colors = {"lichess": "#3b82f6", "chess_com": "#22c55e"}

        for idx, site in enumerate(site_order):
            x0 = idx * (panel_w + gap)
            x1 = x0 + panel_w
            if idx > 0:
                sep_x = x0 - gap / 2
                cv.create_line(sep_x, 6, sep_x, h - 6, fill=c["border"])
            self._draw_site_subplot(
                cv=cv,
                x0=x0,
                x1=x1,
                h=h,
                title=site_titles.get(site, site),
                line_color=site_line_colors.get(site, c["accent"]),
                points=by_site[site],
            )

    @staticmethod
    def _nice_y_bounds(ratings: List[int]) -> tuple[int, int, List[int]]:
        """Compute clean rounded (lo, hi, ticks) for a rating Y-axis."""
        r_min = min(ratings)
        r_max = max(ratings)
        span = r_max - r_min
        if span == 0:
            step = 10
            mid = int(round(r_min / step)) * step
            lo = mid - step
            hi = mid + step
            return lo, hi, [lo, mid, hi]

        # Choose a clean tick step that yields 3-4 ticks
        raw_step = max(span / 2.0, 5.0)
        for cand in (5, 10, 20, 25, 50, 100, 200):
            if cand >= raw_step:
                step = cand
                break
        else:
            step = int(((raw_step + 99) // 100) * 100)

        lo = (r_min // step) * step
        hi = ((r_max + step - 1) // step) * step
        if hi == lo:
            hi = lo + step
        if (hi - lo) == step:
            # Add one tick of breathing room when span fits inside a single step
            lo -= step // 2
            hi += step // 2
            ticks = [lo, (lo + hi) // 2, hi]
            return lo, hi, ticks

        ticks = list(range(lo, hi + 1, step))
        if len(ticks) > 5:
            ticks = [lo, (lo + hi) // 2, hi]
        return lo, hi, ticks

    def _draw_site_subplot(
        self,
        cv: tk.Canvas,
        x0: float,
        x1: float,
        h: float,
        title: str,
        line_color: str,
        points: List[GameRecord],
    ) -> None:
        c = self.colors
        pad_l, pad_r, pad_t, pad_b = 64, 16, 24, 16
        plot_l = x0 + pad_l
        plot_r = x1 - pad_r
        plot_w = max(10.0, plot_r - plot_l)
        plot_h = max(10.0, h - pad_t - pad_b)

        ratings = [int(r.self_rating) for r in points if r.self_rating is not None]
        lo, hi, ticks = self._nice_y_bounds(ratings)

        # Subplot title with latest rating
        latest = ratings[-1]
        cv.create_text(
            plot_l,
            10,
            text=f"{title}  (latest: {latest}, n={len(points)})",
            anchor=tk.W,
            fill=c["fg"],
            font=("DejaVu Sans", 8, "bold"),
        )

        # Horizontal gridlines & clean Y-axis labels
        y_span = max(1, hi - lo)
        for val in ticks:
            frac = (val - lo) / y_span
            y = pad_t + plot_h * (1.0 - frac)
            cv.create_line(plot_l, y, plot_r, y, fill=c["panel_alt"], dash=(2, 4))
            cv.create_text(
                plot_l - 8,
                y,
                text=str(val),
                anchor=tk.E,
                fill=c["muted"],
                font=("DejaVu Sans", 8),
            )

        # Plot polyline & outcome-coloured dots
        coords = []
        n = len(points)
        for idx, rec in enumerate(points):
            assert rec.self_rating is not None
            x = plot_l + (plot_w * 0.5 if n == 1 else plot_w * idx / (n - 1))
            y = pad_t + plot_h * (1.0 - (rec.self_rating - lo) / y_span)
            coords.append((x, y, rec))

        if len(coords) >= 2:
            flat = [v for x, y, _ in coords for v in (x, y)]
            cv.create_line(*flat, fill=line_color, width=2)

        dot_colors = {
            "win": "#4ade80",
            "loss": "#f87171",
            "draw": "#fbbf24",
        }
        for x, y, rec in coords:
            fill = dot_colors.get(rec.result, c["muted"])
            r_px = 4.0 if n <= 40 else 2.5
            cv.create_oval(x - r_px, y - r_px, x + r_px, y + r_px, fill=fill, outline=c["console_bg"], width=1)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _selected_record(self) -> Optional[GameRecord]:
        sel = self.tree.selection()
        if not sel:
            return None
        return self._row_to_record.get(sel[0])

    def _open_selected_url(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        if not rec.url:
            messagebox.showinfo(
                "No URL Matched",
                "No local Chrome History URL was matched for this game.\n"
                "Make sure Chrome has flushed its History (or click Refresh).",
            )
            return
        webbrowser.open(rec.url)

    def _copy_selected_url(self) -> None:
        rec = self._selected_record()
        if rec is None or not rec.url:
            return
        self.clipboard_clear()
        self.clipboard_append(rec.url)

    def _export_csv(self) -> None:
        if not self._filtered_records:
            messagebox.showinfo("Export CSV", "No games to export.")
            return
        path = filedialog.asksaveasfilename(
            title="Export Game History to CSV",
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if not path:
            return
        fieldnames = [
            "started_at",
            "ended_at",
            "site",
            "side",
            "time_control",
            "result",
            "result_source",
            "self_rating",
            "rating_delta",
            "opp_rating",
            "bot_moves",
            "caps_lock_used",
            "url",
        ]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self._filtered_records:
                row = rec.to_dict()
                row["started_at"] = rec.started_dt.isoformat(timespec="seconds")
                row["ended_at"] = datetime.fromtimestamp(rec.ended_at).isoformat(timespec="seconds")
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        messagebox.showinfo("Export CSV", f"Exported {len(self._filtered_records)} games to {path}")
