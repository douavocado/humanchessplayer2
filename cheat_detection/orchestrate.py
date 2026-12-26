"""One-call orchestration: fetch games -> ensure baseline -> report.

Both the CLI (`analyze.py run`) and the GUI drive this module, so the whole
pipeline lives in one place. Everything takes optional ``on_log`` / ``on_progress``
callbacks so a UI can show live status without the analysis code knowing about
any particular front-end.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable, Optional

from .baseline import Baseline, build_baseline
from .config import AnalysisConfig
from .fetch_chesscom import fetch_chesscom_user_games
from .fetch_lichess import fetch_user_games
from .parallel import collect_units
from .pipeline import Unit
from .offpolicy_replay import run_mate_offpolicy_fallback
from .report import FeatureComparison, build_report, compare, summarize_mate_conversion

LogFn = Optional[Callable[[str], None]]
ProgFn = Optional[Callable[[int], None]]


def _noop(*_a, **_k):
    return None


@dataclass
class DiagnosticResult:
    markdown: str
    report: dict
    comparisons: list[FeatureComparison]
    bot_units: list[Unit]
    baseline: Baseline


def generate_report(
    cfg: AnalysisConfig,
    bot_pgn: str,
    player: str,
    baseline: Baseline,
    max_games: Optional[int] = None,
    min_moves: int = 10,
    on_log: LogFn = None,
    on_progress: ProgFn = None,
    opponent_band: Optional[tuple[int, int]] = None,
    diff_range: Optional[tuple[Optional[int], Optional[int]]] = None,
    mate_fallback_pgn: Optional[str] = None,
    mate_fallback_rating: Optional[tuple[int, int]] = None,
    mate_fallback_workers: int = 1,
    mate_fallback_max_units: int = 20,
) -> DiagnosticResult:
    """Analyse the bot's games and compare to a loaded baseline."""
    log = on_log or _noop
    players = {player.lower()} if player else None

    log(f"Analysing bot games from {os.path.basename(bot_pgn)} ...")
    bot_units: list[Unit] = collect_units(
        bot_pgn, cfg,
        player_filter=players,
        max_games=max_games,
        min_moves=min_moves,
        on_progress=on_progress,
        opponent_band=opponent_band,
        diff_range=diff_range,
    )

    if not bot_units:
        raise ValueError(
            f"No qualifying games for player '{player}' in {bot_pgn}."
        )

    mate_fallback = None
    mate_summary = summarize_mate_conversion(bot_units, cfg)
    if mate_summary.get("status") != "ok":
        if mate_fallback_pgn:
            from simulation.game_runner import BotSpec
            log(
                f"Insufficient in-game mate chances ({mate_summary['opportunities']} "
                f"< {mate_summary['min_opportunities']}); running off-policy mate "
                f"fallback on {os.path.basename(mate_fallback_pgn)} ..."
            )
            mate_fallback = run_mate_offpolicy_fallback(
                mate_fallback_pgn, cfg,
                rating_band=mate_fallback_rating,
                bot_spec=BotSpec(),
                max_units=mate_fallback_max_units,
                min_moves=min_moves,
                workers=mate_fallback_workers,
                on_log=on_log,
            )
            log(f"Mate fallback: {mate_fallback.get('status')} "
                f"({mate_fallback.get('opportunities')} mate chances)")
        else:
            log(
                f"Insufficient in-game mate chances ({mate_summary['opportunities']} "
                f"< {mate_summary['min_opportunities']}); no fallback corpus given."
            )

    md, report_dict = build_report(
        bot_units, baseline, cfg, mate_fallback=mate_fallback
    )
    comps = compare(bot_units, baseline, cfg)
    log(f"Report ready: {len(bot_units)} bot units vs {baseline.n_units} human units.")
    return DiagnosticResult(md, report_dict, comps, bot_units, baseline)


def _filter_tag(opponent_band, diff_range) -> str:
    """Filename tag encoding the unit filters, e.g. 'opp2300-2400_diff-300--150'."""
    def end(v, default):
        return default if v is None else v
    parts = []
    if opponent_band:
        parts.append(f"opp{opponent_band[0]}-{opponent_band[1]}")
    if diff_range:
        parts.append(f"diff{end(diff_range[0], '')}-{end(diff_range[1], '')}")
    return "_".join(parts)


def ensure_baseline(
    cfg: AnalysisConfig,
    baseline_path: str,
    corpus_pgn: Optional[str],
    rating_band: tuple[int, int],
    max_games: Optional[int] = None,
    min_moves: int = 10,
    on_log: LogFn = None,
    on_progress: ProgFn = None,
    opponent_band: Optional[tuple[int, int]] = None,
    diff_range: Optional[tuple[Optional[int], Optional[int]]] = None,
) -> Baseline:
    """Load an existing baseline JSON, or build one from a corpus PGN.

    If opponent/diff filters are requested but ``baseline_path`` holds a
    baseline built with different filters, the mismatched file is left alone
    and a filter-tagged sibling (``<stem>__<tag>.json``) is loaded or built
    instead — comparing a filtered bot population against an unfiltered
    baseline would bias every feature.
    """
    log = on_log or _noop
    wanted = {
        "opponent_band": list(opponent_band) if opponent_band else None,
        "diff_range": list(diff_range) if diff_range else None,
    }
    if os.path.exists(baseline_path):
        baseline = Baseline.from_json(baseline_path)
        have = baseline.filters or {"opponent_band": None, "diff_range": None}
        if not (opponent_band or diff_range) or have == wanted:
            log(f"Loading existing baseline: {os.path.basename(baseline_path)}")
            return baseline
        stem, ext = os.path.splitext(baseline_path)
        tagged = f"{stem}__{_filter_tag(opponent_band, diff_range)}{ext}"
        log(f"{os.path.basename(baseline_path)} was built with "
            f"filters={baseline.filters}, not the requested ones — using "
            f"filter-tagged baseline {os.path.basename(tagged)} instead.")
        if os.path.exists(tagged):
            log(f"Loading existing baseline: {os.path.basename(tagged)}")
            return Baseline.from_json(tagged)
        baseline_path = tagged
    if not corpus_pgn:
        raise FileNotFoundError(
            f"Baseline {baseline_path} not found and no corpus given to build it."
        )
    log(f"Building baseline from {os.path.basename(corpus_pgn)} (fast if the "
        "corpus is already in the eval cache)...")
    baseline = build_baseline(
        corpus_pgn, rating_band, cfg,
        max_games=max_games, min_moves=min_moves, on_progress=on_progress,
        opponent_band=opponent_band, diff_range=diff_range,
    )
    if baseline.n_units < 100:
        log(f"WARNING: only {baseline.n_units} human units matched — z-scores "
            "and the variance test will be noisy. Widen the rating/filter "
            "bands, or raise/clear the baseline game cap "
            f"(currently {max_games or 'unlimited'}).")
    os.makedirs(os.path.dirname(os.path.abspath(baseline_path)), exist_ok=True)
    baseline.to_json(baseline_path)
    log(f"Baseline built: {baseline.n_units} human units -> {baseline_path}")
    return baseline


@dataclass
class DiagnosticSpec:
    username: str
    rating_band: tuple[int, int]
    site: str = "lichess"                    # "lichess" or "chess_com"
    perf: str = "bullet"                     # speed category (bullet/blitz/rapid/classical)
    time_control: Optional[str] = None       # exact clock, e.g. "60+0" (fetch filter)
    bot_pgn: Optional[str] = None            # if None, fetched from site
    baseline_path: str = ""
    corpus_pgn: Optional[str] = None         # used to build baseline if missing
    bot_max_games: int = 300
    baseline_max_games: Optional[int] = None
    fetch_max_games: int = 300
    since: Optional[float] = None            # optional Unix start timestamp for fetch
    until: Optional[float] = None            # optional Unix end timestamp for fetch
    # Optional unit filters, applied to BOTH the baseline humans and the bot's
    # units so the two populations stay comparable (e.g. underdogs vs underdogs).
    opponent_band: Optional[tuple[int, int]] = None
    diff_range: Optional[tuple[Optional[int], Optional[int]]] = None


def run_diagnostic(
    cfg: AnalysisConfig,
    spec: DiagnosticSpec,
    workdir: str,
    on_log: LogFn = None,
    on_progress: ProgFn = None,
    on_phase: Optional[Callable[[str], None]] = None,
) -> DiagnosticResult:
    """Full pipeline: fetch bot games (if needed) -> ensure baseline -> report."""
    log = on_log or _noop
    phase = on_phase or _noop
    os.makedirs(workdir, exist_ok=True)

    # 1. Bot games.
    bot_pgn = spec.bot_pgn
    if not bot_pgn:
        phase("fetch")
        site = (spec.site or "lichess").strip().lower()
        # TC-specific cache name so 60+0 and 30+0 fetches don't shadow each other.
        tc_tag = f"_{spec.time_control.replace('+', 'plus')}" if spec.time_control else ""
        site_tag = f"_{site}" if site != "lichess" else ""
        bot_pgn = os.path.join(workdir, f"bot{site_tag}_{spec.username}{tc_tag}.pgn")
        if os.path.exists(bot_pgn) and spec.since is None and spec.until is None:
            log(f"Using cached bot games: {bot_pgn}")
        elif site in ("chess_com", "chess.com", "chesscom"):
            fetch_chesscom_user_games(
                spec.username, bot_pgn,
                max_games=spec.fetch_max_games, perf_type=spec.perf,
                time_control=spec.time_control,
                since=spec.since, until=spec.until,
                on_log=on_log,
            )
        elif site == "lichess":
            fetch_user_games(
                spec.username, bot_pgn,
                max_games=spec.fetch_max_games, perf_type=spec.perf,
                time_control=spec.time_control,
                since=spec.since, until=spec.until,
                on_log=on_log,
            )
        else:
            raise ValueError(f"Unsupported site {spec.site!r}; expected 'lichess' or 'chess_com'.")

    # 2. Baseline.
    phase("baseline")
    baseline = ensure_baseline(
        cfg, spec.baseline_path, spec.corpus_pgn, spec.rating_band,
        max_games=spec.baseline_max_games, on_log=on_log, on_progress=on_progress,
        opponent_band=spec.opponent_band, diff_range=spec.diff_range,
    )

    # 3. Report.
    phase("report")
    return generate_report(
        cfg, bot_pgn, spec.username, baseline,
        max_games=spec.bot_max_games, on_log=on_log, on_progress=on_progress,
        opponent_band=spec.opponent_band, diff_range=spec.diff_range,
        mate_fallback_pgn=spec.corpus_pgn,
        mate_fallback_rating=spec.rating_band,
    )


def save_result(result: DiagnosticResult, md_path: str, json_path: str) -> None:
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(result.markdown)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(result.report, fh, indent=2)
