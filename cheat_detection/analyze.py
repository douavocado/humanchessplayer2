"""CLI for the human-likeness diagnostic.

Quick path -- one command does fetch -> baseline -> report:

    venv/bin/python -m cheat_detection.analyze run \
        --user my_bot_account --rating 2300 2600 --perf bullet \
        --corpus cheat_detection/corpora/bullet_1plus0_2300_plus.pgn \
        --baseline cheat_detection/baselines/bullet_2300_2600.json \
        --out-md report.md

Individual steps (baseline / report / fetch-games) remain available below.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from common.game_history import DEFAULT_HISTORY_FILE

from .auto_audit import add_auto_audit_args
from .auto_audit import run_auto_audit_from_args as cmd_auto_audit
from .baseline import Baseline, build_baseline
from .config import AnalysisConfig
from .fetch_chesscom import fetch_chesscom_user_games
from .fetch_lichess import fetch_user_games
from .fetch_session import export_session_games, parse_iso_timestamp
from .offpolicy_replay import (
    add_replay_args,
    run_mate_offpolicy_fallback,
)
from .offpolicy_replay import run_from_args as cmd_replay
from .orchestrate import DiagnosticSpec, run_diagnostic, save_result
from .outlier_check import evaluate as evaluate_outliers
from .parallel import collect_units
from .peer_audit import add_peers_args
from .peer_audit import run_peers_from_args as cmd_peers
from .pgn_loader import parse_tc_seconds  # re-exported for existing importers
from .position_suite import add_suite_args
from .position_suite import run_suite_from_args as cmd_suite
from .report import build_report, summarize_mate_conversion


def _progress_printer(label: str):
    return lambda n: print(f"  {label}: processed {n} games...", flush=True)


def _add_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--depth", type=int, help="Stockfish analysis depth (default 10)")
    p.add_argument("--multipv", type=int, help="candidate moves per position (default 5)")
    p.add_argument("--threads", type=int, help="Stockfish threads")
    p.add_argument("--hash", type=int, dest="hash_mb", help="Stockfish hash (MB)")
    p.add_argument("--workers", type=int,
                   help="parallel analysis processes, each with its own Stockfish "
                        "(default 1 = sequential; try ~cores/2 with --threads 2)")
    p.add_argument("--min-moves", type=int, default=10,
                   help="minimum analysed moves for a unit to count (default 10)")
    p.add_argument("--test", choices=["effect-size", "welch"], dest="test_mode",
                   help="what flags a feature: effect-size |z| >= 2 vs human spread "
                        "(default), or a Welch two-sample t-test at --alpha")
    p.add_argument("--alpha", type=float, dest="flag_pvalue",
                   help="significance level for --test welch (default 0.05)")
    p.add_argument("--allow-tc-mismatch", action="store_true",
                   help="downgrade the TimeControl header check to a warning. "
                        "Mixing clocks muddies every timing feature, so this "
                        "is an escape hatch, not a normal mode.")


def _add_filter_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--opponent-rating", type=int, nargs=2, metavar=("MIN", "MAX"),
                   help="only count a player's game when the OPPONENT's Elo is "
                        "in this band (e.g. 2600 2900)")
    p.add_argument("--rating-diff", type=int, nargs=2, metavar=("MIN", "MAX"),
                   help="only count a player's game when (own Elo - opponent Elo) "
                        "is in this range; e.g. -9999 -200 keeps only players "
                        "outrated by at least 200")


def _filters_from_args(args) -> dict:
    return {
        "opponent_band": tuple(args.opponent_rating) if args.opponent_rating else None,
        "diff_range": tuple(args.rating_diff) if args.rating_diff else None,
    }


def _config_from_args(args) -> AnalysisConfig:
    cfg = AnalysisConfig()
    for attr in ("depth", "multipv", "threads", "hash_mb", "workers", "flag_pvalue"):
        v = getattr(args, attr, None)
        if v is not None:
            setattr(cfg, attr, v)
    if getattr(args, "test_mode", None):
        cfg.test_mode = args.test_mode.replace("-", "_")
    if getattr(args, "tc", None):
        cfg.initial_time = parse_tc_seconds(args.tc)
    if getattr(args, "allow_tc_mismatch", False):
        cfg.strict_tc = False
    return cfg


def cmd_baseline(args) -> int:
    cfg = _config_from_args(args)
    band = (args.rating[0], args.rating[1])
    print(f"Building baseline (rating {band[0]}-{band[1]}) from {args.pgn} ...")
    baseline = build_baseline(
        args.pgn, band, cfg,
        max_games=args.max_games, min_moves=args.min_moves,
        on_progress=_progress_printer("baseline"),
        **_filters_from_args(args),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    baseline.to_json(args.out)
    print(f"Wrote baseline with {baseline.n_units} human units -> {args.out}")
    return 0


def _maybe_run_mate_fallback(args, bot_units, cfg):
    """Return an off-policy mate-conversion fallback result when in-game
    forced-mate opportunities are insufficient."""
    summary = summarize_mate_conversion(bot_units, cfg)
    if summary.get("status") == "ok":
        return None
    pgn = getattr(args, "mate_offpolicy_pgn", None)
    if not pgn:
        print(
            f"Insufficient in-game mate chances ({summary['opportunities']} "
            f"< {summary['min_opportunities']}); pass --mate-offpolicy-pgn "
            "<human corpus> to run off-policy fallback.",
            file=sys.stderr,
        )
        return None
    from simulation.game_runner import BotSpec
    band = (
        tuple(args.mate_offpolicy_rating)
        if getattr(args, "mate_offpolicy_rating", None) else None
    )
    print(
        f"Insufficient in-game mate chances ({summary['opportunities']} "
        f"< {summary['min_opportunities']}); running targeted off-policy "
        f"fallback on {pgn} ...",
        file=sys.stderr,
    )
    fallback = run_mate_offpolicy_fallback(
        pgn,
        cfg,
        rating_band=band,
        bot_spec=BotSpec(
            prob_model=getattr(args, "mate_offpolicy_prob_model", None),
            opening_book_fast_path=getattr(
                args, "mate_offpolicy_opening_book_fast_path", None
            ),
        ),
        max_units=getattr(args, "mate_offpolicy_max_units", 20),
        min_moves=getattr(args, "min_moves", 10),
        workers=getattr(args, "mate_offpolicy_workers", 1),
        seed=1,
        on_log=print,
    )
    print(
        f"Mate fallback: {fallback.get('status')} "
        f"({fallback.get('opportunities')} mate chances)",
        file=sys.stderr,
    )
    return fallback


def cmd_report(args) -> int:
    cfg = _config_from_args(args)
    baseline = Baseline.from_json(args.baseline)
    if baseline.initial_time is None:
        print(f"WARNING: baseline {args.baseline!r} predates the initial_time "
              f"field (legacy baseline); assuming it matches the configured "
              f"{cfg.initial_time:g}s. Verify separately if unsure.",
              file=sys.stderr)
    elif float(baseline.initial_time) != float(cfg.initial_time):
        print(f"WARNING: baseline {args.baseline!r} was built at "
              f"{baseline.initial_time:g}s but this report is configured for "
              f"{cfg.initial_time:g}s (--tc). Mixing clocks muddies every "
              f"timing feature (long_think_secs/time_pressure_secs derive "
              f"from initial_time).", file=sys.stderr)
    players = {p.lower() for p in args.player} if args.player else None

    bot_units = collect_units(
        args.pgn, cfg,
        player_filter=players,
        max_games=args.max_games,
        min_moves=args.min_moves,
        on_progress=_progress_printer("report"),
        **_filters_from_args(args),
    )

    if not bot_units:
        print("No qualifying games found for the bot. Check --player and PGN.",
              file=sys.stderr)
        return 1

    mate_fallback = _maybe_run_mate_fallback(args, bot_units, cfg)
    md, report_dict = build_report(bot_units, baseline, cfg, mate_fallback=mate_fallback)

    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"Wrote markdown report -> {args.out_md}")
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(report_dict, fh, indent=2)
        print(f"Wrote JSON report -> {args.out_json}")
    if not args.out_md and not args.out_json:
        print(md)
    return 0


def cmd_fetch_games(args) -> int:
    since = parse_iso_timestamp(args.since) if args.since else None
    until = parse_iso_timestamp(args.until) if args.until else None
    if args.site == "chess_com":
        fetch_chesscom_user_games(
            args.user, args.out, max_games=args.max_games,
            perf_type=args.perf, time_control=args.tc,
            since=since, until=until, on_log=print,
        )
    else:
        fetch_user_games(
            args.user, args.out, max_games=args.max_games,
            perf_type=args.perf, time_control=args.tc,
            since=since, until=until, on_log=print,
        )
    return 0


def cmd_run(args) -> int:
    cfg = _config_from_args(args)
    spec = DiagnosticSpec(
        username=args.user,
        rating_band=(args.rating[0], args.rating[1]),
        site=args.site,
        perf=args.perf,
        time_control=args.tc,
        bot_pgn=args.pgn,
        baseline_path=args.baseline,
        corpus_pgn=args.corpus,
        bot_max_games=args.max_games,
        baseline_max_games=args.baseline_max_games,
        fetch_max_games=args.fetch_max_games,
        since=parse_iso_timestamp(args.since) if args.since else None,
        until=parse_iso_timestamp(args.until) if args.until else None,
        **_filters_from_args(args),
    )
    workdir = args.workdir or os.path.join(os.path.dirname(__file__), "runs")
    try:
        result = run_diagnostic(
            cfg, spec, workdir,
            on_log=print,
            on_progress=_progress_printer("analysing"),
            on_phase=lambda ph: print(f"== phase: {ph} =="),
        )
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if args.out_md or args.out_json:
        save_result(result,
                    args.out_md or os.path.join(workdir, "report.md"),
                    args.out_json or os.path.join(workdir, "report.json"))
        print(f"Saved report to {args.out_md or workdir}")
    else:
        print(result.markdown)
    return 0


def cmd_session(args) -> int:
    cfg = _config_from_args(args)
    baseline = Baseline.from_json(args.baseline)
    workdir = args.workdir or os.path.join(os.path.dirname(__file__), "runs")
    os.makedirs(workdir, exist_ok=True)
    pgn_path = args.out_pgn or os.path.join(workdir, "session_games.pgn")

    exp = export_session_games(
        pgn_path,
        history_path=args.history,
        sessions=args.session,
        last_sessions=args.last_sessions,
        since=parse_iso_timestamp(args.since) if args.since else None,
        until=parse_iso_timestamp(args.until) if args.until else None,
        site=args.site,
        time_control=args.tc,
        commit=args.commit,
        chesscom_user=args.chesscom_user,
        include_aborted=args.include_aborted,
        on_log=print,
    )
    if exp.exported_games == 0:
        print("No games exported from game_history.jsonl for the given filters.",
              file=sys.stderr)
        return 1

    players_list = args.player or exp.inferred_players
    if not players_list:
        print("Could not infer bot username from fetched PGNs; pass --player.",
              file=sys.stderr)
        return 1
    print(f"Profiling bot player(s): {', '.join(players_list)}")

    bot_units = collect_units(
        pgn_path, cfg,
        player_filter={p.lower() for p in players_list},
        max_games=args.max_games,
        min_moves=args.min_moves,
        on_progress=_progress_printer("session"),
        **_filters_from_args(args),
    )
    if not bot_units:
        print("No qualifying games after parsing/filtering. Check --min-moves, "
              "--tc, or --player.", file=sys.stderr)
        return 1

    mate_fallback = _maybe_run_mate_fallback(args, bot_units, cfg)
    md, report_dict = build_report(bot_units, baseline, cfg, mate_fallback=mate_fallback)
    out_json = args.out_json
    if args.dispersion and not out_json:
        out_json = os.path.join(workdir, "session_report.json")
    if args.out_md:
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"Wrote markdown report -> {args.out_md}")
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(report_dict, fh, indent=2)
        print(f"Wrote JSON report -> {out_json}")
    if not args.out_md and not args.out_json:
        print(md)

    if args.dispersion and out_json:
        summary, rows = evaluate_outliers(out_json, args.dispersion)
        print(
            f"\nOutlier check ({len(bot_units)} units vs {os.path.basename(args.dispersion)}): "
            f"z-flags={summary['z_flags']}  "
            f"player-outlier={summary['player_outliers']}  "
            f"persistent-bf={summary['persistent_bf']}  "
            f"mean|player_z|={summary['mean_abs_player_z']:.3f}"
        )
        for r in sorted(rows, key=lambda r: -abs(r.get("player_z", 0))):
            if r.get("OUT") or r.get("PBF") or r.get("Z"):
                marks = ("Z" if r.get("Z") else " ") + \
                        ("O" if r.get("OUT") else " ") + \
                        ("V" if r.get("PBF") else " ")
                pz = r.get("player_z")
                pz_s = f"{pz:+.2f}" if pz is not None else "  n/a"
                print(f"  [{marks}] {r['key']:<28} player_z={pz_s}  bot={r['bot']:.4g}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cheat_detection.analyze",
                                     description="Human-likeness diagnostic for the bot")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prun = sub.add_parser("run", help="one-shot: fetch games -> ensure baseline -> report")
    prun.add_argument("--user", required=True, help="Lichess or Chess.com account of the bot")
    prun.add_argument("--site", choices=["lichess", "chess_com"], default="lichess",
                      help="platform to fetch bot games from (default lichess)")
    prun.add_argument("--rating", type=int, nargs=2, required=True, metavar=("MIN", "MAX"))
    prun.add_argument("--perf", default="bullet", help="bullet/blitz/rapid/classical")
    prun.add_argument("--tc", help="exact time control for the bot fetch, e.g. 60+0 "
                                   "(30+0 and 60+0 pacing differ ~2x; keep one clock). "
                                   "Also sets the analysis initial_time if provided.")
    prun.add_argument("--since", help="fetch games at/after ISO date/time (e.g. 2026-12-21)")
    prun.add_argument("--until", help="fetch games at/before ISO date/time")
    prun.add_argument("--baseline", required=True, help="baseline JSON (loaded if present, else built)")
    prun.add_argument("--corpus", help="human corpus PGN to build the baseline if it doesn't exist")
    prun.add_argument("--pgn", help="bot PGN (skip fetch; use this file instead)")
    prun.add_argument("--max-games", type=int, default=300, help="cap bot games analysed")
    prun.add_argument("--baseline-max-games", type=int, help="cap baseline games when building")
    prun.add_argument("--fetch-max-games", type=int, default=300, help="games to download")
    prun.add_argument("--workdir", help="where fetched games / outputs go")
    prun.add_argument("--out-md", help="write markdown report here")
    prun.add_argument("--out-json", help="write JSON report here")
    _add_engine_args(prun)
    _add_filter_args(prun)
    prun.set_defaults(func=cmd_run)

    pf = sub.add_parser("fetch-games", help="download a Lichess or Chess.com user's games as PGN")
    pf.add_argument("--user", required=True)
    pf.add_argument("--site", choices=["lichess", "chess_com"], default="lichess",
                    help="platform to fetch from (default lichess)")
    pf.add_argument("--out", required=True)
    pf.add_argument("--max-games", type=int, default=300)
    pf.add_argument("--perf", default="bullet")
    pf.add_argument("--tc", help="exact time control to keep, e.g. 60+0")
    pf.add_argument("--since", help="fetch games at/after ISO date/time")
    pf.add_argument("--until", help="fetch games at/before ISO date/time")
    pf.set_defaults(func=cmd_fetch_games)

    pb = sub.add_parser("baseline", help="build a human baseline from a Lichess dump")
    pb.add_argument("--pgn", required=True, help="human PGN dump")
    pb.add_argument("--rating", type=int, nargs=2, required=True, metavar=("MIN", "MAX"),
                    help="rating band to include (both players' Elo filtered)")
    pb.add_argument("--out", required=True, help="output baseline JSON path")
    pb.add_argument("--max-games", type=int, help="cap games analysed (for speed)")
    _add_engine_args(pb)
    _add_filter_args(pb)
    pb.add_argument("--tc", default="60+0",
                    help="time control of the corpus, e.g. 180+0 (default "
                         "60+0). Sets the initial clock that long-think and "
                         "time-pressure thresholds derive from.")
    pb.set_defaults(func=cmd_baseline)

    pr = sub.add_parser("report", help="report bot vs. human baseline")
    pr.add_argument("--pgn", required=True, help="the bot's games")
    pr.add_argument("--player", nargs="+", help="bot account name(s) to profile")
    pr.add_argument("--baseline", required=True, help="baseline JSON from the 'baseline' step")
    pr.add_argument("--out-md", help="write markdown report here")
    pr.add_argument("--out-json", help="write JSON report here")
    pr.add_argument("--max-games", type=int, help="cap games analysed")
    _add_engine_args(pr)
    _add_filter_args(pr)
    pr.add_argument("--tc", default="60+0",
                    help="time control of the corpus, e.g. 180+0 (default "
                         "60+0). Sets the initial clock that long-think and "
                         "time-pressure thresholds derive from.")
    pr.add_argument("--mate-offpolicy-pgn",
                    help="human corpus PGN used for targeted off-policy mating-"
                         "conversion fallback when the bot sample has too few "
                         "in-game forced-mate chances")
    pr.add_argument("--mate-offpolicy-rating", type=int, nargs=2, metavar=("MIN", "MAX"),
                    help="rating band for the human mate-fallback corpus")
    pr.add_argument("--mate-offpolicy-max-units", type=int, default=20,
                    help="max human game sides containing forced mates to replay (default 20)")
    pr.add_argument("--mate-offpolicy-workers", type=int, default=1,
                    help="worker processes for the off-policy mate fallback")
    pr.add_argument("--mate-offpolicy-prob-model", default=None,
                    help="optional policy model override for the mate fallback")
    pr.add_argument("--mate-offpolicy-opening-book-fast-path", action="store_true", default=None,
                    help="enable opening-book fast path for the mate fallback")
    pr.set_defaults(func=cmd_report)

    ps = sub.add_parser(
        "session",
        help="export and report real bot games from logs/game_history.jsonl",
    )
    ps.add_argument("--history", default=str(DEFAULT_HISTORY_FILE),
                    help="path to game_history.jsonl")
    ps.add_argument("--session", action="append",
                    help="session ID or directory (repeatable)")
    ps.add_argument("--last-sessions", type=int,
                    help="include the N most recent sessions in game_history.jsonl")
    ps.add_argument("--since", help="include games started at/after ISO date/time")
    ps.add_argument("--until", help="include games started at/before ISO date/time")
    ps.add_argument("--site", choices=["all", "lichess", "chess_com"], default="all")
    ps.add_argument("--commit", help="filter games recorded on a git commit prefix")
    ps.add_argument("--chesscom-user",
                    help="Chess.com username (required when exporting Chess.com session games)")
    ps.add_argument("--player", nargs="+",
                    help="override auto-inferred bot username(s) for profiling")
    ps.add_argument("--baseline", required=True, help="baseline JSON from the 'baseline' step")
    ps.add_argument("--dispersion", help="optional dispersion JSON to run outlier_check")
    ps.add_argument("--tc", default="60+0", help="exact time control (default 60+0)")
    ps.add_argument("--include-aborted", action="store_true")
    ps.add_argument("--max-games", type=int, help="cap games analysed")
    ps.add_argument("--workdir", help="directory for exported PGN / default JSON")
    ps.add_argument("--out-pgn", help="where to save the exported session PGN")
    ps.add_argument("--out-md", help="write markdown report here")
    ps.add_argument("--out-json", help="write JSON report here")
    ps.add_argument("--mate-offpolicy-pgn",
                    help="human corpus PGN for off-policy mate-conversion fallback")
    ps.add_argument("--mate-offpolicy-rating", type=int, nargs=2, metavar=("MIN", "MAX"),
                    help="rating band for the mate-fallback corpus")
    ps.add_argument("--mate-offpolicy-max-units", type=int, default=20)
    ps.add_argument("--mate-offpolicy-workers", type=int, default=1)
    ps.add_argument("--mate-offpolicy-prob-model", default=None)
    ps.add_argument("--mate-offpolicy-opening-book-fast-path", action="store_true", default=None)
    _add_engine_args(ps)
    _add_filter_args(ps)
    ps.set_defaults(func=cmd_session)

    prep = sub.add_parser(
        "replay",
        help="off-policy teacher-forcing replay of the bot on real human games",
    )
    add_replay_args(prep)
    prep.set_defaults(func=cmd_replay)

    psuite = sub.add_parser(
        "suite",
        help="run curated position Monte Carlo regression suite",
    )
    add_suite_args(psuite)
    psuite.set_defaults(func=cmd_suite)

    ppeers = sub.add_parser(
        "peers",
        help="Leave-One-Player-Out metric robustness & side-by-side human peer comparison",
    )
    add_peers_args(ppeers)
    ppeers.set_defaults(func=cmd_peers)

    paudit = sub.add_parser(
        "auto-audit",
        help="post-game context-conditioned danger scoring & low-priority history watcher",
    )
    add_auto_audit_args(paudit)
    paudit.set_defaults(func=cmd_auto_audit)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
