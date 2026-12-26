"""CLI: simulate bot self-play games and write PGN for cheat_detection.

Example (from repo root):

    venv/bin/python -m simulation.run --games 20 --tc 60+0 --seed 1 \
        --workers 5 --out simulation/games/selfplay_60plus0.pgn

The output parses directly with cheat_detection, e.g.:

    venv/bin/python -m cheat_detection.analyze report \
        --pgn simulation/games/selfplay_60plus0.pgn \
        --player SimBotWhite SimBotBlack \
        --baseline cheat_detection/baselines/bullet_1plus0_2300_2600.json

Asymmetric matchups: the two bots ("a" and "b") can differ in rating,
difficulty (engine playing_level), quickness (move-time pacing) and mouse
speed via --a-*/--b-* flags; the shared --rating/--difficulty/--quickness
flags remain the default for both. --sides alternate swaps colours every
game (bot a is white in games 0, 2, 4...), so a matchup can be profiled
colour-balanced; PGN headers carry the right name/Elo per game either way.

Parallelism: games are independent, so --workers N runs N processes, each
with its own Engine pair (each pair holds several Stockfish subprocesses and
the torch models — keep N around cores/3). Seeds are partitioned
deterministically (worker w plays seeds[w::N]), so the same
(games, seed, workers) triple reproduces the same games; changing the worker
count changes which engine-state history precedes each game, so per-game
results are only guaranteed stable for a fixed worker count.

Progress: a tqdm bar on stderr, one tick per finished game, with per-game
summary lines written through it; --plain swaps the bar for plain stderr
lines (machine-readable, used by the GUI). Workers silence stdout (the
engine's raw prints would otherwise garble the bar); pipe stderr if capturing
progress.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import multiprocessing as mp
import os
import queue as queue_mod
import sys
import time
from collections import Counter
from dataclasses import asdict


DEFAULT_OUT_DIR = os.path.join(os.path.dirname(__file__), "games")


def _play_chunk(task: tuple) -> list:
    """Worker: create one Engine pair and play a list of jobs on it.

    Module-level (picklable) and self-contained: runs in a spawned process.
    ``jobs`` is [(seed, a_plays_white), ...]. Emits progress events to
    ``progress_q`` ({"type": "loaded"|"game", ...}) and returns
    [(SimGame, wall_secs), ...] in the order played. Engine stdout (raw
    [ENGINE] prints) is silenced so the progress bar stays clean.
    """
    worker_id, jobs, cfg, progress_q = task
    import torch
    torch.set_num_threads(1)  # N workers x default 8 threads would thrash

    results = []
    with open(os.devnull, "w") as devnull, \
            contextlib.redirect_stdout(devnull):
        from engine import Engine
        from .game_runner import GameRunner

        engine_a = Engine(playing_level=cfg.bot_a.difficulty,
                          quickness=cfg.bot_a.quickness,
                          eval_noise_scale=cfg.bot_a.eval_noise_scale,
                          moderate_sharpness_breadth_bonus=cfg.bot_a.moderate_sharpness_breadth_bonus,
                          midgame_premove_veto_p=cfg.bot_a.midgame_premove_veto_p,
                          opening_breadth_strength_bonus=cfg.bot_a.opening_breadth_strength_bonus,
                          midgame_breadth_strength_bonus=cfg.bot_a.midgame_breadth_strength_bonus,
                          ambiguity_forced_snap_delta=cfg.bot_a.ambiguity_forced_snap_delta,
                          ambiguity_messy_snap_delta=cfg.bot_a.ambiguity_messy_snap_delta,
                          opening_book_fast_path=cfg.bot_a.opening_book_fast_path,
                          ponder_time_per_position=cfg.bot_a.ponder_time_per_position,
                          game_ponder_width_base=cfg.bot_a.game_ponder_width_base,
                          target_rating=cfg.bot_a.target_rating,
                          reeval_order=cfg.bot_a.reeval_order,
                          prob_model=cfg.bot_a.prob_model,
                          human_search_mode=cfg.bot_a.human_search_mode)
        engine_b = Engine(playing_level=cfg.bot_b.difficulty,
                          quickness=cfg.bot_b.quickness,
                          eval_noise_scale=cfg.bot_b.eval_noise_scale,
                          moderate_sharpness_breadth_bonus=cfg.bot_b.moderate_sharpness_breadth_bonus,
                          midgame_premove_veto_p=cfg.bot_b.midgame_premove_veto_p,
                          opening_breadth_strength_bonus=cfg.bot_b.opening_breadth_strength_bonus,
                          midgame_breadth_strength_bonus=cfg.bot_b.midgame_breadth_strength_bonus,
                          ambiguity_forced_snap_delta=cfg.bot_b.ambiguity_forced_snap_delta,
                          ambiguity_messy_snap_delta=cfg.bot_b.ambiguity_messy_snap_delta,
                          opening_book_fast_path=cfg.bot_b.opening_book_fast_path,
                          ponder_time_per_position=cfg.bot_b.ponder_time_per_position,
                          game_ponder_width_base=cfg.bot_b.game_ponder_width_base,
                          target_rating=cfg.bot_b.target_rating,
                          reeval_order=cfg.bot_b.reeval_order,
                          prob_model=cfg.bot_b.prob_model,
                          human_search_mode=cfg.bot_b.human_search_mode)
        if progress_q is not None:
            progress_q.put({"type": "loaded", "worker": worker_id,
                            "n_seeds": len(jobs)})
        try:
            runner = GameRunner(engine_a, engine_b, cfg)
            for job in jobs:
                if len(job) == 3:
                    seed, a_white, prefix = job
                else:
                    seed, a_white = job
                    prefix = None
                t0 = time.perf_counter()
                game = runner.play_game(seed, a_plays_white=a_white, prefix=prefix)
                wall = time.perf_counter() - t0
                results.append((game, wall))
                if progress_q is not None:
                    progress_q.put({
                        "type": "game", "worker": worker_id, "seed": seed,
                        "white": game.white_name,
                        "result": game.result, "termination": game.termination,
                        "plies": len(game.moves), "wall": wall,
                        "kinds": dict(Counter(m.kind for m in game.moves)),
                    })
        finally:
            engine_a.close_engines()
            engine_b.close_engines()
    return results


def _handle_event(ev: dict, bar) -> None:
    if ev["type"] == "loaded":
        bar.write(f"[w{ev['worker']}] engines loaded, "
                  f"{ev['n_seeds']} game(s) queued")
        return
    bar.write(f"[w{ev['worker']}] seed {ev['seed']} (white={ev['white']}): "
              f"{ev['result']} ({ev['termination']}) in {ev['plies']} plies, "
              f"{ev['wall']:.0f}s wall | {ev['kinds']}")
    bar.update(1)


class _PlainBar:
    """tqdm-free progress: one parseable stderr line per event (GUI-friendly)."""

    def __init__(self, total: int):
        self.done, self.total = 0, total

    def write(self, s: str) -> None:
        print(s, file=sys.stderr, flush=True)

    def update(self, n: int = 1) -> None:
        self.done += n
        print(f"[progress] {self.done}/{self.total} games done",
              file=sys.stderr, flush=True)

    def close(self) -> None:
        pass


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="simulation.run",
                                description="Simulate bot self-play games")
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--tc", default="60+0", help="time control, e.g. 60+0")
    p.add_argument("--site", choices=["lichess", "chess_com"], default="lichess",
                   help="source site semantics (premove clock charge: Lichess ~0s, chess.com 0.1s)")
    p.add_argument("--seed", type=int, default=0,
                   help="base seed; game i uses seed+i")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel worker processes, each with its own engine "
                        "pair (suggest up to physical cores; 1 = in-process)")
    p.add_argument("--rating", type=int, default=2450,
                   help="Elo for both bots unless --a-rating/--b-rating override")
    p.add_argument("--difficulty", type=int,
                   help="engine playing_level for both bots (default "
                        "common.constants.DIFFICULTY)")
    p.add_argument("--quickness", type=float,
                   help="move-time pacing for both bots (default common."
                        "constants.QUICKNESS); match the value your real games "
                        "used when comparing sim vs real")
    p.add_argument("--eval-noise-scale", type=float,
                   help="move-selection noise scale for both bots (default "
                        "common.constants.HUMAN_EVAL_NOISE_SCALE)")
    p.add_argument("--moderate-sharpness-bonus", type=int,
                   help="breadth bonus in the 0.10-0.25 sharpness band for "
                        "both bots (default common.search_constants."
                        "MODERATE_SHARPNESS_BREADTH_BONUS)")
    p.add_argument("--midgame-premove-veto-p", type=float,
                   help="probability of vetting an ordinary premove with "
                        "check_safe_premove, for both bots (default "
                        "common.search_constants.MIDGAME_PREMOVE_VETO_P)")
    from common.search_constants import REEVAL_ORDERS, HUMAN_SEARCH_MODES
    p.add_argument("--prob-model", default=None,
                   help="move-probability model: 'legacy' (default) or a "
                        "policy checkpoint name in models/model_weights/ "
                        "(e.g. policy_m2_mixed.pt)")
    p.add_argument("--human-search-mode", choices=HUMAN_SEARCH_MODES, default=None,
                   help="human move-selection / tree-traversal mode: "
                        "'legacy', 'recalibrated' (Option A), or "
                        "'myopic_tree' (Option B)")
    p.add_argument("--reeval-order", choices=REEVAL_ORDERS,
                   help="which root moves get the deeper second look when "
                        "there is not time for all of them (default "
                        "common.search_constants.REEVAL_ORDER)")
    p.add_argument("--target-rating", type=int,
                   help="playing-strength dial for both bots; snaps to a "
                        "supported level (common.strength_profiles."
                        "STRENGTH_LEVELS) because the measured resolution is "
                        "~200-300 Elo. Sets only knobs with a fitted rating "
                        "mapping (today: quickness). Explicit knob flags win")
    p.add_argument("--opening-book-fast-path", action="store_true", default=None,
                   help="consult the opening book before the analytics scans "
                        "so book moves skip them, for both bots (default "
                        "common.constants.OPENING_BOOK_FAST_PATH). The only "
                        "lever that raises the opening instant-move rate")
    p.add_argument("--ponder-time-per-position", type=float,
                   help="nominal ponder cost per position for both bots "
                        "(default common.search_constants."
                        "PONDER_TIME_PER_POSITION); lower buys ponder width")
    p.add_argument("--game-ponder-width-base", type=float,
                   help="base of the per-game ponder-coverage draw for both "
                        "bots (default common.constants."
                        "GAME_PONDER_WIDTH_BASE)")
    p.add_argument("--ambiguity-forced-snap-delta", type=float,
                   help="added to the intuition snap-gate probability when the "
                        "position has one clearly best move (ambiguity == 1), "
                        "for both bots (default common.constants."
                        "AMBIGUITY_FORCED_SNAP_DELTA)")
    p.add_argument("--ambiguity-messy-snap-delta", type=float,
                   help="subtracted from the intuition snap-gate probability "
                        "when several candidates are near-equal (ambiguity >= "
                        "2), for both bots (default common.constants."
                        "AMBIGUITY_MESSY_SNAP_DELTA)")
    p.add_argument("--opening-breadth-bonus", type=int,
                   help="extra root moves considered in the opening (out of "
                        "book), for both bots (default common.search_"
                        "constants.OPENING_BREADTH_STRENGTH_BONUS)")
    p.add_argument("--midgame-breadth-bonus", type=int,
                   help="extra root moves considered in the midgame, for "
                        "both bots (default common.search_constants."
                        "MIDGAME_BREADTH_STRENGTH_BONUS)")
    p.add_argument("--sides", choices=["fixed", "alternate"], default="fixed",
                   help="fixed: bot a is always white; alternate: colours swap "
                        "every game")
    for tag in ("a", "b"):
        p.add_argument(f"--{tag}-name", dest=f"{tag}_name",
                       help=f"bot {tag}'s PGN name")
        p.add_argument(f"--{tag}-rating", dest=f"{tag}_rating", type=int,
                       help=f"bot {tag}'s Elo (overrides --rating)")
        p.add_argument(f"--{tag}-difficulty", dest=f"{tag}_difficulty", type=int,
                       help=f"bot {tag}'s playing_level (overrides --difficulty)")
        p.add_argument(f"--{tag}-quickness", dest=f"{tag}_quickness", type=float,
                       help=f"bot {tag}'s pacing (overrides --quickness)")
        p.add_argument(f"--{tag}-mouse", dest=f"{tag}_mouse", type=float,
                       help=f"bot {tag}'s mouse quickness (default "
                            "common.constants.MOUSE_QUICKNESS)")
        p.add_argument(f"--{tag}-eval-noise-scale", dest=f"{tag}_eval_noise_scale", type=float,
                       help=f"bot {tag}'s eval-noise scale (overrides --eval-noise-scale)")
        p.add_argument(f"--{tag}-moderate-sharpness-bonus", dest=f"{tag}_moderate_sharpness_bonus", type=int,
                       help=f"bot {tag}'s moderate-sharpness breadth bonus "
                            "(overrides --moderate-sharpness-bonus)")
        p.add_argument(f"--{tag}-target-rating", dest=f"{tag}_target_rating", type=int,
                       help=f"bot {tag}'s strength dial (overrides --target-rating)")
        p.add_argument(f"--{tag}-prob-model", dest=f"{tag}_prob_model", default=None,
                       help=f"bot {tag}'s move-probability model "
                            "(overrides --prob-model)")
        p.add_argument(f"--{tag}-human-search-mode", dest=f"{tag}_human_search_mode",
                       choices=HUMAN_SEARCH_MODES, default=None,
                       help=f"bot {tag}'s human search mode "
                            "(overrides --human-search-mode)")
        p.add_argument(f"--{tag}-opening-book-fast-path", dest=f"{tag}_opening_book_fast_path",
                       action="store_true", default=None,
                       help=f"bot {tag}'s opening-book fast path "
                            "(overrides --opening-book-fast-path)")
        p.add_argument(f"--{tag}-ponder-time-per-position", dest=f"{tag}_ponder_time_per_position", type=float,
                       help=f"bot {tag}'s ponder cost per position "
                            "(overrides --ponder-time-per-position)")
        p.add_argument(f"--{tag}-game-ponder-width-base", dest=f"{tag}_game_ponder_width_base", type=float,
                       help=f"bot {tag}'s ponder-coverage base "
                            "(overrides --game-ponder-width-base)")
        p.add_argument(f"--{tag}-midgame-premove-veto-p", dest=f"{tag}_midgame_premove_veto_p", type=float,
                       help=f"bot {tag}'s ordinary-premove veto probability "
                            "(overrides --midgame-premove-veto-p)")
        p.add_argument(f"--{tag}-opening-breadth-bonus", dest=f"{tag}_opening_breadth_bonus", type=int,
                       help=f"bot {tag}'s opening breadth bonus "
                            "(overrides --opening-breadth-bonus)")
        p.add_argument(f"--{tag}-midgame-breadth-bonus", dest=f"{tag}_midgame_breadth_bonus", type=int,
                       help=f"bot {tag}'s midgame breadth bonus "
                            "(overrides --midgame-breadth-bonus)")
        p.add_argument(f"--{tag}-ambiguity-forced-snap-delta", dest=f"{tag}_ambiguity_forced_snap_delta", type=float,
                       help=f"bot {tag}'s forced-position snap-gate offset "
                            "(overrides --ambiguity-forced-snap-delta)")
        p.add_argument(f"--{tag}-ambiguity-messy-snap-delta", dest=f"{tag}_ambiguity_messy_snap_delta", type=float,
                       help=f"bot {tag}'s messy-position snap-gate offset "
                            "(overrides --ambiguity-messy-snap-delta)")
    p.add_argument("--max-plies", type=int, default=400)
    p.add_argument("--simulate-full", action="store_true",
                   help="play every game to a real conclusion instead of the "
                        "default: stop and adjudicate from a Stockfish eval "
                        "as soon as either side's clock drops below 25%% of "
                        "initial time (see simulation/adjudicate_result.py)")
    p.add_argument("--seed-pgn",
                   help="human corpus PGN to branch from (semi-off-policy "
                        "rollouts starting from real human middlegames/clocks)")
    p.add_argument("--seed-rating", type=int, nargs=2, default=[2500, 2800],
                   metavar=("MIN", "MAX"),
                   help="Elo band for --seed-pgn games (default 2500 2800)")
    p.add_argument("--branch-ply", type=int, nargs=2, default=[16, 36],
                   metavar=("MIN", "MAX"),
                   help="ply range to branch from in --seed-pgn (default 16 36)")
    p.add_argument("--out", help="output PGN path")
    p.add_argument("--plain", action="store_true",
                   help="plain-line progress on stderr instead of a tqdm bar")
    args = p.parse_args(argv)

    from cheat_detection.fetch_lichess import parse_time_control

    base, inc = parse_time_control(args.tc)

    # Heavy imports (torch, Stockfish) after arg validation.
    from .game_runner import BotSpec, SimConfig
    from .pgn_writer import write_games

    def spec(tag: str, default_name: str) -> BotSpec:
        g = lambda attr: getattr(args, f"{tag}_{attr}")  # noqa: E731
        return BotSpec(
            name=g("name") or default_name,
            rating=g("rating") if g("rating") is not None else args.rating,
            difficulty=(g("difficulty") if g("difficulty") is not None
                        else args.difficulty),
            quickness=(g("quickness") if g("quickness") is not None
                       else args.quickness),
            mouse_quickness=g("mouse"),
            eval_noise_scale=(g("eval_noise_scale") if g("eval_noise_scale") is not None
                              else args.eval_noise_scale),
            moderate_sharpness_breadth_bonus=(
                g("moderate_sharpness_bonus") if g("moderate_sharpness_bonus") is not None
                else args.moderate_sharpness_bonus),
            midgame_premove_veto_p=(
                g("midgame_premove_veto_p") if g("midgame_premove_veto_p") is not None
                else args.midgame_premove_veto_p),
            target_rating=(
                g("target_rating") if g("target_rating") is not None
                else args.target_rating),
            reeval_order=args.reeval_order,
            prob_model=(g("prob_model") if g("prob_model") is not None
                        else args.prob_model),
            human_search_mode=(g("human_search_mode") if g("human_search_mode") is not None
                               else args.human_search_mode),
            opening_book_fast_path=(
                g("opening_book_fast_path") if g("opening_book_fast_path") is not None
                else args.opening_book_fast_path),
            ponder_time_per_position=(
                g("ponder_time_per_position") if g("ponder_time_per_position") is not None
                else args.ponder_time_per_position),
            game_ponder_width_base=(
                g("game_ponder_width_base") if g("game_ponder_width_base") is not None
                else args.game_ponder_width_base),
            opening_breadth_strength_bonus=(
                g("opening_breadth_bonus") if g("opening_breadth_bonus") is not None
                else args.opening_breadth_bonus),
            midgame_breadth_strength_bonus=(
                g("midgame_breadth_bonus") if g("midgame_breadth_bonus") is not None
                else args.midgame_breadth_bonus),
            ambiguity_forced_snap_delta=(
                g("ambiguity_forced_snap_delta") if g("ambiguity_forced_snap_delta") is not None
                else args.ambiguity_forced_snap_delta),
            ambiguity_messy_snap_delta=(
                g("ambiguity_messy_snap_delta") if g("ambiguity_messy_snap_delta") is not None
                else args.ambiguity_messy_snap_delta),
        )

    # Default names keep the historic fixed-sides labels so existing
    # cheat_detection invocations (--player SimBotWhite SimBotBlack) still work.
    bot_a = spec("a", "SimBotWhite")
    bot_b = spec("b", "SimBotBlack")

    out_path = args.out or os.path.join(
        DEFAULT_OUT_DIR,
        f"selfplay_{args.tc.replace('+', 'plus')}_seed{args.seed}.pgn")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    cfg = SimConfig(initial_time=float(base), increment=float(inc),
                    site=args.site,
                    bot_a=bot_a, bot_b=bot_b, max_plies=args.max_plies,
                    simulate_full=args.simulate_full)

    prefixes = [None] * args.games
    if args.seed_pgn:
        from .seed_positions import sample_human_prefixes

        sampled = sample_human_prefixes(
            args.seed_pgn,
            args.games,
            rating_band=(args.seed_rating[0], args.seed_rating[1]),
            initial_time=float(base),
            branch_ply_range=(args.branch_ply[0], args.branch_ply[1]),
            seed=args.seed,
        )
        if not sampled:
            print(f"ERROR: no qualifying human games found in {args.seed_pgn} "
                  f"for rating {args.seed_rating} and branch ply {args.branch_ply}.",
                  file=sys.stderr)
            return 1
        if len(sampled) < args.games:
            print(f"WARNING: only {len(sampled)}/{args.games} human prefixes matched "
                  f"--seed-pgn; running {len(sampled)} games.", file=sys.stderr)
        prefixes = sampled

    jobs = [(args.seed + i, args.sides == "fixed" or i % 2 == 0, prefixes[i])
            for i in range(len(prefixes))]
    workers = max(1, min(args.workers, len(jobs)))

    t_start = time.perf_counter()
    if args.plain:
        bar = _PlainBar(len(jobs))
    else:
        from tqdm import tqdm
        bar = tqdm(total=len(jobs), unit="game", desc="simulating",
                   smoothing=0.1)
    if workers == 1:
        # In-process: a plain queue drained after each put via a tiny shim.
        class _Direct:
            @staticmethod
            def put(ev):
                _handle_event(ev, bar)
        chunk_results = [_play_chunk((0, jobs, cfg, _Direct()))]
    else:
        ctx = mp.get_context("spawn")  # fork mixes badly with torch/subprocs
        with ctx.Manager() as mgr:
            progress_q = mgr.Queue()
            tasks = [(w, jobs[w::workers], cfg, progress_q)
                     for w in range(workers)]
            with ctx.Pool(workers) as pool:
                async_res = pool.map_async(_play_chunk, tasks)
                while True:
                    try:
                        _handle_event(progress_q.get(timeout=0.5), bar)
                    except queue_mod.Empty:
                        if async_res.ready():
                            break
                # drain any events that raced the ready() check
                while True:
                    try:
                        _handle_event(progress_q.get_nowait(), bar)
                    except queue_mod.Empty:
                        break
                chunk_results = async_res.get()
    bar.close()
    total_wall = time.perf_counter() - t_start

    played = [item for chunk in chunk_results for item in chunk]
    played.sort(key=lambda gw: gw[0].seed)
    sims = [g for g, _ in played]

    manifest = {"tc": args.tc, "sides": args.sides,
                "bots": {"a": asdict(bot_a), "b": asdict(bot_b)},
                "base_seed": args.seed, "workers": workers,
                "total_wall_secs": round(total_wall, 1),
                "games": [{
                    "seed": g.seed, "white": g.white_name, "black": g.black_name,
                    "result": g.result,
                    "termination": g.termination, "plies": len(g.moves),
                    "wall_secs": round(wall, 1),
                    "move_kinds": dict(Counter(m.kind for m in g.moves)),
                } for g, wall in played]}

    date = datetime.date.today().strftime("%Y.%m.%d")
    write_games(sims, out_path, date=date)
    manifest_path = os.path.splitext(out_path)[0] + "_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nWrote {len(sims)} games -> {out_path} "
          f"({total_wall:.0f}s wall, {workers} worker(s))")
    print(f"Manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
