"""Off-policy ("teacher-forcing") replay of the bot on real human games.

Steps the live bot (``Engine`` + ``SimClient``) through real human-vs-human
games from a PGN corpus, feeding it the real board history, real clocks, and
real opponent moves. After each bot decision, the board advances with the
*actual* human move (teacher forcing), eliminating self-play distribution shift.

Produces two complementary diagnostics in one pass (reusing the shared
SQLite Stockfish eval cache):
  1. **Paired human-prediction & residual metrics** on identical positions:
     - Exact human-move match rate (overall, by phase, sharpness, eval regime,
       and clock pressure)
     - Paired move-quality diffs: ``bot - human`` on T1 match, ACPL, win-chance
       loss, and blunder rate
     - Paired timing diffs: ``bot - human`` on EMT, instant rate, long-think
       rate, plus ``corr(bot_emt, human_emt)``
  2. **Standard ``cheat_detection`` report + ``outlier_check``** on the bot's
     counterfactual units vs. the human baseline.

Example:
    venv/bin/python -m cheat_detection.offpolicy_replay \\
        --pgn cheat_detection/corpora/bullet_1plus0_2300_plus.pgn \\
        --rating 2500 2800 --tc 60+0 --max-units 40 --workers 4 \\
        --baseline cheat_detection/baselines/bullet_1plus0_2500_2800.json \\
        --dispersion cheat_detection/baselines/dispersion_2500_2800.json \\
        --out-md cheat_detection/runs/offpolicy/report.md
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import multiprocessing as mp
import os
import random
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import chess

from simulation.client_model import SimClient
from simulation.game_runner import BotSpec
from simulation.latency_model import LatencyModel

from .baseline import Baseline
from .config import AnalysisConfig
from .engine_analysis import EngineAnalyzer
from .features import (
    MoveFeatures,
    aggregate_features,
    extract_move_features,
)
from .outlier_check import evaluate as evaluate_outliers
from .pgn_loader import (
    GameRecord,
    MoveRecord,
    check_time_control,
    iter_games,
    parse_tc_seconds,
)
from .pipeline import Unit, _sides_of_interest
from .report import FEATURE_META, build_report

COGNITIVE_FEATURE_KEYS = [
    "calm_mistake_time_excess",
    "partial_corr_time_wcloss",
    "emt_lag1_autocorr",
    "opening_to_mid_emt_ratio",
    "opening_transition_excess",
    "scramble_same_piece_rate",
]


def _infer_prev_squares(
    prev_rm: ReplayMove | None, cur_rm: ReplayMove
) -> tuple[int | None, int | None]:
    """Recover ``(prev_opp_to_sq, prev_own_to_sq)`` from consecutive ReplayMoves."""
    target_bfen = cur_rm.fen_before.split(" ", 1)[0]
    if prev_rm is None:
        if cur_rm.ply == 1:
            b0 = chess.Board()
            for mv in b0.legal_moves:
                b0.push(mv)
                matched = b0.board_fen() == target_bfen
                b0.pop()
                if matched:
                    return mv.to_square, None
        return None, None

    if prev_rm.ply + 2 != cur_rm.ply:
        return None, None

    try:
        own_mv = chess.Move.from_uci(prev_rm.human_uci)
    except ValueError:
        return None, None
    prev_own_sq = own_mv.to_square

    b_after = chess.Board(prev_rm.fen_before)
    if own_mv not in b_after.legal_moves:
        return None, prev_own_sq
    b_after.push(own_mv)
    for opp_mv in b_after.legal_moves:
        b_after.push(opp_mv)
        matched = b_after.board_fen() == target_bfen
        b_after.pop()
        if matched:
            return opp_mv.to_square, prev_own_sq
    return None, prev_own_sq


@dataclass
class ReplayMove:
    ply: int
    move_number: int
    fen_before: str
    mover: bool
    human_uci: str
    human_san: str
    human_emt: float | None
    clock_before: float | None
    bot_uci: str | None          # None if the bot chose to resign
    bot_emt: float
    bot_kind: str


@dataclass
class ReplayUnit:
    game_index: int
    side: bool
    human_player: str
    human_elo: int | None
    opp_elo: int | None
    time_control: str
    initial_time: float
    increment: float
    seed: int
    moves: list[ReplayMove]

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_index": self.game_index,
            "side": self.side,
            "human_player": self.human_player,
            "human_elo": self.human_elo,
            "opp_elo": self.opp_elo,
            "time_control": self.time_control,
            "initial_time": self.initial_time,
            "increment": self.increment,
            "seed": self.seed,
            "moves": [asdict(m) for m in self.moves],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayUnit:
        return cls(
            game_index=int(data["game_index"]),
            side=bool(data["side"]),
            human_player=str(data["human_player"]),
            human_elo=data.get("human_elo"),
            opp_elo=data.get("opp_elo"),
            time_control=str(data.get("time_control", "")),
            initial_time=float(data["initial_time"]),
            increment=float(data.get("increment", 0.0)),
            seed=int(data["seed"]),
            moves=[ReplayMove(**m) for m in data.get("moves", [])],
        )


def save_replays_jsonl(replays: Sequence[ReplayUnit], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r.to_dict()) + "\n" for r in replays)


def load_replays_jsonl(path: str) -> list[ReplayUnit]:
    out: list[ReplayUnit] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(ReplayUnit.from_dict(json.loads(s)))
    return out


def replay_game_side(
    game: GameRecord,
    side: bool,
    client: Any,
    *,
    game_index: int = 0,
    seed: int = 0,
    default_initial_time: float = 60.0,
) -> ReplayUnit:
    """Step ``client`` through one side of a real human game (teacher forcing).

    At every move played by ``side`` in ``game``, asks ``client.decide(...)``
    for the bot's move and think time given the real board history and real
    clocks, then advances the board with the actual human move.

    Ponder/premove state is preserved only when the bot's previous decision
    matched the human's actual move (so it stays on-trajectory); otherwise
    stale ponder/premove entries from the counterfactual branch are cleared.
    """
    initial_time = (
        float(game.base_secs) if game.base_secs is not None else float(default_initial_time)
    )
    increment = float(game.increment or 0)
    client.new_game()

    board = chess.Board()
    fens = [board.fen()]
    last_moves: list[str] = []
    clocks: dict[bool, list[float]] = {
        chess.WHITE: [initial_time],
        chess.BLACK: [initial_time],
    }

    replayed: list[ReplayMove] = []
    prev_bot_matched = True

    for rec in game.moves:
        mover = rec.mover
        move_obj = chess.Move.from_uci(rec.move_uci)
        if move_obj not in board.legal_moves:
            break

        if mover == side:
            if not prev_bot_matched:
                client.ponder_dic = {}
                client.queued_premove = None

            # Use the exact clock the human started thinking with when available.
            if rec.clock_before is not None:
                self_clocks = clocks[side][:-1] + [float(rec.clock_before)]
            else:
                self_clocks = list(clocks[side])

            decision = client.decide(
                board,
                fens,
                last_moves,
                self_clocks=self_clocks,
                opp_clocks=list(clocks[not side]),
            )
            replayed.append(
                ReplayMove(
                    ply=rec.ply,
                    move_number=rec.move_number,
                    fen_before=rec.fen_before,
                    mover=side,
                    human_uci=rec.move_uci,
                    human_san=rec.san,
                    human_emt=rec.emt,
                    clock_before=rec.clock_before,
                    bot_uci=decision.move_uci,
                    bot_emt=float(decision.charged_secs),
                    bot_kind=str(decision.kind),
                )
            )
            prev_bot_matched = decision.move_uci == rec.move_uci

        # Teacher forcing: always advance with the actual human move + clock.
        board.push(move_obj)
        fens.append(board.fen())
        last_moves.append(rec.move_uci)
        if rec.clock_after is not None:
            clocks[mover].append(float(rec.clock_after))
        else:
            clocks[mover].append(clocks[mover][-1])

    human_name = game.white if side == chess.WHITE else game.black
    human_elo = game.white_elo if side == chess.WHITE else game.black_elo
    opp_elo = game.black_elo if side == chess.WHITE else game.white_elo

    return ReplayUnit(
        game_index=game_index,
        side=side,
        human_player=human_name,
        human_elo=human_elo,
        opp_elo=opp_elo,
        time_control=game.time_control,
        initial_time=initial_time,
        increment=increment,
        seed=seed,
        moves=replayed,
    )


def _select_replay_jobs(
    pgn_path: str,
    rating_band: tuple[int, int] | None,
    *,
    initial_time: float,
    strict_tc: bool = True,
    player_filter: set[str] | None = None,
    opponent_band: tuple[int, int] | None = None,
    diff_range: tuple[int | None, int | None] | None = None,
    max_units: int = 30,
    min_moves: int = 10,
    seed: int = 1,
) -> list[tuple[int, GameRecord, bool, int]]:
    """Collect up to ``max_units`` qualifying ``(game_idx, game, side, seed)`` jobs."""
    jobs: list[tuple[int, GameRecord, bool, int]] = []
    for gi, game in enumerate(iter_games(pgn_path)):
        if len(jobs) >= max_units:
            break
        if not check_time_control(game, initial_time, strict=strict_tc):
            continue
        for side, _name, _elo in _sides_of_interest(
            game, player_filter, rating_band, opponent_band, diff_range
        ):
            side_moves = sum(1 for m in game.moves if m.mover == side)
            if side_moves < min_moves:
                continue
            jobs.append((gi, game, side, seed + len(jobs)))
            if len(jobs) >= max_units:
                break
    return jobs


def _replay_worker(task: tuple) -> list[ReplayUnit]:
    """Worker process: instantiate one Engine and replay assigned game sides."""
    _worker_id, jobs, bot_spec, initial_time, resolution_scale = task
    import torch

    torch.set_num_threads(1)

    results: list[ReplayUnit] = []
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        from engine import Engine

        eng = Engine(
            playing_level=bot_spec.difficulty,
            quickness=bot_spec.quickness,
            eval_noise_scale=bot_spec.eval_noise_scale,
            moderate_sharpness_breadth_bonus=bot_spec.moderate_sharpness_breadth_bonus,
            midgame_premove_veto_p=bot_spec.midgame_premove_veto_p,
            opening_breadth_strength_bonus=bot_spec.opening_breadth_strength_bonus,
            midgame_breadth_strength_bonus=bot_spec.midgame_breadth_strength_bonus,
            ambiguity_forced_snap_delta=bot_spec.ambiguity_forced_snap_delta,
            ambiguity_messy_snap_delta=bot_spec.ambiguity_messy_snap_delta,
            opening_book_fast_path=bot_spec.opening_book_fast_path,
            ponder_time_per_position=bot_spec.ponder_time_per_position,
            game_ponder_width_base=bot_spec.game_ponder_width_base,
            target_rating=bot_spec.target_rating,
            reeval_order=bot_spec.reeval_order,
            prob_model=bot_spec.prob_model,
            human_search_mode=bot_spec.human_search_mode,
        )
        try:
            for gi, game, side, unit_seed in jobs:
                rng = random.Random(unit_seed)
                opp_elo = (
                    (game.black_elo if side == chess.WHITE else game.white_elo)
                    or bot_spec.rating
                )
                client = SimClient(
                    eng,
                    side,
                    LatencyModel(rng, bot_spec.mouse_quickness, resolution_scale),
                    rng,
                    bot_spec.quickness,
                    initial_time,
                    rating=bot_spec.rating,
                    opp_rating=opp_elo,
                )
                results.append(
                    replay_game_side(
                        game,
                        side,
                        client,
                        game_index=gi,
                        seed=unit_seed,
                        default_initial_time=initial_time,
                    )
                )
        finally:
            eng.close_engines()
    return results


def run_offpolicy_replay(
    pgn_path: str,
    *,
    rating_band: tuple[int, int] | None = (2500, 2800),
    bot_spec: BotSpec | None = None,
    initial_time: float = 60.0,
    strict_tc: bool = True,
    player_filter: set[str] | None = None,
    opponent_band: tuple[int, int] | None = None,
    diff_range: tuple[int | None, int | None] | None = None,
    max_units: int = 30,
    min_moves: int = 10,
    seed: int = 1,
    workers: int = 1,
    on_log: Callable[[str], None] | None = None,
) -> list[ReplayUnit]:
    """Run teacher-forcing replay over up to ``max_units`` human game sides."""
    from common.constants import RESOLUTION_SCALE

    log = on_log or (lambda _m: None)
    spec = bot_spec or BotSpec()
    jobs = _select_replay_jobs(
        pgn_path,
        rating_band,
        initial_time=initial_time,
        strict_tc=strict_tc,
        player_filter=player_filter,
        opponent_band=opponent_band,
        diff_range=diff_range,
        max_units=max_units,
        min_moves=min_moves,
        seed=seed,
    )
    if not jobs:
        return []

    log(f"Replaying {len(jobs)} human game side(s) with {workers} worker(s)...")
    t0 = time.perf_counter()

    if workers <= 1 or len(jobs) == 1:
        replays = _replay_worker((0, jobs, spec, initial_time, RESOLUTION_SCALE))
    else:
        n_w = min(workers, len(jobs))
        chunks = [jobs[w::n_w] for w in range(n_w)]
        tasks = [
            (w, chunks[w], spec, initial_time, RESOLUTION_SCALE)
            for w in range(n_w)
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_w) as pool:
            parts = pool.map(_replay_worker, tasks)
        replays = [r for part in parts for r in part]
        replays.sort(key=lambda r: r.seed)

    wall = time.perf_counter() - t0
    total_moves = sum(len(r.moves) for r in replays)
    log(f"Replayed {len(replays)} units ({total_moves} moves) in {wall:.1f}s.")
    return replays


# ---------------------------------------------------------------------------
# Paired off-policy evaluation & reporting
# ---------------------------------------------------------------------------


def _eval_bucket(best_cp: int) -> str:
    if best_cp <= -200:
        return "losing (<=-200)"
    if best_cp < 200:
        return "equal (-200..+200)"
    if best_cp < 450:
        return "advantage (+200..+450)"
    return "winning (>=+450)"


def _sharpness_bucket(sharpness: float, ambiguity: int) -> str:
    if sharpness < 0.10:
        return "quiet (<0.10)"
    if sharpness < 0.25:
        return "moderate (0.10..0.25)"
    if ambiguity == 1:
        return "sharp forced (>=0.25, amb=1)"
    return "sharp messy (>=0.25, amb>=2)"


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def _paired_summary(diffs: list[float]) -> dict[str, float | int | None]:
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": None, "se": None, "t": None}
    mean = sum(diffs) / n
    if n < 2:
        return {"n": n, "mean": mean, "se": None, "t": None}
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    t_val = mean / se if se > 0 else None
    return {"n": n, "mean": mean, "se": se, "t": t_val}


def _summarize_bucket(rows: list[dict[str, Any]], cfg: AnalysisConfig) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    exact = sum(1 for r in rows if r["exact_match"]) / n
    h_t1 = sum(1 for r in rows if r["h_t1"]) / n
    b_t1 = sum(1 for r in rows if r["b_t1"]) / n
    h_cpl = sum(r["h_cp_loss"] for r in rows) / n
    b_cpl = sum(r["b_cp_loss"] for r in rows) / n
    h_wcl = sum(r["h_wc_loss"] for r in rows) / n
    b_wcl = sum(r["b_wc_loss"] for r in rows) / n
    h_bl = sum(1 for r in rows if r["h_blunder"]) / n
    b_bl = sum(1 for r in rows if r["b_blunder"]) / n

    emt_rows = [r for r in rows if r["h_emt"] is not None]
    if emt_rows:
        ne = len(emt_rows)
        h_emt = sum(r["h_emt"] for r in emt_rows) / ne
        b_emt = sum(r["b_emt"] for r in emt_rows) / ne
        h_inst = sum(1 for r in emt_rows if r["h_emt"] < cfg.instant_move_secs) / ne
        b_inst = sum(1 for r in emt_rows if r["b_emt"] < cfg.instant_move_secs) / ne
        # Match features.aggregate_features: a long think is strictly greater
        # than the threshold. Using >= here turned every 2.0s human clock into
        # a long think on 1s-quantised PGNs and inflated the human rate 2.5x.
        h_long = sum(1 for r in emt_rows if r["h_emt"] > cfg.long_think_secs) / ne
        b_long = sum(1 for r in emt_rows if r["b_emt"] > cfg.long_think_secs) / ne
        emt_corr = _pearson(
            [r["h_emt"] for r in emt_rows],
            [r["b_emt"] for r in emt_rows],
        )
        delta_emt = _paired_summary([r["b_emt"] - r["h_emt"] for r in emt_rows])
    else:
        h_emt = b_emt = h_inst = b_inst = h_long = b_long = emt_corr = None
        delta_emt = _paired_summary([])

    return {
        "n": n,
        "exact_match_rate": exact,
        "human_t1": h_t1,
        "bot_t1": b_t1,
        "delta_t1": _paired_summary([float(r["b_t1"]) - float(r["h_t1"]) for r in rows]),
        "human_acpl": h_cpl,
        "bot_acpl": b_cpl,
        "delta_cp_loss": _paired_summary([r["b_cp_loss"] - r["h_cp_loss"] for r in rows]),
        "human_wc_loss": h_wcl,
        "bot_wc_loss": b_wcl,
        "delta_wc_loss": _paired_summary([r["b_wc_loss"] - r["h_wc_loss"] for r in rows]),
        "human_blunder": h_bl,
        "bot_blunder": b_bl,
        "delta_blunder": _paired_summary(
            [float(r["b_blunder"]) - float(r["h_blunder"]) for r in rows]
        ),
        "human_emt": h_emt,
        "bot_emt": b_emt,
        "delta_emt": delta_emt,
        "human_instant_rate": h_inst,
        "bot_instant_rate": b_inst,
        "human_long_think_rate": h_long,
        "bot_long_think_rate": b_long,
        "emt_corr": emt_corr,
    }


def summarize_mate_conversion_rows(
    rows: Sequence[dict[str, Any]],
    cfg: AnalysisConfig,
    *,
    source: str = "off_policy_replay",
) -> dict[str, Any]:
    """Summarize mating-conversion accuracy from paired move rows.

    A forced-mate opportunity is a position whose best move score is a mate
    score (|cp| >= mate_cp - 50). Conversion means the side actually played a
    mating score. "Walked into mate" means the best move was not already a
    mate loss but the played move allowed one.
    """
    mate_thr = cfg.mate_cp - 50
    mate_rows = [r for r in rows if int(r.get("best_cp") or 0) >= mate_thr]
    opps = len(mate_rows)
    h_conv = sum(1 for r in mate_rows if r.get("h_played_is_mate"))
    b_conv = sum(1 for r in mate_rows if r.get("b_played_is_mate"))
    h_walk = sum(1 for r in rows if r.get("h_walked_into_mate"))
    b_walk = sum(1 for r in rows if r.get("b_walked_into_mate"))
    n_rows = len(rows)
    min_opps = max(1, int(cfg.min_aggregate_mate_opportunities))
    enough = opps >= min_opps
    return {
        "source": source,
        "status": "ok" if enough else "insufficient",
        "opportunities": opps,
        "min_opportunities": min_opps,
        "moves_analyzed": n_rows,
        "bot_converted": b_conv,
        "human_converted": h_conv,
        "bot_conversion_rate": (b_conv / opps) if enough else None,
        "human_conversion_rate": (h_conv / opps) if enough else None,
        "bot_miss_rate": (1.0 - b_conv / opps) if enough else None,
        "human_miss_rate": (1.0 - h_conv / opps) if enough else None,
        "bot_walked_into_mate": b_walk,
        "human_walked_into_mate": h_walk,
        "bot_walked_into_mate_rate": (b_walk / n_rows) if n_rows else None,
        "human_walked_into_mate_rate": (h_walk / n_rows) if n_rows else None,
    }


def summarize_mate_from_replays(
    replays: Sequence[ReplayUnit],
    analyzer: EngineAnalyzer,
    cfg: AnalysisConfig,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    mate_thr = cfg.mate_cp - 50
    for unit in replays:
        for m in unit.moves:
            if m.bot_uci is None:
                continue
            pe = analyzer.analyse(m.fen_before)
            if not pe.candidates:
                continue
            best = pe.best_cp()
            h_cp = analyzer.eval_after_move(m.fen_before, m.human_uci)
            b_cp = (
                h_cp
                if m.bot_uci == m.human_uci
                else analyzer.eval_after_move(m.fen_before, m.bot_uci)
            )
            if h_cp is None or b_cp is None:
                continue
            rows.append({
                "best_cp": best,
                "h_played_is_mate": h_cp >= mate_thr,
                "b_played_is_mate": b_cp >= mate_thr,
                "h_walked_into_mate": (best > -mate_thr and h_cp <= -mate_thr),
                "b_walked_into_mate": (best > -mate_thr and b_cp <= -mate_thr),
            })
    return summarize_mate_conversion_rows(rows, cfg)


def _select_mate_replay_jobs(
    pgn_path: str,
    rating_band: tuple[int, int] | None,
    cfg: AnalysisConfig,
    *,
    max_units: int = 20,
    min_moves: int = 10,
    seed: int = 1,
    on_log: Callable[[str], None] | None = None,
) -> list[tuple[int, GameRecord, bool, int]]:
    """Select human game sides that actually contain forced-mate chances."""
    log = on_log or (lambda _m: None)
    mate_thr = cfg.mate_cp - 50
    jobs: list[tuple[int, GameRecord, bool, int]] = []
    with EngineAnalyzer(cfg) as analyzer:
        for gi, game in enumerate(iter_games(pgn_path)):
            if len(jobs) >= max_units:
                break
            for side, _name, _elo in _sides_of_interest(game, None, rating_band):
                if len(jobs) >= max_units:
                    break
                if sum(1 for m in game.moves if m.mover == side) < min_moves:
                    continue
                found = False
                for rec in game.moves:
                    if rec.mover != side:
                        continue
                    pe = analyzer.analyse(rec.fen_before)
                    if pe.candidates and pe.best_cp() >= mate_thr:
                        found = True
                        break
                if found:
                    jobs.append((gi, game, side, seed + len(jobs)))
            if (gi + 1) % 100 == 0:
                analyzer.flush()
                log(f"  mate-fallback scan: {gi + 1} games, {len(jobs)} qualifying sides")
        analyzer.flush()
    return jobs


def run_mate_offpolicy_fallback(
    pgn_path: str,
    cfg: AnalysisConfig,
    *,
    rating_band: tuple[int, int] | None = None,
    bot_spec: BotSpec | None = None,
    max_units: int = 20,
    min_moves: int = 10,
    seed: int = 1,
    workers: int = 1,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Targeted off-policy mating-conversion evaluation.

    Use when an in-game sample (e.g. a self-play sim) has too few forced-mate
    chances to score conversion. Selects human game sides with mate
    opportunities, teacher-forces the bot through them, and reports paired
    bot-vs-human conversion and walked-into-mate rates.
    """
    from common.constants import RESOLUTION_SCALE

    log = on_log or (lambda _m: None)
    spec = bot_spec or BotSpec()
    jobs = _select_mate_replay_jobs(
        pgn_path, rating_band, cfg,
        max_units=max_units, min_moves=min_moves, seed=seed, on_log=log,
    )
    if not jobs:
        return {
            "source": "off_policy_replay",
            "status": "insufficient",
            "opportunities": 0,
            "min_opportunities": max(1, int(cfg.min_aggregate_mate_opportunities)),
            "moves_analyzed": 0,
        }
    log(f"Mate fallback: replaying {len(jobs)} human side(s) containing forced mates...")
    if workers <= 1 or len(jobs) == 1:
        replays = _replay_worker((0, jobs, spec, cfg.initial_time, RESOLUTION_SCALE))
    else:
        n_w = min(workers, len(jobs))
        chunks = [jobs[w::n_w] for w in range(n_w)]
        tasks = [
            (w, chunks[w], spec, cfg.initial_time, RESOLUTION_SCALE)
            for w in range(n_w)
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_w) as pool:
            parts = pool.map(_replay_worker, tasks)
        replays = [r for part in parts for r in part]
    with EngineAnalyzer(cfg) as analyzer:
        return summarize_mate_from_replays(replays, analyzer, cfg)


def evaluate_replays(
    replays: Sequence[ReplayUnit],
    analyzer: EngineAnalyzer,
    cfg: AnalysisConfig,
    *,
    min_moves: int = 10,
    baseline: Baseline | None = None,
    dispersion_path: str | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Score replayed moves via Stockfish cache and compute paired + baseline stats."""
    paired_rows: list[dict[str, Any]] = []
    bot_units: list[Unit] = []
    human_units: list[Unit] = []
    kind_counts: Counter[str] = Counter()
    resign_count = 0
    total_positions = 0

    for ui, unit in enumerate(replays):
        bot_mfeats: list[MoveFeatures] = []
        human_mfeats: list[MoveFeatures] = []
        prev_rm: ReplayMove | None = None

        for m in unit.moves:
            total_positions += 1
            kind_counts[m.bot_kind] += 1
            prev_opp_sq, prev_own_sq = _infer_prev_squares(prev_rm, m)
            prev_rm = m
            if m.bot_uci is None:
                resign_count += 1
                continue

            pe = analyzer.analyse(m.fen_before)
            if not pe.candidates:
                continue

            h_rec = MoveRecord(
                ply=m.ply,
                move_number=m.move_number,
                fen_before=m.fen_before,
                move_uci=m.human_uci,
                san=m.human_san,
                mover=m.mover,
                mover_name=unit.human_player,
                emt=m.human_emt,
                clock_before=m.clock_before,
                clock_after=(
                    max(0.0, m.clock_before - m.human_emt)
                    if m.clock_before is not None and m.human_emt is not None
                    else None
                ),
            )
            b_rec = MoveRecord(
                ply=m.ply,
                move_number=m.move_number,
                fen_before=m.fen_before,
                move_uci=m.bot_uci,
                san=m.bot_uci,
                mover=m.mover,
                mover_name="OffPolicyBot",
                emt=m.bot_emt,
                clock_before=m.clock_before,
                clock_after=(
                    max(0.0, m.clock_before - m.bot_emt)
                    if m.clock_before is not None
                    else None
                ),
                kind=m.bot_kind,
            )

            h_cp = analyzer.eval_after_move(m.fen_before, m.human_uci)
            b_cp = (
                h_cp
                if m.bot_uci == m.human_uci
                else analyzer.eval_after_move(m.fen_before, m.bot_uci)
            )
            h_mf = extract_move_features(
                h_rec,
                pe,
                h_cp,
                cfg,
                prev_opp_to_sq=prev_opp_sq,
                prev_own_to_sq=prev_own_sq,
            )
            b_mf = extract_move_features(
                b_rec,
                pe,
                b_cp,
                cfg,
                prev_opp_to_sq=prev_opp_sq,
                prev_own_to_sq=prev_own_sq,
            )
            if h_mf is None or b_mf is None:
                continue

            human_mfeats.append(h_mf)
            bot_mfeats.append(b_mf)

            best_cp = pe.best_cp()
            clock_bucket = (
                "time_pressure (<10s)"
                if (m.clock_before is not None and m.clock_before < cfg.time_pressure_secs)
                else "normal (>=10s)"
            )
            paired_rows.append({
                "exact_match": m.bot_uci == m.human_uci,
                "phase": h_mf.phase,
                "sharpness_bucket": _sharpness_bucket(h_mf.sharpness, h_mf.ambiguity),
                "eval_bucket": _eval_bucket(best_cp),
                "clock_bucket": clock_bucket,
                "h_t1": h_mf.matched_top1,
                "b_t1": b_mf.matched_top1,
                "h_cp_loss": h_mf.cp_loss,
                "b_cp_loss": b_mf.cp_loss,
                "h_wc_loss": h_mf.wc_loss,
                "b_wc_loss": b_mf.wc_loss,
                "h_blunder": h_mf.is_blunder,
                "b_blunder": b_mf.is_blunder,
                "h_emt": h_mf.emt,
                "b_emt": b_mf.emt,
                "best_cp": best_cp,
                "h_played_is_mate": h_mf.played_is_mate,
                "b_played_is_mate": b_mf.played_is_mate,
                "h_walked_into_mate": h_mf.walked_into_mate,
                "b_walked_into_mate": b_mf.walked_into_mate,
            })

        if len(bot_mfeats) >= min_moves:
            bot_units.append(
                Unit(
                    player="OffPolicyBot",
                    elo=unit.human_elo,
                    n_moves=len(bot_mfeats),
                    features=aggregate_features(bot_mfeats, cfg),
                )
            )
            human_units.append(
                Unit(
                    player=unit.human_player,
                    elo=unit.human_elo,
                    n_moves=len(human_mfeats),
                    features=aggregate_features(human_mfeats, cfg),
                )
            )
        if on_progress is not None:
            analyzer.flush()
            on_progress(ui + 1)

    def _group_by(key: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in paired_rows:
            buckets.setdefault(r[key], []).append(r)
        return {k: _summarize_bucket(v, cfg) for k, v in buckets.items()}

    paired_cognitive: dict[str, dict[str, Any]] = {}
    for key in COGNITIVE_FEATURE_KEYS:
        h_vals = [u.features[key] for u in human_units if u.features.get(key) is not None]
        b_vals = [u.features[key] for u in bot_units if u.features.get(key) is not None]
        diffs = [
            bu.features[key] - hu.features[key]
            for hu, bu in zip(human_units, bot_units)
            if hu.features.get(key) is not None and bu.features.get(key) is not None
        ]
        paired_cognitive[key] = {
            "human_mean": (sum(h_vals) / len(h_vals)) if h_vals else None,
            "human_n": len(h_vals),
            "bot_mean": (sum(b_vals) / len(b_vals)) if b_vals else None,
            "bot_n": len(b_vals),
            "paired_diff": _paired_summary(diffs),
        }

    result: dict[str, Any] = {
        "n_replayed_units": len(replays),
        "n_qualifying_units": len(bot_units),
        "n_positions_total": total_positions,
        "n_positions_paired": len(paired_rows),
        "resign_count": resign_count,
        "kind_counts": dict(kind_counts),
        "mate_conversion": summarize_mate_conversion_rows(paired_rows, cfg),
        "overall": _summarize_bucket(paired_rows, cfg),
        "by_phase": _group_by("phase"),
        "by_sharpness": _group_by("sharpness_bucket"),
        "by_eval": _group_by("eval_bucket"),
        "by_clock": _group_by("clock_bucket"),
        "paired_cognitive": paired_cognitive,
    }

    if baseline is not None and bot_units:
        md_base, report_dict = build_report(bot_units, baseline, cfg)
        result["baseline_report"] = report_dict
        result["baseline_markdown"] = md_base
        if dispersion_path:
            import tempfile

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, encoding="utf-8"
            ) as tmp:
                json.dump(report_dict, tmp)
                tmp_path = tmp.name
            try:
                summary, rows = evaluate_outliers(tmp_path, dispersion_path)
                result["outlier_summary"] = summary
                result["outlier_rows"] = rows
            finally:
                os.unlink(tmp_path)

    return result


def _fmt(v: float | None, fmt: str = ".3f") -> str:
    return "n/a" if v is None else format(v, fmt)


def _fmt_delta(d: dict[str, Any] | None, fmt: str = "+.3f") -> str:
    if not d or d.get("mean") is None:
        return "n/a"
    s = format(d["mean"], fmt)
    if d.get("t") is not None:
        s += f" (t={d['t']:+.1f})"
    return s


def format_offpolicy_markdown(eval_res: dict[str, Any]) -> str:
    """Render the paired off-policy replay report as Markdown."""
    ov = eval_res["overall"]
    lines = [
        "# Off-Policy Replay Diagnostic (Bot vs. Real Human Moves on Identical Positions)",
        "",
        (
            f"- Replayed units: **{eval_res['n_replayed_units']}** "
            f"(qualifying for unit report: **{eval_res['n_qualifying_units']}**)"
        ),
        (
            f"- Paired positions: **{eval_res['n_positions_paired']}** "
            f"(bot resigns on human-continued positions: {eval_res['resign_count']})"
        ),
        f"- Decision kinds: `{eval_res['kind_counts']}`",
        "",
    ]
    mate = eval_res.get("mate_conversion")
    if mate:
        if mate.get("status") == "ok":
            lines.append(
                f"- Mate conversion ({mate['opportunities']} forced-mate positions): "
                f"bot **{mate['bot_converted']}/{mate['opportunities']}** "
                f"({mate['bot_conversion_rate']:.1%}) vs human "
                f"{mate['human_converted']}/{mate['opportunities']} "
                f"({mate['human_conversion_rate']:.1%}); walked into mate "
                f"bot {mate['bot_walked_into_mate']} vs human "
                f"{mate['human_walked_into_mate']}."
            )
        else:
            lines.append(
                f"- Mate conversion: **insufficient** forced-mate chances "
                f"({mate['opportunities']} < {mate['min_opportunities']})."
            )
        lines.append("")
    lines.extend([
        "## Overall Paired Summary",
        "",
        "| Metric | Human | Bot | Paired Diff (Bot - Human) |",
        "|---|---:|---:|---:|",
        f"| Exact human-move match | — | {_fmt(ov.get('exact_match_rate'), '.1%')} | — |",
        f"| Top-1 engine match | {_fmt(ov.get('human_t1'), '.3f')} | {_fmt(ov.get('bot_t1'), '.3f')} | {_fmt_delta(ov.get('delta_t1'), '+.3f')} |",
        f"| ACPL (cp) | {_fmt(ov.get('human_acpl'), '.1f')} | {_fmt(ov.get('bot_acpl'), '.1f')} | {_fmt_delta(ov.get('delta_cp_loss'), '+.1f')} |",
        f"| Mean win-chance loss | {_fmt(ov.get('human_wc_loss'), '.4f')} | {_fmt(ov.get('bot_wc_loss'), '.4f')} | {_fmt_delta(ov.get('delta_wc_loss'), '+.4f')} |",
        f"| Blunder rate | {_fmt(ov.get('human_blunder'), '.3f')} | {_fmt(ov.get('bot_blunder'), '.3f')} | {_fmt_delta(ov.get('delta_blunder'), '+.3f')} |",
        f"| Mean EMT (s) | {_fmt(ov.get('human_emt'), '.2f')} | {_fmt(ov.get('bot_emt'), '.2f')} | {_fmt_delta(ov.get('delta_emt'), '+.2f')} |",
        f"| Instant-move rate | {_fmt(ov.get('human_instant_rate'), '.3f')} | {_fmt(ov.get('bot_instant_rate'), '.3f')} | — |",
        f"| Long-think rate | {_fmt(ov.get('human_long_think_rate'), '.3f')} | {_fmt(ov.get('bot_long_think_rate'), '.3f')} | — |",
        f"| Paired `corr(bot_emt, human_emt)` | — | {_fmt(ov.get('emt_corr'), '+.3f')} | — |",
        "",
    ])

    def _add_slice_table(title: str, mapping: dict[str, dict[str, Any]], order: list[str] | None = None) -> None:
        lines.extend([
            f"## {title}",
            "",
            "| Slice | n | Exact match | H T1 | B T1 | ΔACPL | H EMT | B EMT | EMT corr |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        keys = order if order else sorted(mapping.keys())
        for k in keys:
            s = mapping.get(k)
            if not s or not s.get("n"):
                continue
            lines.append(
                f"| {k} | {s['n']} | {_fmt(s.get('exact_match_rate'), '.1%')} "
                f"| {_fmt(s.get('human_t1'), '.3f')} | {_fmt(s.get('bot_t1'), '.3f')} "
                f"| {_fmt_delta(s.get('delta_cp_loss'), '+.1f')} "
                f"| {_fmt(s.get('human_emt'), '.2f')} | {_fmt(s.get('bot_emt'), '.2f')} "
                f"| {_fmt(s.get('emt_corr'), '+.2f')} |"
            )
        lines.append("")

    _add_slice_table("By Phase", eval_res["by_phase"], ["opening", "middlegame", "endgame"])
    _add_slice_table(
        "By Eval Regime",
        eval_res["by_eval"],
        ["losing (<=-200)", "equal (-200..+200)", "advantage (+200..+450)", "winning (>=+450)"],
    )
    _add_slice_table(
        "By Sharpness",
        eval_res["by_sharpness"],
        ["quiet (<0.10)", "moderate (0.10..0.25)", "sharp forced (>=0.25, amb=1)", "sharp messy (>=0.25, amb>=2)"],
    )
    _add_slice_table(
        "By Clock",
        eval_res["by_clock"],
        ["normal (>=10s)", "time_pressure (<10s)"],
    )

    if eval_res.get("paired_cognitive"):
        lines.extend([
            "## Paired Cognitive & Sequential Timing Priors (Unit-Level)",
            "",
            "| Feature | Human (n) | Bot (n) | Paired Diff (Bot - Human) |",
            "|---|---:|---:|---:|",
        ])
        for key in COGNITIVE_FEATURE_KEYS:
            row = eval_res["paired_cognitive"].get(key)
            if not row:
                continue
            label = FEATURE_META.get(key, (key, ""))[0]
            hm = _fmt(row.get("human_mean"), ".3f")
            bm = _fmt(row.get("bot_mean"), ".3f")
            lines.append(
                f"| {label} (`{key}`) | {hm} ({row.get('human_n', 0)}) "
                f"| {bm} ({row.get('bot_n', 0)}) "
                f"| {_fmt_delta(row.get('paired_diff'), '+.3f')} |"
            )
        lines.append("")

    if "outlier_summary" in eval_res:
        os_s = eval_res["outlier_summary"]
        lines.extend([
            "## Baseline Outlier Check (Counterfactual Bot Units)",
            "",
            (
                f"- `z-flags={os_s['z_flags']}`  `player-outlier={os_s['player_outliers']}`  "
                f"`persistent-bf={os_s['persistent_bf']}`  "
                f"`mean|player_z|={os_s['mean_abs_player_z']:.3f}` (innocent expectation ~0.80)"
            ),
            "",
        ])
        flagged = [
            r for r in sorted(eval_res["outlier_rows"], key=lambda r: -abs(r.get("player_z", 0)))
            if r.get("OUT") or r.get("PBF") or r.get("Z")
        ]
        if flagged:
            lines.append("| Flags | Feature | player_z | Bot |")
            lines.append("|---|---|---:|---:|")
            for r in flagged:
                marks = ("Z" if r.get("Z") else " ") + \
                        ("O" if r.get("OUT") else " ") + \
                        ("V" if r.get("PBF") else " ")
                pz = r.get("player_z")
                pz_s = f"{pz:+.2f}" if pz is not None else "n/a"
                lines.append(f"| `{marks}` | `{r['key']}` | {pz_s} | {r['bot']:.4g} |")
            lines.append("")

    return "\n".join(lines)


def add_replay_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pgn", help="human-vs-human corpus PGN to replay")
    p.add_argument("--from-jsonl", help="load previously saved replays JSONL (skip bot run)")
    p.add_argument("--out-jsonl", help="save raw replays JSONL for fast re-analysis")
    p.add_argument("--rating", type=int, nargs=2, metavar=("MIN", "MAX"),
                   help="human mover Elo band to replay (e.g. 2500 2800)")
    p.add_argument("--player", nargs="+", help="optional specific human player(s) to replay")
    p.add_argument("--tc", default="60+0", help="time control (default 60+0)")
    p.add_argument("--allow-tc-mismatch", action="store_true")
    p.add_argument("--max-units", type=int, default=30,
                   help="number of human game sides to replay (default 30)")
    p.add_argument("--min-moves", type=int, default=10,
                   help="minimum moves for a side to qualify (default 10)")
    p.add_argument("--seed", type=int, default=1, help="base RNG seed")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel replay workers (each loads one Engine)")
    p.add_argument("--bot-rating", type=int, default=2550, help="bot nominal rating")
    p.add_argument("--difficulty", type=int, help="override engine playing_level")
    p.add_argument("--quickness", type=float, help="override engine quickness")
    p.add_argument("--target-rating", type=int, help="override engine target_rating dial")
    p.add_argument("--prob-model", default=None,
                   help="move-probability model: 'legacy' (default) or a "
                        "policy checkpoint name in models/model_weights/")
    p.add_argument("--baseline", help="optional baseline JSON for standard humanness report")
    p.add_argument("--dispersion", help="optional dispersion JSON for outlier_check")
    p.add_argument("--depth", type=int, help="Stockfish analysis depth (default 10)")
    p.add_argument("--threads", type=int, help="Stockfish threads")
    p.add_argument("--out-md", help="write markdown report here")
    p.add_argument("--out-json", help="write JSON report here")


def run_from_args(args: argparse.Namespace) -> int:
    cfg = AnalysisConfig()
    cfg.initial_time = parse_tc_seconds(args.tc)
    if getattr(args, "allow_tc_mismatch", False):
        cfg.strict_tc = False
    if getattr(args, "depth", None) is not None:
        cfg.depth = args.depth
    if getattr(args, "threads", None) is not None:
        cfg.threads = args.threads

    if args.from_jsonl:
        replays = load_replays_jsonl(args.from_jsonl)
        print(f"Loaded {len(replays)} replayed units from {args.from_jsonl}")
    else:
        if not args.pgn:
            print("ERROR: provide --pgn or --from-jsonl.", file=sys.stderr)
            return 1
        bot_spec = BotSpec(
            rating=args.bot_rating,
            difficulty=args.difficulty,
            quickness=args.quickness,
            target_rating=args.target_rating,
            prob_model=args.prob_model,
        )
        rating_band = tuple(args.rating) if args.rating else None
        players = {p.lower() for p in args.player} if args.player else None
        replays = run_offpolicy_replay(
            args.pgn,
            rating_band=rating_band,
            bot_spec=bot_spec,
            initial_time=cfg.initial_time,
            strict_tc=cfg.strict_tc,
            player_filter=players,
            max_units=args.max_units,
            min_moves=args.min_moves,
            seed=args.seed,
            workers=args.workers,
            on_log=print,
        )
        if args.out_jsonl:
            save_replays_jsonl(replays, args.out_jsonl)
            print(f"Saved raw replays -> {args.out_jsonl}")

    if not replays:
        print("No qualifying human game sides found to replay.", file=sys.stderr)
        return 1

    baseline = Baseline.from_json(args.baseline) if args.baseline else None
    with EngineAnalyzer(cfg) as analyzer:
        eval_res = evaluate_replays(
            replays,
            analyzer,
            cfg,
            min_moves=args.min_moves,
            baseline=baseline,
            dispersion_path=args.dispersion,
            on_progress=lambda n: print(f"  evaluated {n}/{len(replays)} units...", flush=True),
        )

    md = format_offpolicy_markdown(eval_res)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"Wrote markdown report -> {args.out_md}")
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        to_save = {k: v for k, v in eval_res.items() if k != "baseline_markdown"}
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(to_save, fh, indent=2)
        print(f"Wrote JSON report -> {args.out_json}")
    if not args.out_md and not args.out_json:
        print(md)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="cheat_detection.offpolicy_replay",
        description="Off-policy teacher-forcing replay of the bot on real human games.",
    )
    add_replay_args(p)
    return run_from_args(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
