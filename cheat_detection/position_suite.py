"""Curated position Monte Carlo regression suite.

Evaluates the bot's move-choice and timing distributions over a fixed set of
tagged real positions (winning conversion traps, hanging pieces under time
pressure, sharp forced tactics, quiet equal middlegames, flag scrambles) by
running ``K`` independent seeded draws per position.

Designed as a fast (~10-30s) regression check before running full 50-game
simulations, and supports auto-building stratified suites directly from any
human corpus PGN (``--build-from-pgn``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import chess

from simulation.client_model import SimClient
from simulation.game_runner import BotSpec
from simulation.latency_model import LatencyModel

from .config import AnalysisConfig
from .engine_analysis import EngineAnalyzer
from .features import extract_move_features
from .pgn_loader import check_time_control, iter_games, parse_tc_seconds

DEFAULT_SUITE_PATH = os.path.join(
    os.path.dirname(__file__), "suites", "default_bullet_60plus0.json"
)


@dataclass
class SuitePosition:
    id: str
    tag: str
    fen: str
    self_clock: float = 35.0
    opp_clock: float = 35.0
    initial_time: float = 60.0
    expected_moves: list[str] = field(default_factory=list)
    avoid_moves: list[str] = field(default_factory=list)
    human_move: str | None = None
    note: str = ""
    max_avoid_rate: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuitePosition:
        valid = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in valid})


def load_suite(path: str) -> list[SuitePosition]:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    items = raw["positions"] if isinstance(raw, dict) else raw
    return [SuitePosition.from_dict(item) for item in items]


def save_suite(positions: Sequence[SuitePosition], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {"positions": [p.to_dict() for p in positions]}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _shannon_entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            ent -= p * math.log2(p)
    return ent


def sample_position_draws(
    pos: SuitePosition,
    client_factory: Callable[[bool, random.Random, float], Any],
    *,
    draws: int = 10,
    seed: int = 1,
) -> dict[str, Any]:
    """Run ``draws`` independent seeded decisions on one ``SuitePosition``."""
    board = chess.Board(pos.fen)
    side = board.turn
    fens = [board.fen()]
    last_moves: list[str] = []

    move_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    emts: list[float] = []

    for i in range(draws):
        rng = random.Random(seed + i)
        client = client_factory(side, rng, pos.initial_time)
        client.new_game()
        decision = client.decide(
            board.copy(),
            fens,
            last_moves,
            self_clocks=[pos.initial_time, pos.self_clock],
            opp_clocks=[pos.initial_time, pos.opp_clock],
        )
        uci = decision.move_uci or "RESIGN"
        move_counts[uci] += 1
        kind_counts[str(decision.kind)] += 1
        emts.append(float(decision.charged_secs))

    n = max(draws, 1)
    expected_set = set(pos.expected_moves)
    avoid_set = set(pos.avoid_moves)

    expected_rate = (
        sum(c for u, c in move_counts.items() if u in expected_set) / n
        if expected_set
        else None
    )
    avoid_rate = (
        sum(c for u, c in move_counts.items() if u in avoid_set) / n
        if avoid_set
        else None
    )
    human_match_rate = (
        move_counts.get(pos.human_move, 0) / n if pos.human_move else None
    )
    regression = bool(avoid_rate is not None and avoid_rate > pos.max_avoid_rate)

    top_moves = [
        {"uci": u, "count": c, "rate": c / n}
        for u, c in move_counts.most_common(5)
    ]

    return {
        "id": pos.id,
        "tag": pos.tag,
        "fen": pos.fen,
        "self_clock": pos.self_clock,
        "draws": draws,
        "top_moves": top_moves,
        "entropy_bits": _shannon_entropy(move_counts),
        "expected_rate": expected_rate,
        "avoid_rate": avoid_rate,
        "max_avoid_rate": pos.max_avoid_rate,
        "human_match_rate": human_match_rate,
        "regression": regression,
        "mean_emt": sum(emts) / n,
        "std_emt": statistics.stdev(emts) if len(emts) >= 2 else 0.0,
        "kind_counts": dict(kind_counts),
        "note": pos.note,
    }


def run_position_suite(
    positions: Sequence[SuitePosition],
    *,
    bot_spec: BotSpec | None = None,
    draws: int = 10,
    seed: int = 1,
    on_log: Callable[[str], None] | None = None,
    _client_factory: Callable[[bool, random.Random, float], Any] | None = None,
) -> dict[str, Any]:
    """Run Monte Carlo draws over all positions in a suite."""
    from common.constants import RESOLUTION_SCALE

    log = on_log or (lambda _m: None)
    spec = bot_spec or BotSpec()
    t0 = time.perf_counter()

    results: list[dict[str, Any]] = []
    if _client_factory is not None:
        for idx, pos in enumerate(positions):
            results.append(
                sample_position_draws(
                    pos, _client_factory, draws=draws, seed=seed + idx * 1000
                )
            )
    else:
        import torch

        torch.set_num_threads(1)
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            from engine import Engine

            eng = Engine(
                playing_level=spec.difficulty,
                quickness=spec.quickness,
                eval_noise_scale=spec.eval_noise_scale,
                moderate_sharpness_breadth_bonus=spec.moderate_sharpness_breadth_bonus,
                midgame_premove_veto_p=spec.midgame_premove_veto_p,
                opening_breadth_strength_bonus=spec.opening_breadth_strength_bonus,
                midgame_breadth_strength_bonus=spec.midgame_breadth_strength_bonus,
                ambiguity_forced_snap_delta=spec.ambiguity_forced_snap_delta,
                ambiguity_messy_snap_delta=spec.ambiguity_messy_snap_delta,
                opening_book_fast_path=spec.opening_book_fast_path,
                ponder_time_per_position=spec.ponder_time_per_position,
                game_ponder_width_base=spec.game_ponder_width_base,
                target_rating=spec.target_rating,
                reeval_order=spec.reeval_order,
                prob_model=spec.prob_model,
                human_search_mode=spec.human_search_mode,
            )
            try:
                def _factory(side: bool, rng: random.Random, init_t: float) -> SimClient:
                    return SimClient(
                        eng,
                        side,
                        LatencyModel(rng, spec.mouse_quickness, RESOLUTION_SCALE),
                        rng,
                        spec.quickness,
                        init_t,
                        rating=spec.rating,
                        opp_rating=spec.rating,
                    )

                for idx, pos in enumerate(positions):
                    res = sample_position_draws(
                        pos, _factory, draws=draws, seed=seed + idx * 1000
                    )
                    results.append(res)
                    top = res["top_moves"][0] if res["top_moves"] else {"uci": "?", "rate": 0.0}
                    log(
                        f"  [{idx + 1}/{len(positions)}] {pos.id} ({pos.tag}): "
                        f"top={top['uci']} ({top['rate']:.0%}), "
                        f"emt={res['mean_emt']:.2f}s"
                    )
            finally:
                eng.close_engines()

    wall = time.perf_counter() - t0

    by_tag: dict[str, dict[str, Any]] = {}
    for r in results:
        t = r["tag"]
        b = by_tag.setdefault(t, {"positions": [], "regressions": 0})
        b["positions"].append(r)
        if r["regression"]:
            b["regressions"] += 1

    tag_summary: dict[str, dict[str, Any]] = {}
    for t, b in by_tag.items():
        ps = b["positions"]
        exp_vals = [p["expected_rate"] for p in ps if p["expected_rate"] is not None]
        av_vals = [p["avoid_rate"] for p in ps if p["avoid_rate"] is not None]
        hm_vals = [p["human_match_rate"] for p in ps if p["human_match_rate"] is not None]
        tag_summary[t] = {
            "n_positions": len(ps),
            "regressions": b["regressions"],
            "mean_expected_rate": sum(exp_vals) / len(exp_vals) if exp_vals else None,
            "mean_avoid_rate": sum(av_vals) / len(av_vals) if av_vals else None,
            "mean_human_match": sum(hm_vals) / len(hm_vals) if hm_vals else None,
            "mean_entropy_bits": sum(p["entropy_bits"] for p in ps) / len(ps),
            "mean_emt": sum(p["mean_emt"] for p in ps) / len(ps),
        }

    return {
        "n_positions": len(results),
        "draws_per_position": draws,
        "n_regressions": sum(1 for r in results if r["regression"]),
        "wall_secs": round(wall, 1),
        "by_tag": tag_summary,
        "positions": results,
    }


def build_suite_from_corpus(
    pgn_path: str,
    *,
    rating_band: tuple[int, int] = (2500, 2800),
    initial_time: float = 60.0,
    per_tag: int = 5,
    max_games: int = 80,
    seed: int = 1,
) -> list[SuitePosition]:
    """Auto-build a stratified position suite from a human corpus PGN.

    Uses the Stockfish eval cache to classify real human positions into:
    ``winning_conversion``, ``sharp_forced``, ``quiet_equal``, ``time_pressure``.
    """
    cfg = AnalysisConfig()
    cfg.initial_time = initial_time
    buckets: dict[str, list[SuitePosition]] = {
        "winning_conversion": [],
        "sharp_forced": [],
        "quiet_equal": [],
        "time_pressure": [],
    }
    rng = random.Random(seed)
    seen_fens: set[str] = set()

    with EngineAnalyzer(cfg) as analyzer:
        for gi, game in enumerate(iter_games(pgn_path, max_games=max_games)):
            if all(len(v) >= per_tag for v in buckets.values()):
                break
            if not check_time_control(game, initial_time, strict=False):
                continue
            r_lo, r_hi = rating_band
            if not (
                game.white_elo and r_lo <= game.white_elo <= r_hi
                and game.black_elo and r_lo <= game.black_elo <= r_hi
            ):
                continue

            moves = list(game.moves)
            rng.shuffle(moves)
            for rec in moves:
                if rec.ply < 14 or rec.clock_before is None:
                    continue
                if rec.fen_before in seen_fens:
                    continue
                pe = analyzer.analyse(rec.fen_before)
                if not pe.candidates:
                    continue
                played_cp = analyzer.eval_after_move(rec.fen_before, rec.move_uci)
                mf = extract_move_features(rec, pe, played_cp, cfg)
                if mf is None:
                    continue

                best_cp = pe.best_cp()
                tag: str | None = None
                if rec.clock_before < cfg.time_pressure_secs:
                    tag = "time_pressure"
                elif best_cp >= 450:
                    tag = "winning_conversion"
                elif mf.sharpness >= 0.25 and mf.ambiguity == 1:
                    tag = "sharp_forced"
                elif mf.sharpness < 0.10 and -150 <= best_cp <= 150:
                    tag = "quiet_equal"

                if tag is None or len(buckets[tag]) >= per_tag:
                    continue

                seen_fens.add(rec.fen_before)
                buckets[tag].append(
                    SuitePosition(
                        id=f"{tag}_g{gi}_p{rec.ply}",
                        tag=tag,
                        fen=rec.fen_before,
                        self_clock=round(float(rec.clock_before), 1),
                        opp_clock=round(float(rec.clock_before), 1),
                        initial_time=initial_time,
                        expected_moves=[pe.candidates[0].move_uci],
                        human_move=rec.move_uci,
                        note=f"Corpus g{gi} ply {rec.ply} (best_cp={best_cp}, sharp={mf.sharpness:.2f})",
                    )
                )

    out: list[SuitePosition] = []
    for tag in ("winning_conversion", "sharp_forced", "quiet_equal", "time_pressure"):
        out.extend(buckets[tag])
    return out


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def format_suite_markdown(res: dict[str, Any]) -> str:
    lines = [
        "# Position Monte Carlo Regression Suite",
        "",
        (
            f"- Positions: **{res['n_positions']}** × **{res['draws_per_position']}** draws "
            f"({res['wall_secs']}s wall)"
        ),
        f"- Regressions (avoid_rate > threshold): **{res['n_regressions']}**",
        "",
        "## Summary by Tag",
        "",
        "| Tag | n | Regressions | Expected | Avoid | Human match | Entropy (bits) | Mean EMT |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, s in sorted(res["by_tag"].items()):
        lines.append(
            f"| {tag} | {s['n_positions']} | {s['regressions']} "
            f"| {_fmt_pct(s['mean_expected_rate'])} | {_fmt_pct(s['mean_avoid_rate'])} "
            f"| {_fmt_pct(s['mean_human_match'])} | {s['mean_entropy_bits']:.2f} "
            f"| {s['mean_emt']:.2f}s |"
        )
    lines.extend([
        "",
        "## Per-Position Breakdown",
        "",
        "| ID | Tag | Clock | Top moves | Expected | Avoid | Human | EMT | Status |",
        "|---|---|---:|---|---:|---:|---:|---:|---|",
    ])
    for r in res["positions"]:
        top_str = ", ".join(f"{m['uci']} {m['rate']:.0%}" for m in r["top_moves"][:3])
        status = "REGRESSION" if r["regression"] else "ok"
        lines.append(
            f"| `{r['id']}` | {r['tag']} | {r['self_clock']:.0f}s | {top_str} "
            f"| {_fmt_pct(r['expected_rate'])} | {_fmt_pct(r['avoid_rate'])} "
            f"| {_fmt_pct(r['human_match_rate'])} | {r['mean_emt']:.2f}s | {status} |"
        )
    lines.append("")
    return "\n".join(lines)


def add_suite_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--suite", default=DEFAULT_SUITE_PATH,
                   help="path to suite JSON (default: default_bullet_60plus0.json)")
    p.add_argument("--build-from-pgn",
                   help="auto-build a stratified suite JSON from a corpus PGN and save to --suite")
    p.add_argument("--rating", type=int, nargs=2, default=[2500, 2800],
                   metavar=("MIN", "MAX"), help="Elo band for --build-from-pgn")
    p.add_argument("--per-tag", type=int, default=5,
                   help="positions per tag for --build-from-pgn (default 5)")
    p.add_argument("--tc", default="60+0", help="time control (default 60+0)")
    p.add_argument("--draws", type=int, default=10,
                   help="Monte Carlo draws per position (default 10)")
    p.add_argument("--seed", type=int, default=1, help="base RNG seed")
    p.add_argument("--bot-rating", type=int, default=2550)
    p.add_argument("--difficulty", type=int)
    p.add_argument("--quickness", type=float)
    p.add_argument("--target-rating", type=int)
    p.add_argument("--prob-model", default=None,
                   help="move-probability model: 'legacy' (default) or a "
                        "policy checkpoint name in models/model_weights/")
    p.add_argument("--out-md", help="write markdown report here")
    p.add_argument("--out-json", help="write JSON report here")


def run_suite_from_args(args: argparse.Namespace) -> int:
    initial_time = parse_tc_seconds(args.tc)
    if args.build_from_pgn:
        positions = build_suite_from_corpus(
            args.build_from_pgn,
            rating_band=(args.rating[0], args.rating[1]),
            initial_time=initial_time,
            per_tag=args.per_tag,
            seed=args.seed,
        )
        save_suite(positions, args.suite)
        print(f"Built suite with {len(positions)} positions -> {args.suite}")
        if not args.out_md and not args.out_json and args.draws <= 0:
            return 0
    else:
        positions = load_suite(args.suite)

    if not positions:
        print("Suite contains no positions.", file=sys.stderr)
        return 1

    spec = BotSpec(
        rating=args.bot_rating,
        difficulty=args.difficulty,
        quickness=args.quickness,
        target_rating=args.target_rating,
        prob_model=args.prob_model,
    )
    print(f"Running {len(positions)} suite positions × {args.draws} draws...")
    res = run_position_suite(
        positions, bot_spec=spec, draws=args.draws, seed=args.seed, on_log=print
    )
    md = format_suite_markdown(res)

    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"Wrote markdown report -> {args.out_md}")
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"Wrote JSON report -> {args.out_json}")
    if not args.out_md and not args.out_json:
        print(md)
    return 1 if res["n_regressions"] > 0 else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="cheat_detection.position_suite",
        description="Curated position Monte Carlo regression suite.",
    )
    add_suite_args(p)
    return run_suite_from_args(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
