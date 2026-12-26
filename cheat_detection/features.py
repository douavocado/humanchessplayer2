"""Per-move and aggregate feature extraction.

Per-move features are ported from Irwin's ``AnalysedMove`` conventions
(move rank, ambiguity, winning-chances loss). Aggregate features follow
Kaladin's spirit: distributions and correlations over a player's whole
history (T1/T2/T3 match rates, ACPL by phase, move-time-vs-difficulty
correlation, timing variance).

Everything here is descriptive: the output is a set of interpretable numbers
per player, ready to be compared against a human baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chess
import numpy as np

from .config import AnalysisConfig
from .engine_analysis import PositionEval
from .pgn_loader import MoveRecord

_POLICY_MODEL = None
_POLICY_MODEL_FAILED = False


def get_policy_model():
    """Lazily load the human policy net used for position-complexity timing."""
    global _POLICY_MODEL, _POLICY_MODEL_FAILED
    if _POLICY_MODEL is not None:
        return _POLICY_MODEL
    if _POLICY_MODEL_FAILED:
        return None
    try:
        import torch
        torch.set_num_threads(1)
        from models.infer import PolicyModel

        weights = Path(__file__).resolve().parent.parent / "models" / "model_weights" / "policy_m11_full.pt"
        _POLICY_MODEL = PolicyModel(str(weights), device="cpu")
        return _POLICY_MODEL
    except Exception:  # noqa: BLE001
        _POLICY_MODEL_FAILED = True
        return None


def policy_entropy_ratio(board: chess.Board, policy_model) -> float | None:
    """Normalized human-policy entropy (0 = forced move, 1 = uniform legal choices)."""
    if policy_model is None:
        return None
    try:
        probs = policy_model(board)
        ps = [float(v) for v in probs.values() if v is not None and float(v) > 0.0]
        if not ps:
            return None
        ent = -sum(p * math.log(p) for p in ps)
        n_legal = max(board.legal_moves.count(), 2)
        return float(ent / math.log(n_legal))
    except Exception:  # noqa: BLE001
        return None


def winning_chances(cp: int) -> float:
    """Map centipawns (mover's perspective) to a win probability in [0, 1].

    Uses the logistic form Lichess/Irwin use for evaluation-to-win-chance.
    """
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


# --- non-pawn material for phase detection ---
_NPM = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def _non_pawn_material(board: chess.Board) -> int:
    total = 0
    for piece_type, val in _NPM.items():
        total += val * len(board.pieces(piece_type, chess.WHITE))
        total += val * len(board.pieces(piece_type, chess.BLACK))
    return total


def _phase(board: chess.Board, ply: int, cfg: AnalysisConfig) -> str:
    if ply < cfg.opening_plies:
        return "opening"
    if _non_pawn_material(board) <= cfg.endgame_npm:
        return "endgame"
    return "middlegame"


@dataclass
class MoveFeatures:
    ply: int
    phase: str
    rank: Optional[int]         # rank of played move among candidates (1-based), None if beyond top-k
    within_topk: bool
    matched_top1: bool
    matched_top2: bool
    matched_top3: bool
    cp_loss: float              # centipawn loss vs best (>= 0)
    wc_loss: float              # winning-chance loss vs best, in [0, 1]
    ambiguity: int              # number of candidate moves ~as good as the best
    sharpness: float            # win-prob spread across candidates (position criticality)
    n_legal: int
    is_blunder: bool
    emt: Optional[float]
    clock_before: Optional[float]
    kind: Optional[str] = None  # engine/premove/ponder_hit/... -- see MoveRecord.kind
    recapture_available: bool = False
    same_piece_as_prev: bool | None = None
    best_cp: int = 0
    is_recapture: bool = False
    is_quiet: bool = True
    best_gap_wc: float = 0.0
    policy_entropy_ratio: float | None = None
    # Mate-score flags. A mate score is mapped to |cp| >= mate_cp - 50 by
    # engine_analysis._score_to_cp; aggregate_features keeps a separate
    # non-mate ACPL and mating-conversion summary so missed mates cannot
    # inflate ordinary accuracy metrics.
    best_is_mate: bool = False
    played_is_mate: bool = False
    walked_into_mate: bool = False
    touches_mate: bool = False


def extract_move_features(
    rec: MoveRecord,
    pe: PositionEval,
    played_cp: int | None,
    cfg: AnalysisConfig,
    *,
    prev_opp_to_sq: int | None = None,
    prev_own_to_sq: int | None = None,
    policy_model=None,
) -> MoveFeatures | None:
    if not pe.candidates:
        return None
    board = chess.Board(rec.fen_before)

    best_cp = pe.best_cp()
    best_wc = winning_chances(best_cp)

    rank = pe.rank_of(rec.move_uci)
    within = rank is not None

    if played_cp is None:
        return None
    played_wc = winning_chances(played_cp)

    cp_loss = max(0.0, best_cp - played_cp)
    wc_loss = max(0.0, best_wc - played_wc)
    mate_threshold = cfg.mate_cp - 50
    best_is_mate = best_cp >= mate_threshold
    played_is_mate = played_cp >= mate_threshold
    walked_into_mate = (
        best_cp > -mate_threshold and played_cp <= -mate_threshold
    )
    touches_mate = (
        best_cp >= mate_threshold
        or best_cp <= -mate_threshold
        or played_cp >= mate_threshold
        or played_cp <= -mate_threshold
    )

    # Ambiguity: candidates within the win-prob window of the best move.
    ambiguity = sum(
        1 for c in pe.candidates
        if best_wc - winning_chances(c.cp) <= cfg.ambiguity_wc_window
    )
    # Sharpness: how much win-prob separates the best from the worst *considered*
    # candidate. High when a position has both great and bad plausible moves.
    worst_wc = min(winning_chances(c.cp) for c in pe.candidates)
    sharpness = best_wc - worst_wc
    best_gap_wc = (
        max(0.0, best_wc - winning_chances(pe.candidates[1].cp))
        if len(pe.candidates) >= 2
        else 0.0
    )

    recapture_available = (
        any(
            m.to_square == prev_opp_to_sq and board.is_capture(m)
            for m in board.legal_moves
        )
        if prev_opp_to_sq is not None
        else False
    )

    same_piece_as_prev: bool | None = None
    is_recapture = False
    is_quiet = True
    try:
        played_move = chess.Move.from_uci(rec.move_uci)
        if prev_own_to_sq is not None:
            same_piece_as_prev = played_move.from_square == prev_own_to_sq
        is_cap = board.is_capture(played_move)
        is_recapture = bool(
            prev_opp_to_sq is not None
            and played_move.to_square == prev_opp_to_sq
            and is_cap
        )
        is_quiet = not is_cap and not board.gives_check(played_move)
    except ValueError:
        same_piece_as_prev = None

    return MoveFeatures(
        ply=rec.ply,
        phase=_phase(board, rec.ply, cfg),
        rank=rank,
        within_topk=within,
        matched_top1=(rank == 1),
        matched_top2=(rank is not None and rank <= 2),
        matched_top3=(rank is not None and rank <= 3),
        cp_loss=cp_loss,
        wc_loss=wc_loss,
        ambiguity=ambiguity,
        sharpness=sharpness,
        n_legal=board.legal_moves.count(),
        is_blunder=wc_loss >= cfg.blunder_wc_loss,
        emt=rec.emt,
        clock_before=rec.clock_before,
        kind=rec.kind,
        recapture_available=recapture_available,
        same_piece_as_prev=same_piece_as_prev,
        best_cp=int(best_cp),
        is_recapture=is_recapture,
        is_quiet=is_quiet,
        best_gap_wc=best_gap_wc,
        policy_entropy_ratio=policy_entropy_ratio(board, policy_model),
        best_is_mate=best_is_mate,
        played_is_mate=played_is_mate,
        walked_into_mate=walked_into_mate,
        touches_mate=touches_mate,
    )


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

def _mean(xs: list[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _std(xs: list[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def _partial_corr(
    y1: list[float], y2: list[float], controls: list[list[float]], min_n: int = 12
) -> float | None:
    """Partial Pearson correlation of (y1, y2) residualised on ``controls`` (plus intercept)."""
    n = len(y1)
    if n < min_n or len(y2) != n:
        return None
    # Orthonormal basis via Modified Gram-Schmidt, starting with the intercept.
    inv_sqrt_n = 1.0 / math.sqrt(n)
    basis: list[list[float]] = [[inv_sqrt_n] * n]
    for col in controls:
        v = list(col)
        for q in basis:
            dot = sum(vi * qi for vi, qi in zip(v, q))
            v = [vi - dot * qi for vi, qi in zip(v, q)]
        norm = math.sqrt(sum(vi * vi for vi in v))
        if norm > 1e-9:
            basis.append([vi / norm for vi in v])

    def _residualise(y: list[float]) -> list[float]:
        r = list(y)
        for q in basis:
            dot = sum(ri * qi for ri, qi in zip(r, q))
            r = [ri - dot * qi for ri, qi in zip(r, q)]
        return r

    r1 = _residualise(y1)
    r2 = _residualise(y2)
    s1 = sum(x * x for x in r1)
    s2 = sum(x * x for x in r2)
    if s1 <= 1e-12 or s2 <= 1e-12:
        return None
    return sum(a * b for a, b in zip(r1, r2)) / math.sqrt(s1 * s2)


def _quantile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _ols_beta_delta_r2(
    y: list[float], x: list[float], controls: list[list[float]], min_n: int = 15
) -> tuple[float | None, float | None]:
    """OLS coefficient on *x* and incremental R^2 over controls-only model."""
    n = len(y)
    if n < min_n or len(x) != n:
        return None, None
    yy = np.asarray(y, dtype=float)
    xx = np.asarray(x, dtype=float)
    cols = [np.ones(n)] + [np.asarray(c, dtype=float) for c in controls]
    C0 = np.column_stack(cols)
    C = np.column_stack(cols + [xx])
    try:
        beta, *_ = np.linalg.lstsq(C, yy, rcond=None)
        b0, *_ = np.linalg.lstsq(C0, yy, rcond=None)
    except np.linalg.LinAlgError:
        return None, None
    resid = yy - C @ beta
    res0 = yy - C0 @ b0
    ss_tot = float(((yy - yy.mean()) ** 2).sum())
    if ss_tot <= 1e-12:
        return float(beta[-1]), None
    ss_res = float((resid * resid).sum())
    ss0 = float((res0 * res0).sum())
    return float(beta[-1]), float((ss0 - ss_res) / ss_tot)


TIMING_FEATURE_KEYS: tuple[str, ...] = (
    "timing_beta_policy_entropy",
    "timing_partial_policy_entropy",
    "timing_dr2_policy_entropy",
    "timing_beta_complexity",
    "timing_partial_complexity",
    "timing_hard_minus_easy",
)

_TIMING_CONTROL_COUNT = 5  # log_clock, opening, quiet, recapture, ply
_TIMING_DESIGN_COLS = 1 + _TIMING_CONTROL_COUNT + 1  # intercept + controls + x


def _pack_upper(mat: np.ndarray) -> list[float]:
    n = mat.shape[0]
    return [float(mat[i, j]) for i in range(n) for j in range(i, n)]


def _unpack_sym(vals: list[float], n: int) -> np.ndarray:
    mat = np.zeros((n, n), dtype=float)
    k = 0
    for i in range(n):
        for j in range(i, n):
            v = float(vals[k])
            mat[i, j] = v
            mat[j, i] = v
            k += 1
    return mat


def _timing_regression_arrays(moves: list[MoveFeatures], cfg: AnalysisConfig) -> dict | None:
    """Shared pre-move complexity timing sample for per-game features and pooled stats."""
    normal_timed = [
        m for m in moves
        if m.emt is not None
        and (m.clock_before is None or m.clock_before >= cfg.time_pressure_secs)
    ]
    nt = [m for m in normal_timed if m.emt is not None and m.emt > 0.001]
    if len(nt) < 15:
        return None
    log_emt = [math.log(m.emt + 0.05) for m in nt if m.emt is not None]
    log_clock = [
        math.log(max(m.clock_before if m.clock_before is not None else cfg.initial_time, 1.0))
        for m in nt
    ]
    controls = [
        log_clock,
        [1.0 if m.ply < cfg.opening_plies else 0.0 for m in nt],
        [1.0 if m.is_quiet else 0.0 for m in nt],
        [1.0 if m.is_recapture else 0.0 for m in nt],
        [float(m.ply) for m in nt],
    ]
    pe_vals = [m.policy_entropy_ratio for m in nt]
    pe_list: list[float] | None = None
    if all(v is not None for v in pe_vals):
        pe_list = [float(v) for v in pe_vals if v is not None]

    comp_parts: list[np.ndarray] = []
    raw_complexity = [
        ("sharpness", [float(m.sharpness) for m in nt]),
        ("ambiguity", [float(m.ambiguity) for m in nt]),
        ("policy", [float(v) if v is not None else None for v in pe_vals]),
        ("log_n_legal", [math.log(max(m.n_legal, 2)) for m in nt]),
    ]
    for _name, vals in raw_complexity:
        if any(v is None for v in vals):
            continue
        arr = np.asarray(vals, dtype=float)
        sd = float(arr.std())
        if sd > 1e-12:
            comp_parts.append((arr - arr.mean()) / sd)
    comp: np.ndarray | None = None
    comp_list: list[float] | None = None
    if len(comp_parts) >= 2:
        comp = np.mean(comp_parts, axis=0)
        comp_list = comp.tolist()

    return {
        "nt": nt,
        "log_emt": log_emt,
        "controls": controls,
        "policy": pe_list,
        "complexity": comp_list,
        "complex": comp,
    }


def _timing_design_matrix(controls: list[list[float]], x: list[float]) -> np.ndarray:
    n = len(x)
    return np.column_stack(
        [np.ones(n, dtype=float)]
        + [np.asarray(c, dtype=float) for c in controls]
        + [np.asarray(x, dtype=float)]
    )


def _effects_from_timing_gram(
    gram: np.ndarray, xty: np.ndarray, yty: float, n: int
) -> dict[str, float | None]:
    """Recover OLS slope, partial correlation and incremental R^2 from sufficient stats."""
    if n <= 0 or gram.shape != (_TIMING_DESIGN_COLS, _TIMING_DESIGN_COLS):
        return {"beta": None, "partial": None, "dr2": None}
    x_idx = _TIMING_DESIGN_COLS - 1
    c_ct = gram[:x_idx, :x_idx]
    c_tx = gram[:x_idx, x_idx]
    c_ty = xty[:x_idx]
    x_tx = float(gram[x_idx, x_idx])
    x_ty = float(xty[x_idx])
    try:
        a, *_ = np.linalg.lstsq(c_ct, c_tx, rcond=None)
        b, *_ = np.linalg.lstsq(c_ct, c_ty, rcond=None)
    except np.linalg.LinAlgError:
        return {"beta": None, "partial": None, "dr2": None}
    resid_x2 = max(0.0, x_tx - float(c_tx @ a))
    resid_y2_c = max(0.0, yty - float(c_ty @ b))
    resid_xy = x_ty - float(c_tx @ b)
    if resid_x2 <= 1e-12:
        return {"beta": None, "partial": None, "dr2": None}
    beta = resid_xy / resid_x2
    partial = (
        resid_xy / math.sqrt(max(1e-12, resid_x2) * max(1e-12, resid_y2_c))
        if resid_y2_c > 1e-12
        else None
    )
    y_sum = float(xty[0])
    ss_tot = yty - (y_sum * y_sum) / max(n, 1)
    dr2 = None
    if ss_tot > 1e-12:
        ss_resid_full = max(0.0, resid_y2_c - (resid_xy * resid_xy) / resid_x2)
        dr2 = (resid_y2_c - ss_resid_full) / ss_tot
    return {"beta": float(beta), "partial": partial, "dr2": dr2}


def compute_timing_sufficient_stats(
    moves: list[MoveFeatures], cfg: AnalysisConfig
) -> dict[str, object]:
    """Compact additive timing-regression statistics for pooling over rolling windows."""
    sample = _timing_regression_arrays(moves, cfg)
    if sample is None:
        return {}
    y_arr = np.asarray(sample["log_emt"], dtype=float)
    controls = sample["controls"]
    out: dict[str, object] = {}
    for group, x in (
        ("policy_entropy", sample["policy"]),
        ("complexity", sample["complexity"]),
    ):
        if x is None:
            continue
        design = _timing_design_matrix(controls, x)
        gram = design.T @ design
        xty = design.T @ y_arr
        out[group] = {
            "n": len(y_arr),
            "g": _pack_upper(gram),
            "b": [float(v) for v in xty],
            "yy": float(y_arr @ y_arr),
        }
    comp = sample["complex"]
    if comp is not None:
        log_emt = sample["log_emt"]
        lo_q, hi_q = np.percentile(comp, [25.0, 75.0])
        hi_t = [log_emt[i] for i in range(len(log_emt)) if comp[i] >= hi_q]
        lo_t = [log_emt[i] for i in range(len(log_emt)) if comp[i] <= lo_q]
        if hi_t and lo_t:
            out["hard_easy"] = {
                "nh": len(hi_t),
                "sh": float(sum(hi_t)),
                "nl": len(lo_t),
                "sl": float(sum(lo_t)),
            }
    return out


def sum_timing_stats(stats_seq: list[dict[str, object]]) -> dict[str, object]:
    """Add per-game sufficient-statistic dictionaries into one pooled dictionary."""
    combined: dict[str, object] = {}
    for group in ("policy_entropy", "complexity"):
        parts = [s[group] for s in stats_seq if isinstance(s.get(group), dict)]
        if not parts:
            continue
        total_n = sum(int(p.get("n", 0)) for p in parts)
        gram_sum = [0.0] * (_TIMING_DESIGN_COLS * (_TIMING_DESIGN_COLS + 1) // 2)
        xty_sum = [0.0] * _TIMING_DESIGN_COLS
        yy_sum = 0.0
        for p in parts:
            for i, v in enumerate(p.get("g") or []):
                if i < len(gram_sum):
                    gram_sum[i] += float(v)
            for i, v in enumerate(p.get("b") or []):
                if i < len(xty_sum):
                    xty_sum[i] += float(v)
            yy_sum += float(p.get("yy", 0.0))
        combined[group] = {"n": total_n, "g": gram_sum, "b": xty_sum, "yy": yy_sum}
    he_parts = [s["hard_easy"] for s in stats_seq if isinstance(s.get("hard_easy"), dict)]
    if he_parts:
        combined["hard_easy"] = {
            "nh": sum(int(p.get("nh", 0)) for p in he_parts),
            "sh": sum(float(p.get("sh", 0.0)) for p in he_parts),
            "nl": sum(int(p.get("nl", 0)) for p in he_parts),
            "sl": sum(float(p.get("sl", 0.0)) for p in he_parts),
        }
    return combined


def timing_effects_from_stats(stats: dict[str, object]) -> dict[str, float | None]:
    """Compute the six timing features from (per-game or pooled) sufficient stats."""
    out: dict[str, float | None] = {k: None for k in TIMING_FEATURE_KEYS}
    for group, prefix in (("policy_entropy", "policy_entropy"), ("complexity", "complexity")):
        p = stats.get(group)
        if not isinstance(p, dict):
            continue
        n = int(p.get("n", 0))
        g_vals = p.get("g") or []
        b_vals = p.get("b") or []
        if n <= 0 or len(g_vals) != _TIMING_DESIGN_COLS * (_TIMING_DESIGN_COLS + 1) // 2:
            continue
        if len(b_vals) != _TIMING_DESIGN_COLS:
            continue
        effects = _effects_from_timing_gram(
            _unpack_sym([float(v) for v in g_vals], _TIMING_DESIGN_COLS),
            np.asarray([float(v) for v in b_vals], dtype=float),
            float(p.get("yy", 0.0)),
            n,
        )
        out[f"timing_beta_{prefix}"] = effects["beta"]
        out[f"timing_partial_{prefix}"] = effects["partial"]
        if group == "policy_entropy":
            out["timing_dr2_policy_entropy"] = effects["dr2"]
    he = stats.get("hard_easy")
    if isinstance(he, dict):
        nh, nl = int(he.get("nh", 0)), int(he.get("nl", 0))
        if nh > 0 and nl > 0:
            out["timing_hard_minus_easy"] = (
                float(he.get("sh", 0.0)) / nh - float(he.get("sl", 0.0)) / nl
            )
    return out


# The feature keys the report and baseline compare on. Keep names stable.
FEATURE_KEYS = [
    "t1_rate", "t2_rate", "t3_rate",
    "t1_rate_ambiguous", "t1_rate_forced", "t1_rate_quiet",
    "acpl", "acpl_opening", "acpl_middlegame", "acpl_endgame",
    "acpl_timepressure", "blunder_rate_timepressure", "acpl_when_behind",
    "acpl_nonmate", "acpl_opening_nonmate", "acpl_middlegame_nonmate",
    "acpl_endgame_nonmate", "acpl_timepressure_nonmate",
    "acpl_when_behind_nonmate",
    "mate_opportunity_rate", "mate_conversion_rate", "mate_miss_rate",
    "walked_into_mate_rate", "mate_opportunities", "mate_converted",
    "walked_into_mate",
    "mean_wc_loss", "blunder_rate",
    "movetime_mean", "movetime_std", "movetime_cv",
    "instant_move_rate", "long_think_rate", "instant_in_sharp_rate",
    "corr_time_cploss", "corr_time_sharpness",
    "calm_mistake_time_excess", "partial_corr_time_wcloss",
    "emt_lag1_autocorr",
    "opening_to_mid_emt_ratio", "opening_transition_excess",
    "scramble_same_piece_rate",
    "recapture_emt_ratio", "emt_skew_ratio", "emt_floor_p10",
    "mean_ambiguity",
    "timing_beta_policy_entropy", "timing_partial_policy_entropy",
    "timing_dr2_policy_entropy", "timing_beta_complexity",
    "timing_partial_complexity", "timing_hard_minus_easy",
]


def aggregate_features(moves: list[MoveFeatures], cfg: AnalysisConfig) -> dict[str, Optional[float]]:
    """Collapse a player's move-level features into one comparable vector."""
    if not moves:
        return {k: None for k in FEATURE_KEYS}

    n = len(moves)
    out: dict[str, Optional[float]] = {k: None for k in FEATURE_KEYS}

    # Engine-match rates (the classic cheat signal: high top-1 agreement).
    out["t1_rate"] = sum(m.matched_top1 for m in moves) / n
    out["t2_rate"] = sum(m.matched_top2 for m in moves) / n
    out["t3_rate"] = sum(m.matched_top3 for m in moves) / n

    # Selective accuracy: matching the engine on a forced/obvious move says
    # nothing; matching it when several near-equal candidates existed is the
    # discriminating signal (human T1 collapses there, engine T1 doesn't).
    ambiguous = [m for m in moves if m.ambiguity >= 2]
    forced = [m for m in moves if m.ambiguity == 1]
    out["t1_rate_ambiguous"] = (
        sum(m.matched_top1 for m in ambiguous) / len(ambiguous) if ambiguous else None
    )
    out["t1_rate_forced"] = (
        sum(m.matched_top1 for m in forced) / len(forced) if forced else None
    )

    # Accuracy overall and by phase. Raw `acpl*` is kept for baseline
    # compatibility, but mate-score moves are also isolated: a single missed
    # mate contributes ~9,000-10,000 cp and can swamp a game's ACPL, so the
    # non-mate variants are the bias-free ordinary-play accuracy metrics.
    out["acpl"] = _mean([m.cp_loss for m in moves])
    for phase in ("opening", "middlegame", "endgame"):
        out[f"acpl_{phase}"] = _mean([m.cp_loss for m in moves if m.phase == phase])
    nonmate = [m for m in moves if not m.touches_mate]
    out["acpl_nonmate"] = _mean([m.cp_loss for m in nonmate])
    for phase in ("opening", "middlegame", "endgame"):
        out[f"acpl_{phase}_nonmate"] = _mean(
            [m.cp_loss for m in nonmate if m.phase == phase]
        )
    out["mean_wc_loss"] = _mean([m.wc_loss for m in moves])
    out["blunder_rate"] = sum(m.is_blunder for m in moves) / n

    # Separate mating-conversion diagnostic. Per-unit conversion is only
    # scored when there are enough chances; otherwise it stays None and the
    # report/workflow can fall back to targeted off-policy replay.
    mate_opps = [m for m in moves if m.best_is_mate]
    mate_converted = [m for m in mate_opps if m.played_is_mate]
    walked = [m for m in moves if m.walked_into_mate]
    out["mate_opportunities"] = float(len(mate_opps))
    out["mate_converted"] = float(len(mate_converted))
    out["walked_into_mate"] = float(len(walked))
    out["mate_opportunity_rate"] = len(mate_opps) / n
    out["walked_into_mate_rate"] = len(walked) / n
    if len(mate_opps) >= int(cfg.min_mate_opportunities):
        conv_rate = len(mate_converted) / len(mate_opps)
        out["mate_conversion_rate"] = conv_rate
        out["mate_miss_rate"] = 1.0 - conv_rate
    else:
        out["mate_conversion_rate"] = None
        out["mate_miss_rate"] = None

    # Time-pressure degradation: humans get markedly worse in a scramble;
    # a bot whose quality is flat regardless of clock is a strong tell.
    pressured = [
        m for m in moves
        if m.clock_before is not None and m.clock_before < cfg.time_pressure_secs
    ]
    out["acpl_timepressure"] = _mean([m.cp_loss for m in pressured])
    pressured_nonmate = [
        m for m in nonmate
        if m.clock_before is not None and m.clock_before < cfg.time_pressure_secs
    ]
    out["acpl_timepressure_nonmate"] = _mean([m.cp_loss for m in pressured_nonmate])
    out["blunder_rate_timepressure"] = (
        sum(m.is_blunder for m in pressured) / len(pressured) if pressured else None
    )

    # Timing distribution (only moves with a known emt).
    timed = [m for m in moves if m.emt is not None]
    times = [m.emt for m in timed]
    out["movetime_mean"] = _mean(times)
    out["movetime_std"] = _std(times)
    mt_mean = out["movetime_mean"]
    out["movetime_cv"] = (out["movetime_std"] / mt_mean) if (out["movetime_std"] and mt_mean) else None

    if timed:
        out["instant_move_rate"] = sum(m.emt < cfg.instant_move_secs for m in timed) / len(timed)
        out["long_think_rate"] = sum(m.emt > cfg.long_think_secs for m in timed) / len(timed)
        sharp = [m for m in timed if m.sharpness >= 0.25]
        out["instant_in_sharp_rate"] = (
            sum(m.emt < cfg.instant_move_secs for m in sharp) / len(sharp) if sharp else None
        )
        # The key human signal: do you spend longer on harder / costlier moves?
        out["corr_time_cploss"] = _pearson([m.emt for m in timed], [m.cp_loss for m in timed])
        out["corr_time_sharpness"] = _pearson([m.emt for m in timed], [m.sharpness for m in timed])
    else:
        out["instant_move_rate"] = None
        out["long_think_rate"] = None
        out["instant_in_sharp_rate"] = None
        out["corr_time_cploss"] = None
        out["corr_time_sharpness"] = None

    out["mean_ambiguity"] = _mean([float(m.ambiguity) for m in moves])

    # --- Conditioned cognitive & sequential timing priors ---
    tp_secs = cfg.time_pressure_secs
    normal_timed = [
        m for m in timed
        if m.clock_before is None or m.clock_before >= tp_secs
    ]
    norm_mean_emt = (
        _mean([m.emt for m in normal_timed]) if len(normal_timed) >= 6 else None
    )

    # 1. Calm-position mistake time excess: catches post-hoc mistake hesitation
    # in calm non-recapture positions (where real human oversights are unforced).
    calm = [
        m for m in normal_timed
        if m.ply >= 8 and m.sharpness < 0.18 and not m.recapture_available
    ]
    calm_err = [m.emt for m in calm if m.wc_loss >= 0.08]
    calm_ok = [m.emt for m in calm if m.wc_loss < 0.02]
    if calm_err and len(calm_ok) >= 3 and norm_mean_emt and norm_mean_emt > 0.1:
        out["calm_mistake_time_excess"] = (
            (_mean(calm_err) - _mean(calm_ok)) / norm_mean_emt
        )
    else:
        out["calm_mistake_time_excess"] = None

    # 2. Difficulty-controlled time vs. win-chance loss partial correlation.
    out["partial_corr_time_wcloss"] = _partial_corr(
        [m.emt for m in normal_timed],
        [m.wc_loss for m in normal_timed],
        [
            [m.sharpness for m in normal_timed],
            [1.0 if m.ambiguity == 1 else 0.0 for m in normal_timed],
            [1.0 if m.recapture_available else 0.0 for m in normal_timed],
        ],
        min_n=12,
    )

    # 3. Turn-to-turn move-time lag-1 autocorrelation (normal clock, ply >= 10).
    seq = [m for m in normal_timed if m.ply >= 10]
    prev_t: list[float] = []
    curr_t: list[float] = []
    for i in range(1, len(seq)):
        if seq[i].ply == seq[i - 1].ply + 2:
            prev_t.append(seq[i - 1].emt)
            curr_t.append(seq[i].emt)
    out["emt_lag1_autocorr"] = _pearson(prev_t, curr_t) if len(prev_t) >= 6 else None

    # 4. Cross-phase clock allocation & opening-boundary transition smoothness.
    op_timed = [m.emt for m in normal_timed if m.phase == "opening" and m.ply >= 2]
    mg_timed = [m.emt for m in normal_timed if m.phase == "middlegame"]
    if len(op_timed) >= 3 and len(mg_timed) >= 5:
        mg_mean = _mean(mg_timed)
        out["opening_to_mid_emt_ratio"] = (
            (_mean(op_timed) / mg_mean) if (mg_mean is not None and mg_mean >= 0.25) else None
        )
    else:
        out["opening_to_mid_emt_ratio"] = None

    pre_boundary = [m.emt for m in normal_timed if 8 <= m.ply <= 15]
    post_boundary = [m.emt for m in normal_timed if 16 <= m.ply <= 23]
    if len(pre_boundary) >= 2 and len(post_boundary) >= 2 and norm_mean_emt and norm_mean_emt > 0.1:
        out["opening_transition_excess"] = (
            (_mean(post_boundary) - _mean(pre_boundary)) / norm_mean_emt
        )
    else:
        out["opening_transition_excess"] = None

    # 5. Embodied scramble inertia: continuing with the piece moved last turn.
    scram = [
        m for m in pressured
        if m.same_piece_as_prev is not None
    ]
    out["scramble_same_piece_rate"] = (
        (sum(1 for m in scram if m.same_piece_as_prev) / len(scram))
        if len(scram) >= 3
        else None
    )

    # 6. Quiet-move top-1 accuracy (non-capture, non-check, post-opening).
    quiet = [m for m in moves if m.ply >= 8 and m.is_quiet]
    out["t1_rate_quiet"] = (
        (sum(m.matched_top1 for m in quiet) / len(quiet)) if len(quiet) >= 5 else None
    )

    # 7. Comeback / rage-toggle accuracy when materially behind (-500..-120 cp).
    behind = [m for m in moves if -500 <= m.best_cp <= -120]
    out["acpl_when_behind"] = _mean([m.cp_loss for m in behind]) if len(behind) >= 4 else None
    behind_nonmate = [m for m in behind if not m.touches_mate]
    out["acpl_when_behind_nonmate"] = (
        _mean([m.cp_loss for m in behind_nonmate]) if len(behind_nonmate) >= 4 else None
    )

    # 8. Reflexive recapture vs non-recapture move-time ratio (normal clock, ply >= 6).
    post_open_timed = [m for m in normal_timed if m.ply >= 6]
    recap_t = [m.emt for m in post_open_timed if m.is_recapture]
    non_recap_t = [m.emt for m in post_open_timed if not m.is_recapture]
    if len(recap_t) >= 2 and len(non_recap_t) >= 5:
        nr_mean = _mean(non_recap_t)
        out["recapture_emt_ratio"] = (
            (_mean(recap_t) / nr_mean) if (nr_mean is not None and nr_mean >= 0.25) else None
        )
    else:
        out["recapture_emt_ratio"] = None

    # 9. Move-time tail skewness and latency floor (normal clock, ply >= 6).
    po_times = [m.emt for m in post_open_timed]
    if len(po_times) >= 8:
        p10 = _quantile(po_times, 0.10)
        p50 = _quantile(po_times, 0.50)
        p90 = _quantile(po_times, 0.90)
        assert p10 is not None and p50 is not None and p90 is not None
        out["emt_skew_ratio"] = (p90 - p50) / max(p50 - p10, 0.15)
    else:
        out["emt_skew_ratio"] = None

    pos_times = [t for t in po_times if t > 0.0]
    out["emt_floor_p10"] = _quantile(pos_times, 0.10) if len(pos_times) >= 6 else None

    # 10. Pre-move complexity-conditioned timing (human thinking vs. position difficulty).
    # Humans slow down when the position is ambiguous / the human policy is uncertain;
    # engine/relay players show a flat or absent timing-vs-difficulty slope.
    sample = _timing_regression_arrays(moves, cfg)
    if sample is not None:
        log_emt = sample["log_emt"]
        controls = sample["controls"]
        if sample["policy"] is not None:
            pe_list = sample["policy"]
            beta, dr2 = _ols_beta_delta_r2(log_emt, pe_list, controls)
            out["timing_beta_policy_entropy"] = beta
            out["timing_dr2_policy_entropy"] = dr2
            out["timing_partial_policy_entropy"] = _partial_corr(
                log_emt, pe_list, controls, min_n=15
            )
        if sample["complexity"] is not None:
            comp = sample["complex"]
            comp_list = sample["complexity"]
            beta, _dr2 = _ols_beta_delta_r2(log_emt, comp_list, controls)
            out["timing_beta_complexity"] = beta
            out["timing_partial_complexity"] = _partial_corr(
                log_emt, comp_list, controls, min_n=15
            )
            lo_q, hi_q = np.percentile(comp, [25.0, 75.0])
            hi_t = [log_emt[i] for i in range(len(log_emt)) if comp[i] >= hi_q]
            lo_t = [log_emt[i] for i in range(len(log_emt)) if comp[i] <= lo_q]
            if hi_t and lo_t:
                out["timing_hard_minus_easy"] = float(
                    sum(hi_t) / len(hi_t) - sum(lo_t) / len(lo_t)
                )

    return out
