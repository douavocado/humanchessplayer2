"""Context-conditioned single-game and rolling-window human-likeness danger scoring.

Combines context-adjusted feature residuals across 5 orthogonal behavioural
families (Selective Accuracy, Time-Scramble Realism, Pacing Tails, Difficulty
Coupling, and Sequential/Cognitive Priors) so mixed-regime play (e.g. Lichess
Arena sessions mixing 180+0 normal games, 90+0 self-berserks, opp-berserks,
and +600 Elo mismatches) aggregates onto a calibrated 0-100 risk scale.

Scale calibration (anchored to held-out LOPO real human distributions):
-  0 .. 44 : Low (Green)      — well inside normal human variation
- 45 .. 64 : Watch (Amber)    — mild divergence (~85th-95th human percentile)
- 65 .. 81 : Elevated (Orange)— clear multi-feature or >=2.2 sigma tell
- 82 .. 100: High (Red)       — strong flagging danger (>=99.3% / >=2.8 sigma)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from .context_index import ContextBaselineIndex, ResolvedExpectation

DEFAULT_ROLLING_WINDOW = 10

# (feature_key, family, direction, weight, short_label)
# direction:
#   +1 : higher than human expectation is suspicious (e.g. t1_ambiguous, instant_sharp_rate)
#   -1 : lower than human expectation is suspicious (e.g. acpl, time_pressure_blunder_rate, emt_lag1_autocorr)
#    0 : two-sided deviation from human prior is suspicious (e.g. long_think_rate, opening_transition_excess)
RISK_FEATURES: tuple[tuple[str, str, int, float, str], ...] = (
    # 1. Selective Accuracy
    ("t1_rate", "accuracy", +1, 1.00, "T1 match"),
    ("t2_rate", "accuracy", +1, 0.75, "T2 match"),
    ("t1_rate_ambiguous", "accuracy", +1, 1.25, "T1 ambiguous"),
    ("acpl", "accuracy", -1, 1.00, "low ACPL"),
    ("mean_wc_loss", "accuracy", -1, 0.90, "low WC loss"),
    ("blunder_rate", "accuracy", -1, 0.80, "low blunders"),
    # 2. Time-Pressure / Scramble Realism
    ("acpl_timepressure", "scramble", -1, 1.15, "scramble ACPL"),
    ("blunder_rate_timepressure", "scramble", -1, 1.15, "scramble blunders"),
    ("scramble_same_piece_rate", "scramble", 0, 0.85, "scramble inertia"),
    # 3. Pacing & Tail Distribution
    ("movetime_cv", "pacing", -1, 1.10, "metronomic CV"),
    ("instant_move_rate", "pacing", 0, 0.90, "instant rate"),
    ("instant_in_sharp_rate", "pacing", +1, 1.25, "instant in sharp"),
    ("long_think_rate", "pacing", 0, 1.10, "long-think tail"),
    ("movetime_mean", "pacing", 0, 0.80, "mean move time"),
    # 4. Difficulty Coupling & Mistake Signature
    ("corr_time_sharpness", "coupling", -1, 1.05, "sharpness coupling"),
    ("calm_mistake_time_excess", "coupling", +1, 1.20, "calm-error pause"),
    ("partial_corr_time_wcloss", "coupling", +1, 1.05, "partial time-loss"),
    # 5. Sequential & Phase Pacing
    ("emt_lag1_autocorr", "cognitive", -1, 1.20, "lag-1 autocorr"),
    ("opening_to_mid_emt_ratio", "cognitive", 0, 0.95, "open/mid ratio"),
    ("opening_transition_excess", "cognitive", 0, 1.15, "opening cliff"),
)

FAMILIES: tuple[str, ...] = ("accuracy", "scramble", "pacing", "coupling", "cognitive")


def risk_tier(score: float | None) -> str:
    if score is None:
        return "n/a"
    if score < 45.0:
        return "Low"
    if score < 65.0:
        return "Watch"
    if score < 82.0:
        return "Elevated"
    return "High"


def risk_color_hex(score: float | None, muted: str = "#8b949e") -> str:
    if score is None:
        return muted
    if score < 45.0:
        return "#4ade80"  # green
    if score < 65.0:
        return "#fbbf24"  # amber
    if score < 82.0:
        return "#fb923c"  # orange
    return "#f87171"      # red


def format_risk_badge(score: float | None, status: str = "ok") -> str:
    if score is None:
        if status == "manual":
            return "Manual"
        if status == "short":
            return "Short"
        if status == "pending":
            return "…"
        return "—"
    return f"{round(score)} ({risk_tier(score)})"


def _directional_anomaly(z: float, direction: int, *, rolling: bool = False) -> float:
    """Convert signed z-score into non-negative danger magnitude."""
    z_clamped = max(-5.5, min(5.5, float(z)))
    if direction > 0:
        if z_clamped >= 0:
            return z_clamped
        # Only penalise extreme opposite-tail weirdness gently in rolling mode
        return max(0.0, (-z_clamped - 2.5) * 0.35) if rolling else 0.0
    if direction < 0:
        if z_clamped <= 0:
            return -z_clamped
        return max(0.0, (z_clamped - 2.5) * 0.35) if rolling else 0.0
    return abs(z_clamped)


def _map_composite_to_0_100(composite_z: float, *, midpoint: float, slope: float) -> float:
    """Smooth logistic calibration mapping composite sigma onto [0, 100]."""
    if composite_z <= 0.0:
        return 0.0
    val = 100.0 / (1.0 + math.exp(-slope * (composite_z - midpoint)))
    # Anchor z=0 -> 0 cleanly
    zero_val = 100.0 / (1.0 + math.exp(slope * midpoint))
    scaled = (val - zero_val) / max(1e-9, 100.0 - zero_val) * 100.0
    return round(max(0.0, min(99.0, scaled)), 1)


@dataclass
class TellDetail:
    feature: str
    label: str
    family: str
    z: float
    anomaly: float
    value: float | None = None
    expected: float | None = None


@dataclass
class GameAuditResult:
    game_id: str
    status: str = "ok"  # "ok" | "short" | "manual" | "no_pgn" | "error"
    note: str = ""
    site: str = "lichess"
    account: str = ""
    speed: str = "unknown"
    effective_tc: str = ""
    berserk_mode: str = "equal_clock"
    self_elo: int | None = None
    opp_elo: int | None = None
    matched_cell: str = ""
    fallback_level: int = 0
    cell_n_units: int = 0
    n_moves: int = 0
    game_risk: float | None = None
    family_scores: dict[str, float] = field(default_factory=dict)
    top_tells: list[dict[str, Any]] = field(default_factory=list)
    features: dict[str, float | None] = field(default_factory=dict)
    # Context-standardized per-game residuals z = (x - mu) / within_std
    residuals: dict[str, float] = field(default_factory=dict)
    # Ratio between_std / within_std for calibrated multi-game rolling player_z
    bt_ratios: dict[str, float] = field(default_factory=dict)
    audited_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GameAuditResult:
        valid = cls.__dataclass_fields__
        filtered = {k: v for k, v in d.items() if k in valid}
        return cls(**filtered)


@dataclass
class RollingRiskSnapshot:
    game_id: str
    window_target: int
    window_n: int
    rolling_risk: float | None
    consistency_penalty: float
    family_scores: dict[str, float]
    top_tells: list[TellDetail]


def score_single_game(
    *,
    game_id: str,
    features: dict[str, float | None],
    n_moves: int,
    expectation: ResolvedExpectation,
    site: str = "lichess",
    account: str = "",
    speed: str = "unknown",
    self_elo: int | None = None,
    opp_elo: int | None = None,
    audited_at: float = 0.0,
) -> GameAuditResult:
    """Compute context-standardized residuals and single-game danger score (0-100)."""
    if n_moves < 10:
        return GameAuditResult(
            game_id=game_id,
            status="short",
            note=f"Only {n_moves} analysed bot moves (<10)",
            site=site,
            account=account,
            speed=speed,
            effective_tc=expectation.effective_tc,
            berserk_mode=expectation.berserk_mode,
            self_elo=self_elo,
            opp_elo=opp_elo,
            matched_cell=expectation.matched_key,
            fallback_level=expectation.fallback_level,
            cell_n_units=expectation.n_units,
            n_moves=n_moves,
            features=dict(features),
            audited_at=audited_at,
        )

    residuals: dict[str, float] = {}
    bt_ratios: dict[str, float] = {}
    for fk, prior in expectation.features.items():
        val = features.get(fk)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        z = (float(val) - prior.mean) / max(prior.within_std, 1e-9)
        residuals[fk] = round(max(-6.0, min(6.0, z)), 4)
        bt_ratios[fk] = round(prior.between_std / max(prior.within_std, 1e-9), 4)

    by_family: dict[str, list[float]] = {fam: [] for fam in FAMILIES}
    tells: list[TellDetail] = []

    for fk, fam, direction, weight, label in RISK_FEATURES:
        if fk not in residuals:
            continue
        z = residuals[fk]
        prior = expectation.features[fk]
        anom = _directional_anomaly(z, direction, rolling=False) * weight
        by_family[fam].append(anom)
        tells.append(
            TellDetail(
                feature=fk,
                label=label,
                family=fam,
                z=z,
                anomaly=round(anom, 3),
                value=features.get(fk),
                expected=round(prior.mean, 4),
            )
        )

    fam_scores: dict[str, float] = {}
    for fam, vals in by_family.items():
        if not vals:
            continue
        vals_sorted = sorted(vals, reverse=True)
        top2 = vals_sorted[:2]
        rms = math.sqrt(sum(v * v for v in top2) / len(top2))
        fam_scores[fam] = round(0.6 * vals_sorted[0] + 0.4 * rms, 3)

    if not fam_scores:
        return GameAuditResult(
            game_id=game_id,
            status="error",
            note="No matching baseline features",
            site=site,
            account=account,
            speed=speed,
            n_moves=n_moves,
            audited_at=audited_at,
        )

    fvals = list(fam_scores.values())
    rms_all = math.sqrt(sum(v * v for v in fvals) / len(fvals))
    max_fam = max(fvals)
    # Sample-size shrinkage so a 12-move miniature doesn't spike purely from small-n noise.
    shrink = math.sqrt(n_moves / (n_moves + 12.0))
    raw_comp = shrink * (0.52 * rms_all + 0.48 * max_fam)

    # Calibrated across all 20 features on 2,250 real human games so median ~26 (Low),
    # 85th pct ~51 (Watch), 95th pct ~67 (Elevated, ~6% FPR), 99th pct ~86 (High).
    game_risk = _map_composite_to_0_100(raw_comp, midpoint=1.62, slope=1.80)

    tells.sort(key=lambda t: t.anomaly, reverse=True)
    top_tells_dicts = [asdict(t) for t in tells[:4] if t.anomaly >= 0.35]

    return GameAuditResult(
        game_id=game_id,
        status="ok",
        site=site,
        account=account,
        speed=speed,
        effective_tc=expectation.effective_tc,
        berserk_mode=expectation.berserk_mode,
        self_elo=self_elo,
        opp_elo=opp_elo,
        matched_cell=expectation.matched_key,
        fallback_level=expectation.fallback_level,
        cell_n_units=expectation.n_units,
        n_moves=n_moves,
        game_risk=game_risk,
        family_scores=fam_scores,
        top_tells=top_tells_dicts,
        features=dict(features),
        residuals=residuals,
        bt_ratios=bt_ratios,
        audited_at=audited_at,
    )


def compute_window_risk(
    window_audits: Sequence[GameAuditResult],
    *,
    game_id: str = "",
    window_target: int = DEFAULT_ROLLING_WINDOW,
) -> RollingRiskSnapshot:
    """Compute account-level danger over a rolling window of valid GameAuditResults."""
    valid = [a for a in window_audits if a.status == "ok" and a.residuals]
    m_total = len(valid)
    if m_total == 0:
        return RollingRiskSnapshot(
            game_id=game_id,
            window_target=window_target,
            window_n=0,
            rolling_risk=None,
            consistency_penalty=0.0,
            family_scores={},
            top_tells=[],
        )

    by_family: dict[str, list[float]] = {fam: [] for fam in FAMILIES}
    tells: list[TellDetail] = []
    low_var_penalties: list[float] = []

    for fk, fam, direction, weight, label in RISK_FEATURES:
        zs = [a.residuals[fk] for a in valid if fk in a.residuals]
        m = len(zs)
        if m == 0:
            continue
        ratios = [a.bt_ratios.get(fk, 0.22) for a in valid if fk in a.residuals]
        mean_ratio = sum(ratios) / len(ratios) if ratios else 0.22
        mean_z = sum(zs) / m
        # Finite-sample predictive SD of a real human account's mean residual over m games
        pred_sd = math.sqrt(mean_ratio * mean_ratio + 1.0 / m)
        player_z = mean_z / max(pred_sd, 1e-6)

        anom = _directional_anomaly(player_z, direction, rolling=True) * weight
        by_family[fam].append(anom)
        tells.append(
            TellDetail(
                feature=fk,
                label=label,
                family=fam,
                z=round(player_z, 2),
                anomaly=round(anom, 3),
            )
        )

        # Low-variance game-to-game consistency detector (requires >= 6 games in window)
        if m >= 6:
            var_z = sum((x - mean_z) ** 2 for x in zs) / (m - 1)
            sd_z = math.sqrt(max(0.0, var_z))
            expected_within_sd = math.sqrt(max(0.25, 1.0 - mean_ratio * mean_ratio))
            ratio_sd = sd_z / expected_within_sd
            if ratio_sd < 0.58:
                low_var_penalties.append((0.58 - ratio_sd) * math.sqrt(m / 6.0))

    fam_scores: dict[str, float] = {}
    for fam, vals in by_family.items():
        if not vals:
            continue
        vals_sorted = sorted(vals, reverse=True)
        top2 = vals_sorted[:2]
        rms = math.sqrt(sum(v * v for v in top2) / len(top2))
        fam_scores[fam] = round(0.6 * vals_sorted[0] + 0.4 * rms, 3)

    if not fam_scores:
        return RollingRiskSnapshot(
            game_id=game_id,
            window_target=window_target,
            window_n=m_total,
            rolling_risk=None,
            consistency_penalty=0.0,
            family_scores={},
            top_tells=[],
        )

    fvals = list(fam_scores.values())
    rms_all = math.sqrt(sum(v * v for v in fvals) / len(fvals))
    max_fam = max(fvals)
    consistency_pen = round(min(0.85, sum(sorted(low_var_penalties, reverse=True)[:3]) * 0.45), 3)

    # Gentle warm-up shrinkage when fewer than 3 games exist in the pool so game #1
    # doesn't masquerade as a full multi-game account profile.
    warmup = math.sqrt(m_total / (m_total + 1.5))
    raw_comp = warmup * (0.50 * rms_all + 0.50 * max_fam + consistency_pen)

    # Calibrated against 150 real human 10-game LOPO windows across all 20 features:
    # median ~30 (Low), 85th pct ~52 (Watch), 95th pct ~64 (Elevated, ~5% FPR), 99th pct ~78.
    rolling_risk = _map_composite_to_0_100(raw_comp, midpoint=1.82, slope=1.75)
    tells.sort(key=lambda t: t.anomaly, reverse=True)

    return RollingRiskSnapshot(
        game_id=game_id,
        window_target=window_target,
        window_n=m_total,
        rolling_risk=rolling_risk,
        consistency_penalty=consistency_pen,
        family_scores=fam_scores,
        top_tells=tells[:4],
    )


def compute_rolling_series(
    ordered_game_ids_and_pools: Sequence[tuple[str, tuple[str, str, str]]],
    audit_map: dict[str, GameAuditResult],
    *,
    window: int = DEFAULT_ROLLING_WINDOW,
) -> dict[str, RollingRiskSnapshot]:
    """Compute rolling pool danger as-of every game in chronological order in <2ms.

    Pools are separated by ``(site, account, speed)`` so Bullet, Blitz, Lichess,
    and Chess.com maintain independent rolling risk trajectories.
    """
    w = max(2, int(window))
    pool_history: dict[tuple[str, str, str], list[GameAuditResult]] = {}
    out: dict[str, RollingRiskSnapshot] = {}

    for gid, pool_key in ordered_game_ids_and_pools:
        buf = pool_history.setdefault(pool_key, [])
        aud = audit_map.get(gid)
        if aud is not None and aud.status == "ok" and aud.residuals:
            buf.append(aud)
        tail = buf[-w:]
        out[gid] = compute_window_risk(tail, game_id=gid, window_target=w)

    return out


def score_game_against_index(
    *,
    index: ContextBaselineIndex,
    game_id: str,
    features: dict[str, float | None],
    n_moves: int,
    effective_tc: str,
    berserk_mode: str = "equal_clock",
    self_elo: int | None = None,
    opp_elo: int | None = None,
    site: str = "lichess",
    account: str = "",
    speed: str = "unknown",
    audited_at: float = 0.0,
) -> GameAuditResult:
    exp = index.resolve(
        effective_tc=effective_tc,
        berserk_mode=berserk_mode,
        self_elo=self_elo,
        opp_elo=opp_elo,
    )
    if exp is None:
        return GameAuditResult(
            game_id=game_id,
            status="error",
            note=f"Baseline index empty for {effective_tc}",
            site=site,
            account=account,
            speed=speed,
            effective_tc=effective_tc,
            berserk_mode=berserk_mode,
            self_elo=self_elo,
            opp_elo=opp_elo,
            n_moves=n_moves,
            features=dict(features),
            audited_at=audited_at,
        )
    return score_single_game(
        game_id=game_id,
        features=features,
        n_moves=n_moves,
        expectation=exp,
        site=site,
        account=account,
        speed=speed,
        self_elo=self_elo,
        opp_elo=opp_elo,
        audited_at=audited_at,
    )
