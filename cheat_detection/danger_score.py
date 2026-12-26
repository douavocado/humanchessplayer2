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

import json
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .context_index import ContextBaselineIndex, ResolvedExpectation
from .features import (
    TIMING_FEATURE_KEYS,
    sum_timing_stats,
    timing_effects_from_stats,
)

DEFAULT_ROLLING_WINDOW = 10

# (feature_key, family, direction, weight, short_label)
# direction:
#   +1 : higher than human expectation is suspicious (e.g. t1_rate_forced, opening_to_mid_emt_ratio)
#   -1 : lower than human expectation is suspicious (e.g. partial_corr_time_wcloss, movetime_cv, acpl)
#    0 : two-sided deviation from human prior is suspicious
# Calibrated against cross-site labelled ban benchmarks (Lichess tosViolation +
# Chess.com closed:fair_play_violations): only features with consistent cross-site
# signal and verified sign are included.
DEFAULT_RISK_FEATURES: tuple[tuple[str, str, int, float, str], ...] = (
    # 1. Selective & Forced Accuracy
    ("t1_rate_forced", "accuracy", +1, 1.30, "T1 forced"),
    ("mean_wc_loss", "accuracy", -1, 1.10, "low WC loss"),
    ("blunder_rate", "accuracy", -1, 1.05, "low blunders"),
    ("acpl_middlegame_nonmate", "accuracy", -1, 1.00, "midgame non-mate ACPL"),
    ("t1_rate", "accuracy", +1, 1.00, "T1 match"),
    ("t2_rate", "accuracy", +1, 0.95, "T2 match"),
    ("t1_rate_quiet", "accuracy", +1, 0.95, "T1 quiet"),
    ("acpl_when_behind_nonmate", "accuracy", -1, 0.95, "non-mate ACPL behind"),
    ("acpl_nonmate", "accuracy", -1, 0.90, "low non-mate ACPL"),
    ("t1_rate_ambiguous", "accuracy", +1, 0.90, "T1 ambiguous"),
    ("t3_rate", "accuracy", +1, 0.80, "T3 match"),
    # 2. Time-Error Coupling (real humans hesitate before mistakes; engines do not)
    ("partial_corr_time_wcloss", "coupling", -1, 1.35, "partial time-loss"),
    ("corr_time_cploss", "coupling", -1, 1.35, "time-loss corr"),
    # 3. Pacing & Tail Distribution
    ("movetime_cv", "pacing", -1, 1.25, "metronomic CV"),
    ("movetime_std", "pacing", -1, 1.15, "flat move-time SD"),
    ("long_think_rate", "pacing", -1, 1.15, "no long thinks"),
    ("emt_skew_ratio", "pacing", -1, 1.05, "move-time skew"),
    ("emt_floor_p10", "pacing", +1, 0.95, "move-time floor"),
    # 4. Sequential & Phase Pacing
    ("opening_to_mid_emt_ratio", "cognitive", +1, 1.15, "open/mid ratio"),
    ("emt_lag1_autocorr", "cognitive", +1, 1.00, "lag-1 autocorr"),
    ("timing_beta_policy_entropy", "cognitive", -1, 0.90, "time-policy entropy slope"),
    ("recapture_emt_ratio", "cognitive", +1, 0.90, "recapture pace"),
    # 5. Time-Pressure / Scramble Realism
    ("blunder_rate_timepressure", "scramble", -1, 0.80, "scramble blunders"),
)

# Prefer non-mate ACPL so a single missed mate (~9,000cp) cannot dominate the
# risk score; older context indexes / saved audits only have the raw keys, so
# fall back to them transparently until baselines are rebuilt.
RISK_FEATURE_FALLBACKS: dict[str, str] = {
    "acpl_nonmate": "acpl",
    "acpl_middlegame_nonmate": "acpl_middlegame",
    "acpl_when_behind_nonmate": "acpl_when_behind",
}

FAMILIES: tuple[str, ...] = ("accuracy", "coupling", "pacing", "cognitive", "scramble")

DEFAULT_FAMILY_WEIGHTS: dict[str, float] = {
    "accuracy": 1.15,
    "coupling": 1.35,
    "pacing": 1.15,
    "cognitive": 0.95,
    "scramble": 0.55,
}

# Runtime-overridable values (loaded from a fitted calibration JSON if present).
RISK_FEATURES: list[tuple[str, str, int, float, str]] = list(DEFAULT_RISK_FEATURES)
FAMILY_WEIGHTS: dict[str, float] = dict(DEFAULT_FAMILY_WEIGHTS)
GAME_CALIBRATION: dict[str, float] = {"midpoint": 0.52, "slope": 3.80}
ROLLING_CALIBRATION: dict[str, float] = {"midpoint": 0.69, "slope": 3.80}

DEFAULT_RISK_CONFIG_PATH = Path(__file__).resolve().parent / "risk_calibration.json"


def reset_risk_config() -> None:
    """Restore the shipped defaults (used by tests and refit tooling)."""
    RISK_FEATURES[:] = list(DEFAULT_RISK_FEATURES)
    FAMILY_WEIGHTS.clear()
    FAMILY_WEIGHTS.update(DEFAULT_FAMILY_WEIGHTS)
    GAME_CALIBRATION.update({"midpoint": 0.52, "slope": 3.80})
    ROLLING_CALIBRATION.update({"midpoint": 0.69, "slope": 3.80})


def apply_risk_config(config: dict[str, Any]) -> None:
    """Apply a fitted calibration JSON in place (keeps imported references live)."""
    feats = config.get("risk_features")
    if isinstance(feats, list) and feats:
        parsed: list[tuple[str, str, int, float, str]] = []
        for item in feats:
            if isinstance(item, dict):
                parsed.append((
                    str(item["key"]),
                    str(item["family"]),
                    int(item.get("direction", 1)),
                    float(item["weight"]),
                    str(item.get("label", item["key"])),
                ))
            elif isinstance(item, (list, tuple)) and len(item) >= 5:
                parsed.append((
                    str(item[0]), str(item[1]), int(item[2]),
                    float(item[3]), str(item[4]),
                ))
        if parsed:
            RISK_FEATURES[:] = parsed
    fw = config.get("family_weights")
    if isinstance(fw, dict) and fw:
        FAMILY_WEIGHTS.clear()
        FAMILY_WEIGHTS.update({str(k): float(v) for k, v in fw.items()})
    cal = config.get("calibration") or {}
    for key, target in (("game", GAME_CALIBRATION), ("rolling", ROLLING_CALIBRATION)):
        vals = cal.get(key) if isinstance(cal, dict) else None
        if isinstance(vals, dict):
            if vals.get("midpoint") is not None:
                target["midpoint"] = float(vals["midpoint"])
            if vals.get("slope") is not None:
                target["slope"] = float(vals["slope"])


def load_risk_config(path: Path | str | None = None) -> dict[str, Any] | None:
    """Load a fitted risk calibration from *path* (or env/default path)."""
    if path is None:
        path = os.environ.get("HCP_RISK_CALIBRATION") or str(DEFAULT_RISK_CONFIG_PATH)
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _load_runtime_risk_config() -> bool:
    cfg = load_risk_config()
    if cfg:
        apply_risk_config(cfg)
        return True
    return False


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
    # Additive per-game sufficient stats for window-pooled timing regressions
    timing_stats: dict[str, Any] = field(default_factory=dict)
    # Baseline prior moments for timing features (mean/within_std/between_std)
    timing_priors: dict[str, dict[str, float]] = field(default_factory=dict)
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
    timing_stats: dict[str, Any] | None = None,
    audited_at: float = 0.0,
) -> GameAuditResult:
    """Compute context-standardized residuals and single-game danger score (0-100)."""
    timing_priors: dict[str, dict[str, float]] = {}
    for fk in TIMING_FEATURE_KEYS:
        prior = expectation.features.get(fk)
        if prior is not None:
            timing_priors[fk] = {
                "mean": float(prior.mean),
                "within_std": float(prior.within_std),
                "between_std": float(prior.between_std),
            }
    timing_stats = dict(timing_stats or {})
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
            timing_stats=timing_stats,
            timing_priors=timing_priors,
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

    by_family: dict[str, list[tuple[float, float]]] = {fam: [] for fam in FAMILIES}
    tells: list[TellDetail] = []

    for fk, fam, direction, weight, label in RISK_FEATURES:
        actual = fk if fk in residuals else None
        if actual is None:
            fb = RISK_FEATURE_FALLBACKS.get(fk)
            if fb is not None and fb in residuals:
                actual = fb
                residuals[fk] = residuals[fb]
                bt_ratios[fk] = bt_ratios.get(fb, 0.22)
        if actual is None:
            continue
        z = residuals[actual]
        prior = expectation.features[actual]
        raw_anom = _directional_anomaly(z, direction, rolling=False)
        by_family[fam].append((raw_anom, weight))
        tells.append(
            TellDetail(
                feature=actual,
                label=label,
                family=fam,
                z=z,
                anomaly=round(raw_anom * weight, 3),
                value=features.get(actual),
                expected=round(prior.mean, 4),
            )
        )

    fam_scores: dict[str, float] = {}
    for fam, items in by_family.items():
        if not items:
            continue
        wsum = sum(w for _, w in items)
        fam_scores[fam] = round(sum(v * w for v, w in items) / max(wsum, 1e-9), 3)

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
    tw = sum(FAMILY_WEIGHTS.get(fam, 1.0) for fam in fam_scores)
    wmean = sum(fam_scores[fam] * FAMILY_WEIGHTS.get(fam, 1.0) for fam in fam_scores) / max(tw, 1e-9)
    # Sample-size shrinkage so a 12-move miniature doesn't spike purely from small-n noise.
    shrink = math.sqrt(n_moves / (n_moves + 12.0))
    raw_comp = shrink * (0.70 * wmean + 0.30 * rms_all)

    # Calibrated on single human games so median ~24 (Low), 85th pct ~49 (Watch),
    # 95th pct ~65 (Elevated, ~5% FPR), 99th pct ~82 (High).
    game_risk = _map_composite_to_0_100(raw_comp, midpoint=GAME_CALIBRATION["midpoint"], slope=GAME_CALIBRATION["slope"])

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
        timing_stats=timing_stats,
        timing_priors=timing_priors,
        audited_at=audited_at,
    )


_TIMING_GROUPS: dict[str, str] = {
    "timing_beta_policy_entropy": "policy_entropy",
    "timing_partial_policy_entropy": "policy_entropy",
    "timing_dr2_policy_entropy": "policy_entropy",
    "timing_beta_complexity": "complexity",
    "timing_partial_complexity": "complexity",
    "timing_hard_minus_easy": "hard_easy",
}


def window_feature_stats(
    window_audits: Sequence[GameAuditResult],
    feature_keys: Sequence[str] | None = None,
) -> tuple[int, dict[str, dict[str, Any]]]:
    """Per-feature rolling-window player-z statistics for *window_audits*.

    Shared by the runtime scorer and the risk-calibration refit so both use
    the exact same pooling/fallback/consistency-penalty arithmetic.
    """
    valid = [a for a in window_audits if a.status == "ok" and a.residuals]
    m_total = len(valid)
    if feature_keys is None:
        feature_keys = [fk for fk, *_ in RISK_FEATURES]
    timing_stats_list = [a.timing_stats for a in valid if a.timing_stats]
    pooled_timing: dict[str, float | None] = {}
    if timing_stats_list:
        pooled_timing = timing_effects_from_stats(sum_timing_stats(timing_stats_list))
    out: dict[str, dict[str, Any]] = {}
    for fk in feature_keys:
        pairs = [
            (a.residuals[fk], a.bt_ratios.get(fk, 0.22))
            for a in valid if fk in a.residuals
        ]
        if not pairs:
            fb = RISK_FEATURE_FALLBACKS.get(fk)
            if fb is not None:
                pairs = [
                    (a.residuals[fb], a.bt_ratios.get(fb, 0.22))
                    for a in valid if fb in a.residuals
                ]
        zs = [p[0] for p in pairs]
        m = len(zs)
        ratios: list[float] = [p[1] for p in pairs]
        mean_ratio = 0.22
        mean_z = 0.0
        if m > 0:
            mean_ratio = sum(ratios) / len(ratios) if ratios else 0.22
            mean_z = sum(zs) / m
        pooled_player_z: float | None = None
        if fk in _TIMING_GROUPS:
            group = _TIMING_GROUPS[fk]
            pv = pooled_timing.get(fk)
            contrib = [
                a for a in valid
                if fk in a.timing_priors
                and isinstance(a.timing_stats.get(group), dict)
            ]
            if pv is not None and contrib:
                weights: list[float] = []
                for a in contrib:
                    g = a.timing_stats.get(group)
                    if group == "hard_easy" and isinstance(g, dict):
                        w = float(int(g.get("nh", 0)) + int(g.get("nl", 0)))
                    elif isinstance(g, dict):
                        w = float(int(g.get("n", 0)))
                    else:
                        w = 1.0
                    weights.append(max(w, 1.0))
                wsum = sum(weights)
                mean = sum(w * a.timing_priors[fk]["mean"] for w, a in zip(weights, contrib)) / wsum
                within = sum(
                    w * a.timing_priors[fk]["within_std"] for w, a in zip(weights, contrib)
                ) / wsum
                between = sum(
                    w * a.timing_priors[fk]["between_std"] for w, a in zip(weights, contrib)
                ) / wsum
                if within > 1e-9:
                    ratio = between / within
                    pred_sd = math.sqrt(ratio * ratio + 1.0 / len(contrib))
                    pooled_player_z = ((float(pv) - mean) / within) / max(pred_sd, 1e-6)
        if pooled_player_z is not None:
            player_z = pooled_player_z
        else:
            if m == 0:
                continue
            pred_sd = math.sqrt(mean_ratio * mean_ratio + 1.0 / m)
            player_z = mean_z / max(pred_sd, 1e-6)
        low_var_penalty = 0.0
        if m >= 6:
            var_z = sum((x - mean_z) ** 2 for x in zs) / (m - 1)
            sd_z = math.sqrt(max(0.0, var_z))
            expected_within_sd = math.sqrt(max(0.25, 1.0 - mean_ratio * mean_ratio))
            ratio_sd = sd_z / expected_within_sd
            if ratio_sd < 0.58:
                low_var_penalty = (0.58 - ratio_sd) * math.sqrt(m / 6.0)
        out[fk] = {
            "player_z": player_z,
            "m": m,
            "mean_z": mean_z,
            "mean_ratio": mean_ratio,
            "zs": zs,
            "low_var_penalty": low_var_penalty,
        }
    return m_total, out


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

    m_total, stats_by_fk = window_feature_stats(
        valid, [fk for fk, *_ in RISK_FEATURES]
    )
    by_family: dict[str, list[tuple[float, float]]] = {fam: [] for fam in FAMILIES}
    tells: list[TellDetail] = []
    low_var_penalties: list[float] = []

    for fk, fam, direction, weight, label in RISK_FEATURES:
        st = stats_by_fk.get(fk)
        if st is None:
            continue
        player_z = st["player_z"]
        raw_anom = _directional_anomaly(player_z, direction, rolling=True)
        by_family[fam].append((raw_anom, weight))
        tells.append(
            TellDetail(
                feature=fk,
                label=label,
                family=fam,
                z=round(player_z, 2),
                anomaly=round(raw_anom * weight, 3),
            )
        )
        if st["low_var_penalty"] > 0.0:
            low_var_penalties.append(st["low_var_penalty"])

    fam_scores: dict[str, float] = {}
    for fam, items in by_family.items():
        if not items:
            continue
        wsum = sum(w for _, w in items)
        fam_scores[fam] = round(sum(v * w for v, w in items) / max(wsum, 1e-9), 3)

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
    tw = sum(FAMILY_WEIGHTS.get(fam, 1.0) for fam in fam_scores)
    wmean = sum(fam_scores[fam] * FAMILY_WEIGHTS.get(fam, 1.0) for fam in fam_scores) / max(tw, 1e-9)
    consistency_pen = round(min(0.85, sum(sorted(low_var_penalties, reverse=True)[:3]) * 0.45), 3)

    # Gentle warm-up shrinkage when fewer than 3 games exist in the pool so game #1
    # doesn't masquerade as a full multi-game account profile.
    warmup = math.sqrt(m_total / (m_total + 1.5))
    raw_comp = warmup * (0.75 * wmean + 0.25 * rms_all + 0.10 * consistency_pen)

    # Calibrated against cross-site labelled ban benchmarks (Lichess + Chess.com):
    # clean median ~26 (Low), 85th pct ~45 (Watch), 95th pct ~65 (Elevated, ~5% FPR),
    # 99th pct ~82 (High, ~1-2% FPR).
    rolling_risk = _map_composite_to_0_100(raw_comp, midpoint=ROLLING_CALIBRATION["midpoint"], slope=ROLLING_CALIBRATION["slope"])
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
    baseline_site: str | None = None,
    account: str = "",
    speed: str = "unknown",
    timing_stats: dict[str, Any] | None = None,
    audited_at: float = 0.0,
) -> GameAuditResult:
    exp = index.resolve(
        effective_tc=effective_tc,
        berserk_mode=berserk_mode,
        self_elo=self_elo,
        opp_elo=opp_elo,
        site=baseline_site or site,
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
        timing_stats=timing_stats,
        audited_at=audited_at,
    )


# Apply an optional fitted calibration file present next to the package.
_load_runtime_risk_config()
