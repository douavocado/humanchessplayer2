"""Refit danger_score weights and logistic calibration on labelled cheater data.

Fits the production risk model on one or more scored ban-benchmark cohorts
(``scored_accounts.json`` produced by ``ban_benchmark score --force`` after the
context index has been rebuilt with the current feature extractor).

Design:
  * Reuses the exact per-account feature pooling used by runtime scoring
    (``danger_score.window_feature_stats``) and the exact family/RMS/warmup
    composite arithmetic.
  * Fits non-negative feature weights and family weights with L2-regularised
    logistic regression anchored to the shipped priors (small/biased cohorts
    do not get to throw away the prior completely).
  * Fits both the rolling-window and single-game logistic midpoint/slope maps
    against the same labelled cohort.
  * Writes a JSON config consumed automatically by ``danger_score`` (default
    path ``cheat_detection/risk_calibration.json``, override via
    ``HCP_RISK_CALIBRATION``).  No source constants are edited by running it.

Run after rebuilding the context index and re-scoring benchmark cohorts:
    venv/bin/python -m cheat_detection.risk_fit \\
        --run-dir cheat_detection/runs/ban_benchmark_60plus0 \\
        --run-dir cheat_detection/runs/ban_benchmark_ultrabullet \\
        --out-config cheat_detection/risk_calibration.json \\
        --report-json cheat_detection/runs/risk_fit_report.json
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from . import danger_score
from .ban_benchmark import (
    _load_label_audit,
    _quantile,
    passes_same_tc_filter,
    pr_auc,
    roc_auc,
    tpr_at_fpr,
)
from .danger_score import (
    GameAuditResult,
    _directional_anomaly,
    _map_composite_to_0_100,
    window_feature_stats,
)


@dataclass
class FitAccount:
    cohort: str
    account_id: str
    username: str
    label: int
    site: str
    effective_tc: str
    audits: list[GameAuditResult]
    family_x: list[float]
    label_audit_status: str = ""


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z_arr = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_arr))


def _fit_logistic_nonneg(
    X: np.ndarray,
    y: np.ndarray,
    prior_weights: np.ndarray,
    *,
    l2: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Non-negative feature weights + unpenalised intercept via L-BFGS-B.

    Objective: mean logistic loss + l2 * mean((w - prior)^2).  The prior
    anchor keeps sparse/noisy cheat cohorts from creating extreme weights.
    Falls back to a simple gradient step if scipy is unavailable.
    """
    n, k = X.shape
    if n == 0 or k == 0 or len(set(y.tolist())) < 2:
        return prior_weights.copy(), 0.0
    prior = np.asarray(prior_weights, dtype=float)
    y = np.asarray(y, dtype=float)

    def obj(params: np.ndarray) -> float:
        a, w = params[0], params[1:]
        z = a + X @ w
        # stable log(1+exp(z)) - y*z
        log_loss = np.mean(np.logaddexp(0.0, z) - y * z)
        reg = float(l2) * float(np.mean((w - prior) ** 2))
        return float(log_loss + reg)

    def grad(params: np.ndarray) -> np.ndarray:
        a, w = params[0], params[1:]
        z = a + X @ w
        p = _sigmoid(z)
        dz = (p - y) / max(n, 1)
        ga = float(np.sum(dz))
        gw = X.T @ dz + (2.0 * float(l2) / max(k, 1)) * (w - prior)
        return np.concatenate(([ga], gw))

    x0 = np.concatenate(([0.0], prior.astype(float)))
    bounds = [(None, None)] + [(0.0, None)] * k
    try:
        from scipy.optimize import minimize

        res = minimize(
            obj, x0, jac=grad, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-10},
        )
        params = res.x if res.success or np.isfinite(res.fun) else x0
    except Exception:
        params = x0.copy()
        lr = 0.05
        for _ in range(400):
            g = grad(params)
            params = params - lr * g
            params[1:] = np.maximum(0.0, params[1:])
    return np.maximum(0.0, params[1:]), float(params[0])


def _fit_midpoint_slope(
    composites: Sequence[float],
    labels: Sequence[int],
    *,
    prior_midpoint: float,
    prior_slope: float,
    prior_l2: float = 0.002,
) -> dict[str, float]:
    """Fit the 0-100 logistic calibration map against binary labels."""
    xs = np.asarray([float(x) for x in composites], dtype=float)
    ys = np.asarray([int(y) for y in labels], dtype=float)
    if len(xs) == 0 or len(set(ys.tolist())) < 2:
        return {"midpoint": float(prior_midpoint), "slope": float(prior_slope)}
    eps = 1e-6

    def loss(params: np.ndarray) -> float:
        mid, slope = float(params[0]), float(params[1])
        if not (math.isfinite(mid) and math.isfinite(slope)):
            return 1e9
        raw = np.array([
            _map_composite_to_0_100(float(x), midpoint=mid, slope=slope) / 100.0
            for x in xs
        ])
        p = np.clip(raw, eps, 1.0 - eps)
        ll = -np.mean(ys * np.log(p) + (1.0 - ys) * np.log(1.0 - p))
        reg = prior_l2 * ((mid - prior_midpoint) ** 2 + (slope - prior_slope) ** 2)
        return float(ll + reg)

    try:
        from scipy.optimize import minimize

        res = minimize(
            loss,
            np.array([float(prior_midpoint), float(prior_slope)]),
            method="Nelder-Mead",
            options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-5},
        )
        if np.isfinite(res.fun):
            mid, slope = float(res.x[0]), float(res.x[1])
            mid = max(-3.0, min(4.0, mid))
            slope = max(0.3, min(20.0, slope))
            return {"midpoint": round(mid, 4), "slope": round(slope, 4)}
    except Exception:
        pass
    best = {"midpoint": float(prior_midpoint), "slope": float(prior_slope)}
    best_loss = loss(np.array([prior_midpoint, prior_slope]))
    for mid in np.linspace(0.0, 2.5, 26):
        for slope in (1.5, 2.5, 3.8, 5.0, 7.0, 10.0):
            v = loss(np.array([mid, slope]))
            if v < best_loss:
                best_loss = v
                best = {"midpoint": float(mid), "slope": float(slope)}
    return {k: round(v, 4) for k, v in best.items()}


def _load_cohort_accounts(
    run_dirs: Sequence[Path],
    *,
    window: int,
    min_games: int,
    label_filter: str,
    tc_min_share: float,
    on_log: Callable[[str], None] | None = None,
) -> list[FitAccount]:
    log = on_log or (lambda _m: None)
    accounts_out: list[FitAccount] = []
    seen_keys: set[tuple[str, str]] = set()
    for rd in run_dirs:
        rd = Path(rd)
        scored_path = rd / "scored_accounts.json"
        if not scored_path.is_file():
            log(f"Skipping {rd}: no scored_accounts.json")
            continue
        data = json.loads(scored_path.read_text(encoding="utf-8"))
        audit_entries = _load_label_audit(rd)
        all_accounts = [a for a in data.get("accounts", []) if a.get("title") != "BOT"]
        if label_filter == "same_tc":
            accounts = [
                a for a in all_accounts
                if int(a.get("label", 0)) == 0 or passes_same_tc_filter(a, tc_min_share)
            ]
        elif label_filter == "same_tc_both":
            accounts = [a for a in all_accounts if passes_same_tc_filter(a, tc_min_share)]
        else:
            accounts = list(all_accounts)
        kept = 0
        for acc in accounts:
            uname = str(acc.get("username", ""))
            status = str((audit_entries.get(uname.strip().lower()) or {}).get("status", ""))
            if int(acc.get("label", 0)) == 1 and status == "exclude_non_engine":
                continue
            key = (str(data.get("site", "")).lower(), uname.lower())
            if key in seen_keys:
                continue
            auds = [GameAuditResult.from_dict(d) for d in acc.get("audits", [])]
            if len(auds) < min_games:
                continue
            tail = auds[-window:]
            if not tail:
                continue
            seen_keys.add(key)
            accounts_out.append(FitAccount(
                cohort=rd.name,
                account_id=str(acc.get("id", uname)),
                username=uname,
                label=int(acc.get("label", 0)),
                site=str(data.get("site", "lichess")),
                effective_tc=str(data.get("tc", "")),
                audits=tail,
                family_x=[],
                label_audit_status=status,
            ))
            kept += 1
        log(f"Loaded {kept} usable accounts from {rd} (cohort {data.get('site')}/{data.get('tc')})")
    return accounts_out


def _feature_anomalies_for_account(
    account: FitAccount,
    features: Sequence[tuple[str, str, int, float, str]],
) -> tuple[np.ndarray, list[float], int]:
    keys = [fk for fk, *_ in features]
    m_total, stats = window_feature_stats(account.audits, keys)
    vals: list[float] = []
    var_penalties: list[float] = []
    for fk, fam, direction, weight, label in features:
        st = stats.get(fk)
        if st is None:
            vals.append(0.0)
            continue
        vals.append(_directional_anomaly(st["player_z"], direction, rolling=True))
        if st.get("low_var_penalty", 0.0) > 0.0:
            var_penalties.append(float(st["low_var_penalty"]))
    return np.asarray(vals, dtype=float), var_penalties, m_total


def _family_scores_from_anomalies(
    x: np.ndarray,
    feature_defs: Sequence[tuple[str, str, int, float, str]],
) -> dict[str, float]:
    by_fam: dict[str, list[tuple[float, float]]] = {}
    for val, (fk, fam, direction, weight, label) in zip(x, feature_defs):
        by_fam.setdefault(fam, []).append((float(val), float(weight)))
    out: dict[str, float] = {}
    for fam, items in by_fam.items():
        wsum = sum(w for _, w in items)
        out[fam] = sum(v * w for v, w in items) / max(wsum, 1e-9)
    return out


def _rolling_raw_composite(
    family_scores: dict[str, float],
    family_weights: dict[str, float],
    var_penalties: Sequence[float],
    m_total: int,
) -> float:
    if not family_scores:
        return 0.0
    fvals = list(family_scores.values())
    rms_all = math.sqrt(sum(v * v for v in fvals) / len(fvals))
    tw = sum(family_weights.get(fam, 1.0) for fam in family_scores)
    wmean = sum(
        family_scores[fam] * family_weights.get(fam, 1.0)
        for fam in family_scores
    ) / max(tw, 1e-9)
    consistency_pen = round(
        min(0.85, sum(sorted(var_penalties, reverse=True)[:3]) * 0.45), 3
    )
    warmup = math.sqrt(m_total / (m_total + 1.5)) if m_total > 0 else 0.0
    return warmup * (0.75 * wmean + 0.25 * rms_all + 0.10 * consistency_pen)


def _game_raw_composite(
    audit: GameAuditResult,
    feature_defs: Sequence[tuple[str, str, int, float, str]],
    family_weights: dict[str, float],
) -> float | None:
    if audit.status != "ok" or not audit.residuals:
        return None
    by_fam: dict[str, list[tuple[float, float]]] = {}
    for fk, fam, direction, weight, label in feature_defs:
        actual = fk if fk in audit.residuals else danger_score.RISK_FEATURE_FALLBACKS.get(fk)
        if actual is None or actual not in audit.residuals:
            continue
        val = _directional_anomaly(audit.residuals[actual], direction, rolling=False)
        by_fam.setdefault(fam, []).append((val, weight))
    if not by_fam:
        return None
    fam_scores: dict[str, float] = {}
    for fam, items in by_fam.items():
        wsum = sum(w for _, w in items)
        fam_scores[fam] = sum(v * w for v, w in items) / max(wsum, 1e-9)
    fvals = list(fam_scores.values())
    rms_all = math.sqrt(sum(v * v for v in fvals) / len(fvals))
    tw = sum(family_weights.get(fam, 1.0) for fam in fam_scores)
    wmean = sum(
        fam_scores[fam] * family_weights.get(fam, 1.0)
        for fam in fam_scores
    ) / max(tw, 1e-9)
    n_moves = max(int(audit.n_moves or 1), 1)
    shrink = math.sqrt(n_moves / (n_moves + 12.0))
    return shrink * (0.70 * wmean + 0.30 * rms_all)


def _risk_metrics(labels: Sequence[int], scores: Sequence[float]) -> dict[str, Any]:
    n_pos = int(sum(labels))
    return {
        "n_banned": n_pos,
        "n_clean": len(labels) - n_pos,
        "roc_auc": roc_auc(labels, scores),
        "pr_auc": pr_auc(labels, scores),
        "tpr_at_5pct_fpr": tpr_at_fpr(labels, scores, 0.05)[0],
        "tpr_at_1pct_fpr": tpr_at_fpr(labels, scores, 0.01)[0],
        "median_banned": _quantile([s for s, y in zip(scores, labels) if y == 1], 0.5),
        "median_clean": _quantile([s for s, y in zip(scores, labels) if y == 0], 0.5),
    }


def fit_risk_from_cohorts(
    run_dirs: Sequence[Path],
    *,
    window: int = 20,
    min_games: int = 10,
    label_filter: str = "same_tc",
    tc_min_share: float = 0.5,
    l2: float = 0.5,
    min_game_calibration_rows: int = 40,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fit risk weights + calibration and return the config/report dict."""
    log = on_log or (lambda _m: None)
    accounts = _load_cohort_accounts(
        run_dirs,
        window=window,
        min_games=min_games,
        label_filter=label_filter,
        tc_min_share=tc_min_share,
        on_log=log,
    )
    n_banned = sum(1 for a in accounts if a.label == 1)
    n_clean = len(accounts) - n_banned
    if n_banned < 2 or n_clean < 2:
        raise ValueError(
            f"Need at least 2 banned and 2 clean accounts to fit (got {n_banned} banned, {n_clean} clean)"
        )
    log(f"Fitting risk model on {len(accounts)} accounts ({n_banned} banned, {n_clean} clean)")
    # Fit from the shipped calibration defaults, not a previous fitted file.
    danger_score.reset_risk_config()

    prior_features = list(danger_score.RISK_FEATURES)
    prior_family_weights = dict(danger_score.FAMILY_WEIGHTS)
    prior_game_cal = dict(danger_score.GAME_CALIBRATION)
    prior_rolling_cal = dict(danger_score.ROLLING_CALIBRATION)

    X = []
    y = []
    var_penalties_list: list[list[float]] = []
    m_total_list: list[int] = []
    for acc in accounts:
        x, vp, m_total = _feature_anomalies_for_account(acc, prior_features)
        acc.family_x = x.tolist()
        X.append(x)
        y.append(acc.label)
        var_penalties_list.append(vp)
        m_total_list.append(m_total)
    X_arr = np.vstack(X) if X else np.zeros((0, len(prior_features)))
    y_arr = np.asarray(y, dtype=float)
    prior_w = np.asarray([w for _, _, _, w, _ in prior_features], dtype=float)
    fitted_w, _ = _fit_logistic_nonneg(X_arr, y_arr, prior_w, l2=l2)

    # Normalise each family's weights to the prior family mean (family score is
    # a ratio, so pure scaling cancels and only relative weights matter).
    feature_defs: list[tuple[str, str, int, float, str]] = []
    for fam in sorted({f[1] for f in prior_features}):
        idxs = [i for i, f in enumerate(prior_features) if f[1] == fam]
        if not idxs:
            continue
        prior_mean = float(np.mean([prior_features[i][3] for i in idxs]))
        fam_w = fitted_w[idxs]
        mean_w = float(np.mean(fam_w)) if len(fam_w) else 0.0
        if mean_w <= 1e-9:
            fam_w = np.asarray([prior_features[i][3] for i in idxs], dtype=float)
            mean_w = float(np.mean(fam_w))
        fam_w = fam_w * (prior_mean / max(mean_w, 1e-9))
        for j, i in enumerate(idxs):
            key, fam_name, direction, _old_w, label = prior_features[i]
            feature_defs.append((key, fam_name, direction, float(fam_w[j]), label))
    # Preserve original feature order.
    order = {f[0]: i for i, f in enumerate(prior_features)}
    feature_defs.sort(key=lambda f: order.get(f[0], 1e9))

    # Family scores for the fitted feature weights.
    fam_names = sorted({f[1] for f in feature_defs})
    fam_rows = []
    for acc in accounts:
        fs = _family_scores_from_anomalies(np.asarray(acc.family_x), feature_defs)
        fam_rows.append([fs.get(fam, 0.0) for fam in fam_names])
    F = np.asarray(fam_rows, dtype=float)
    prior_fw = np.asarray([prior_family_weights.get(fam, 1.0) for fam in fam_names], dtype=float)
    fitted_fw, _ = _fit_logistic_nonneg(F, y_arr, prior_fw, l2=l2)
    mean_prior_fw = float(np.mean(prior_fw)) if len(prior_fw) else 1.0
    mean_fitted_fw = float(np.mean(fitted_fw)) if len(fitted_fw) else 0.0
    if mean_fitted_fw <= 1e-9:
        fitted_fw = prior_fw.copy()
        mean_fitted_fw = mean_prior_fw
    fitted_fw = fitted_fw * (mean_prior_fw / max(mean_fitted_fw, 1e-9))
    family_weights = {fam: float(w) for fam, w in zip(fam_names, fitted_fw)}

    # Rolling composites under fitted weights + fit rolling calibration.
    rolling_composites: list[float] = []
    for acc, vp, m_total in zip(accounts, var_penalties_list, m_total_list):
        fs = _family_scores_from_anomalies(np.asarray(acc.family_x), feature_defs)
        rolling_composites.append(
            _rolling_raw_composite(fs, family_weights, vp, m_total)
        )
    rolling_cal = _fit_midpoint_slope(
        rolling_composites, y,
        prior_midpoint=prior_rolling_cal["midpoint"],
        prior_slope=prior_rolling_cal["slope"],
    )

    # Single-game composites from the tail audits of the same labelled accounts.
    game_rows: list[tuple[float, int]] = []
    for acc in accounts:
        for aud in acc.audits:
            comp = _game_raw_composite(aud, feature_defs, family_weights)
            if comp is not None:
                game_rows.append((comp, acc.label))
    game_cal = dict(prior_game_cal)
    if len(game_rows) >= min_game_calibration_rows and len({lbl for _, lbl in game_rows}) >= 2:
        game_cal = _fit_midpoint_slope(
            [c for c, _ in game_rows], [lbl for _, lbl in game_rows],
            prior_midpoint=prior_game_cal["midpoint"],
            prior_slope=prior_game_cal["slope"],
        )
        log(f"Fitted game calibration on {len(game_rows)} game audits")
    else:
        log(f"Kept prior game calibration (only {len(game_rows)} eligible game audits)")

    config = {
        "version": 1,
        "fitted_on": {
            "cohorts": [str(p) for p in run_dirs],
            "n_accounts": len(accounts),
            "n_banned": n_banned,
            "n_clean": n_clean,
            "window": window,
            "min_games": min_games,
            "label_filter": label_filter,
            "tc_min_share": tc_min_share,
            "l2": l2,
        },
        "risk_features": [
            {
                "key": key,
                "family": fam,
                "direction": direction,
                "weight": round(weight, 6),
                "label": label,
            }
            for key, fam, direction, weight, label in feature_defs
        ],
        "family_weights": {k: round(v, 6) for k, v in family_weights.items()},
        "calibration": {"game": game_cal, "rolling": rolling_cal},
    }

    # Before/after metrics on the training cohort (useful sanity check; not a
    # held-out estimate when only one cohort is used).
    before_scores: list[float] = []
    after_scores: list[float] = []
    for i, acc in enumerate(accounts):
        old_snap = danger_score.compute_window_risk(
            acc.audits, game_id=acc.account_id, window_target=window
        )
        before_scores.append(float(old_snap.rolling_risk) if old_snap.rolling_risk is not None else 0.0)
        fs = _family_scores_from_anomalies(np.asarray(acc.family_x), feature_defs)
        raw = _rolling_raw_composite(
            fs, family_weights, var_penalties_list[i], m_total_list[i],
        )
        after_scores.append(
            _map_composite_to_0_100(
                raw,
                midpoint=rolling_cal["midpoint"],
                slope=rolling_cal["slope"],
            )
        )
    report = {
        "fit": config,
        "metrics_before": _risk_metrics(y, before_scores),
        "metrics_after_in_sample": _risk_metrics(y, after_scores),
        "game_audits_for_calibration": len(game_rows),
    }
    return report


def save_risk_config(config: dict[str, Any], path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def run_refit_from_args(args: argparse.Namespace) -> int:
    report = fit_risk_from_cohorts(
        [Path(p) for p in args.run_dir],
        window=args.window,
        min_games=args.min_games,
        label_filter=args.label_filter,
        tc_min_share=args.tc_min_share,
        l2=args.l2,
        min_game_calibration_rows=args.min_game_calibration_rows,
        on_log=print,
    )
    save_risk_config(report["fit"], Path(args.out_config))
    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    mb = report["metrics_before"]
    ma = report["metrics_after_in_sample"]
    print(
        f"Risk fit written -> {args.out_config}\n"
        f"  before: AUC={mb['roc_auc']} TPR@5%={mb['tpr_at_5pct_fpr']} TPR@1%={mb['tpr_at_1pct_fpr']}\n"
        f"  after:  AUC={ma['roc_auc']} TPR@5%={ma['tpr_at_5pct_fpr']} TPR@1%={ma['tpr_at_1pct_fpr']}\n"
        f"  (in-sample training metrics; run ban_benchmark eval for held-out evaluation)"
    )
    return 0


def add_risk_fit_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-dir", action="append", required=True,
                   help="one or more scored ban-benchmark cohort directories (scored_accounts.json)")
    p.add_argument("--out-config", default="cheat_detection/risk_calibration.json",
                   help="where to write the fitted risk calibration JSON")
    p.add_argument("--report-json", default=None,
                   help="optional path for the full before/after fit report JSON")
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--min-games", type=int, default=10)
    p.add_argument("--label-filter", choices=["same_tc", "same_tc_both", "all"], default="same_tc")
    p.add_argument("--tc-min-share", type=float, default=0.5)
    p.add_argument("--l2", type=float, default=0.5,
                   help="L2 anchor strength toward the shipped feature weights (default 0.5)")
    p.add_argument("--min-game-calibration-rows", type=int, default=40)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_risk_fit_args(ap)
    args = ap.parse_args(argv)
    return run_refit_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
