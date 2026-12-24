"""Supervised benchmark of danger_score against banned vs clean chess accounts.

Evaluates the production context-conditioned rolling risk scorer
(``danger_score.score_game_against_index`` + ``compute_window_risk``) on
labelled account windows (last X games):
  - Positives: accounts flagged ``tosViolation`` on Lichess (or
    ``closed:fair_play_violations`` on Chess.com).
  - Negatives: rating-matched active accounts with established histories.

Subcommands:
    build-lichess          Select a rating-matched cohort and cache each account's PGNs.
    build-chesscom         Discover a Chess.com fair_play_violations cohort and cache PGNs.
    build-baseline-lichess Fetch an independent clean Lichess 0.01s baseline cohort.
    build-baseline-chesscom Fetch an independent clean Chess.com baseline cohort.
    enrich-tc-stats        Attach per-account TC game counts and bullet share to a manifest.
    extract-baseline-units Extract IndexedUnits from an independent baseline manifest.
    rebuild-index          Remove eval accounts and replace site baselines in the index.
    score                  Run Stockfish + ContextBaselineIndex scoring in parallel.
    eval                   Compute ROC-AUC, PR-AUC, TPR@FPR (+ bootstrap CIs),
                           label-filter metrics, per-family/per-feature AUCs, and error audit.

Usage:
    venv/bin/python -m cheat_detection.ban_benchmark build-lichess \\
        --status-json cheat_detection/runs/ban_benchmark/lichess_user_status.json \\
        --out-dir cheat_detection/runs/ban_benchmark --tc 60+0 --min-rating 2200

    venv/bin/python -m cheat_detection.ban_benchmark score \\
        --out-dir cheat_detection/runs/ban_benchmark --workers 10

    venv/bin/python -m cheat_detection.ban_benchmark eval \\
        --out-dir cheat_detection/runs/ban_benchmark --windows 5 10 15 20

Benchmark integrity rules:
  - Clean accounts used to build the context baseline must be disjoint from the
    accounts evaluated. Eval manifests carry a ``bullet_share`` (fraction of
    standard games in the evaluated TC) so positives that likely cheated in
    another time control can be excluded from the primary evaluation.
  - ``eval`` refuses to run if any evaluated account appears in the baseline
    store (override only for debugging with ``--allow-baseline-overlap``).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing as mp
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from .auto_audit import _extract_side_features
from .config import AnalysisConfig
from .context_index import (
    DEFAULT_INDEX_PATH,
    DEFAULT_UNITS_STORE,
    ContextBaselineIndex,
    IndexedUnit,
    build_index_from_units,
    load_units_store,
    normalize_effective_tc,
)
from .danger_score import (
    FAMILIES,
    RISK_FEATURES,
    GameAuditResult,
    compute_window_risk,
    score_game_against_index,
)
from .engine_analysis import EngineAnalyzer, open_cache_db
from .features import FEATURE_KEYS
from .fetch_chesscom import _http_get_json as _cc_get_json
from .fetch_chesscom import fetch_chesscom_user_games
from .fetch_lichess import fetch_user_games, parse_time_control
from .pgn_loader import parse_game

# ---------------------------------------------------------------------------
# Metrics (pure Python, zero extra dependencies)
# ---------------------------------------------------------------------------


def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Exact Mann-Whitney U ROC-AUC with average-rank tie handling."""
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels) if s is not None and not math.isnan(s)]
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs.sort(key=lambda p: p[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def pr_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Average Precision (step-function area under Precision-Recall curve)."""
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels) if s is not None and not math.isnan(s)]
    n_pos = sum(1 for _, y in pairs if y == 1)
    if n_pos == 0 or len(pairs) == n_pos:
        return None
    pairs.sort(key=lambda p: p[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        for k in range(i, j):
            if pairs[k][1] == 1:
                tp += 1
            else:
                fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def tpr_at_fpr(
    labels: Sequence[int],
    scores: Sequence[float],
    target_fpr: float,
) -> tuple[float | None, float | None, float | None]:
    """Return (tpr, actual_fpr, threshold) at the highest TPR with FPR <= target_fpr."""
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels) if s is not None and not math.isnan(s)]
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None, None, None
    # Unique candidate thresholds from high to low
    thresholds = sorted({s for s, _ in pairs}, reverse=True)
    best_tpr = 0.0
    best_fpr = 0.0
    best_thr = thresholds[0] + 1e-6
    for thr in thresholds:
        tp = sum(1 for s, y in pairs if y == 1 and s >= thr)
        fp = sum(1 for s, y in pairs if y == 0 and s >= thr)
        fpr = fp / n_neg
        tpr = tp / n_pos
        if fpr <= target_fpr + 1e-12 and tpr >= best_tpr:
            best_tpr = tpr
            best_fpr = fpr
            best_thr = thr
    return best_tpr, best_fpr, best_thr


def operating_point(
    labels: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> dict[str, float]:
    """Compute sensitivity, specificity, precision, recall, F1, and Bayes precision."""
    tp = fp = tn = fn = 0
    for s, y in zip(scores, labels):
        if s is None or math.isnan(s):
            continue
        pred = 1 if s >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    fpr = fp / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2.0 * prec * tpr / max(prec + tpr, 1e-12)

    def _bayes_prec(pi: float) -> float:
        num = tpr * pi
        den = num + fpr * (1.0 - pi)
        return num / den if den > 0 else 0.0

    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": tpr,
        "specificity": tnr,
        "fpr": fpr,
        "precision": prec,
        "f1": f1,
        "prec_at_5pct": _bayes_prec(0.05),
        "prec_at_1pct": _bayes_prec(0.01),
    }


def bootstrap_ci(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, list[float] | None]:
    """Stratified bootstrap 95% CIs for account-level primary metrics.

    Positives and negatives are resampled separately so every resample has
    both classes; therefore the interval does not depend on random draw luck
    producing a degenerate fold.
    """
    pairs = [(int(y), float(s)) for y, s in zip(labels, scores) if s is not None and not math.isnan(s)]
    pos = [p for p in pairs if p[0] == 1]
    neg = [p for p in pairs if p[0] == 0]
    if not pos or not neg or n_boot <= 0:
        return {
            "roc_auc": None,
            "pr_auc": None,
            "tpr_at_5pct_fpr": None,
            "tpr_at_1pct_fpr": None,
        }
    rng = random.Random(seed)
    vals: dict[str, list[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "tpr_at_5pct_fpr": [],
        "tpr_at_1pct_fpr": [],
    }
    for _ in range(n_boot):
        sample = [pos[rng.randrange(len(pos))] for _ in range(len(pos))]
        sample += [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        ys = [p[0] for p in sample]
        ss = [p[1] for p in sample]
        rauc = roc_auc(ys, ss)
        pauc = pr_auc(ys, ss)
        t5, _, _ = tpr_at_fpr(ys, ss, 0.05)
        t1, _, _ = tpr_at_fpr(ys, ss, 0.01)
        if rauc is not None:
            vals["roc_auc"].append(rauc)
        if pauc is not None:
            vals["pr_auc"].append(pauc)
        if t5 is not None:
            vals["tpr_at_5pct_fpr"].append(t5)
        if t1 is not None:
            vals["tpr_at_1pct_fpr"].append(t1)
    out: dict[str, list[float] | None] = {}
    for k, v in vals.items():
        out[k] = [_quantile(v, 0.025), _quantile(v, 0.975)] if v else None
    return out


def compute_bullet_share(perf_games: dict[str, int], site: str) -> float | None:
    """Fraction of a player's standard games that are 60+0-compatible bullet.

    Lichess perf keys are ``bullet/blitz/rapid/classical/correspondence``;
    Chess.com keys are ``chess_bullet/chess_blitz/chess_rapid/chess_daily``.
    Other variants and puzzles are excluded.
    """
    if not perf_games:
        return None
    if site == "chess_com":
        keys = ("chess_bullet", "chess_blitz", "chess_rapid", "chess_daily")
        bullet_key = "chess_bullet"
    else:
        keys = ("bullet", "blitz", "rapid", "classical", "correspondence")
        bullet_key = "bullet"
    total = sum(int(perf_games.get(k) or 0) for k in keys)
    if total <= 0:
        return None
    return float(int(perf_games.get(bullet_key) or 0)) / float(total)


def passes_same_tc_filter(account: dict[str, Any], min_share: float = 0.5) -> bool:
    """True if an account's play is bullet-primary (or lacks TC metadata)."""
    share = account.get("bullet_share")
    if share is None:
        return True
    try:
        return float(share) >= float(min_share)
    except (TypeError, ValueError):
        return False


def select_baseline_clean_accounts(
    candidates: Sequence[dict[str, Any]],
    *,
    excluded_usernames: set[str],
    eval_clean_ratings: Sequence[int],
    n_clean: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Rating-stratified clean baseline sample excluding every eval account."""
    excluded = {u.strip().lower() for u in excluded_usernames if u}
    pool = [
        c for c in candidates
        if str(c.get("username") or c.get("name") or "").strip().lower() not in excluded
        and str(c.get("id") or "").strip().lower() not in excluded
    ]
    rng = random.Random(seed)
    by_bucket: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for c in pool:
        r = c.get("rating")
        if r is None:
            continue
        by_bucket[int(r) // 100 * 100].append(c)
    for blist in by_bucket.values():
        blist.sort(key=lambda c: str(c.get("username") or c.get("name") or ""))
        rng.shuffle(blist)

    target_buckets: dict[int, int] = defaultdict(int)
    if eval_clean_ratings:
        for r in eval_clean_ratings:
            if r is not None:
                target_buckets[int(r) // 100 * 100] += 1
    else:
        for b in by_bucket:
            target_buckets[b] = 1

    quotas: dict[int, int] = {}
    remaining = int(n_clean)
    buckets = sorted(target_buckets)
    total_eval = max(sum(target_buckets.values()), 1)
    for i, b in enumerate(buckets):
        left_buckets = max(1, len(buckets) - i)
        if remaining <= 0:
            quotas[b] = 0
            continue
        raw = round(n_clean * target_buckets[b] / total_eval)
        q = max(1, min(raw, remaining - (left_buckets - 1)))
        q = min(q, remaining)
        quotas[b] = max(0, q)
        remaining -= quotas[b]

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for b in buckets:
        take = quotas.get(b, 0)
        for c in by_bucket.get(b, [])[:take]:
            cid = str(c.get("id") or c.get("username") or c.get("name") or "").lower()
            if cid not in used_ids:
                selected.append(c)
                used_ids.add(cid)
    if len(selected) < n_clean:
        leftovers = [
            c for bs in by_bucket.values() for c in bs
            if str(c.get("id") or c.get("username") or c.get("name") or "").lower() not in used_ids
        ]
        rng.shuffle(leftovers)
        for c in leftovers[: n_clean - len(selected)]:
            selected.append(c)
            used_ids.add(str(c.get("id") or c.get("username") or c.get("name") or "").lower())
    elif len(selected) > n_clean:
        rng.shuffle(selected)
        selected = selected[:n_clean]
    return selected


def baseline_leakage_overlap(
    scored_accounts: Sequence[dict[str, Any]],
    *,
    units_path: Path = DEFAULT_UNITS_STORE,
    units: Sequence[IndexedUnit] | None = None,
) -> list[str]:
    """Return eval usernames that also appear as players in the baseline store."""
    if units is None:
        units = load_units_store(Path(units_path))
    baseline_players = {str(u.player).strip().lower() for u in units if u.player}
    eval_players = {
        str(a.get("username") or a.get("id") or "").strip().lower()
        for a in scored_accounts
        if a.get("username") or a.get("id")
    }
    return sorted(eval_players & baseline_players)


def _quantile(vals: Sequence[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


# ---------------------------------------------------------------------------
# Cohort builder (Lichess)
# ---------------------------------------------------------------------------


def _rating_bucket(rating: int) -> int:
    return (int(rating) // 100) * 100


def build_lichess_cohort(
    *,
    status_json: Path,
    out_dir: Path,
    tc: str = "60+0",
    perf_type: str = "bullet",
    min_rating: int = 2200,
    min_banned_games: int = 20,
    min_clean_games: int = 200,
    n_clean: int = 120,
    fetch_max: int = 40,
    seed: int = 42,
    sleep_secs: float = 0.6,
) -> Path:
    """Select rating-matched tosViolation vs clean accounts and cache their PGNs."""
    with open(status_json, encoding="utf-8") as fh:
        users: dict[str, dict[str, Any]] = json.load(fh)

    rating_key = f"{perf_type}_rating"
    games_key = f"{perf_type}_games"

    banned_pool = [
        u for u in users.values()
        if u.get("tosViolation")
        and u.get("title") != "BOT"
        and (u.get(rating_key) or 0) >= min_rating
        and (u.get(games_key) or 0) >= min_banned_games
    ]
    clean_pool = [
        u for u in users.values()
        if not u.get("tosViolation")
        and not u.get("disabled")
        and u.get("title") != "BOT"
        and (u.get(rating_key) or 0) >= min_rating
        and (u.get(games_key) or 0) >= min_clean_games
    ]

    # Stratify clean sampling to match banned rating buckets (100-Elo bins)
    rng = random.Random(seed)
    banned_buckets: dict[int, int] = defaultdict(int)
    for u in banned_pool:
        banned_buckets[_rating_bucket(u[rating_key])] += 1

    clean_by_bucket: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for u in clean_pool:
        clean_by_bucket[_rating_bucket(u[rating_key])].append(u)
    for bucket_list in clean_by_bucket.values():
        rng.shuffle(bucket_list)

    selected_clean: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    total_banned = max(len(banned_pool), 1)
    for bkt, cnt in sorted(banned_buckets.items()):
        want = max(1, round(n_clean * cnt / total_banned))
        avail = clean_by_bucket.get(bkt, [])
        take = avail[:want]
        for u in take:
            selected_clean.append(u)
            used_ids.add(u["id"])

    # Top up or trim to exact n_clean from remaining clean pool
    if len(selected_clean) < n_clean:
        rem = [u for u in clean_pool if u["id"] not in used_ids]
        rng.shuffle(rem)
        selected_clean.extend(rem[: n_clean - len(selected_clean)])
    elif len(selected_clean) > n_clean:
        rng.shuffle(selected_clean)
        selected_clean = selected_clean[:n_clean]

    pgn_dir = out_dir / "pgns" / "lichess"
    pgn_dir.mkdir(parents=True, exist_ok=True)

    cohort = [(u, 1) for u in banned_pool] + [(u, 0) for u in selected_clean]
    print(
        f"Cohort: {len(banned_pool)} tosViolation + {len(selected_clean)} clean "
        f"(perf={perf_type}, tc={tc}, min_rating={min_rating})"
    )

    manifest_entries: list[dict[str, Any]] = []
    fetched_new = 0
    for idx, (u, label) in enumerate(cohort, 1):
        uname = u["username"]
        pgn_path = pgn_dir / f"{u['id']}.pgn"
        if not pgn_path.is_file() or pgn_path.stat().st_size == 0:
            for attempt in range(3):
                try:
                    n_written = fetch_user_games(
                        uname,
                        str(pgn_path),
                        max_games=fetch_max,
                        perf_type=perf_type,
                        rated=True,
                        clocks=True,
                        time_control=tc,
                    )
                    fetched_new += 1
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 429:
                        wait = 15 * (attempt + 1)
                        print(f"  [429] rate-limited on {uname}, sleeping {wait}s...")
                        time.sleep(wait)
                    elif e.code in (404, 410):
                        n_written = 0
                        break
                    else:
                        raise
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"  [retry {attempt+1}] {uname}: {e}")
                    time.sleep(5)
            else:
                n_written = 0
            if fetched_new % 10 == 0:
                print(f"  [{idx}/{len(cohort)}] cached {uname} ({'BAN' if label else 'CLN'}): {n_written} games")
            time.sleep(sleep_secs)
        manifest_entries.append({
            "id": u["id"],
            "username": uname,
            "site": "lichess",
            "label": label,
            "rating": u.get(rating_key),
            "total_games": u.get(games_key),
            "title": u.get("title"),
            "disabled": bool(u.get("disabled")),
            "tc": tc,
            "perf_type": perf_type,
            "pgn_path": str(pgn_path),
        })

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "site": "lichess",
                "tc": tc,
                "perf_type": perf_type,
                "min_rating": min_rating,
                "accounts": manifest_entries,
            },
            fh,
            indent=2,
        )
    print(f"Wrote manifest ({len(manifest_entries)} accounts, {fetched_new} newly fetched) -> {manifest_path}")
    return manifest_path


# ---------------------------------------------------------------------------
# Cohort builder (Chess.com: closed:fair_play_violations vs active)
# ---------------------------------------------------------------------------


def _cc_get_json_retry(url: str, retries: int = 3) -> dict[str, Any] | None:
    for attempt in range(retries):
        try:
            return _cc_get_json(url, timeout=30)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(5 * (attempt + 1))
            elif e.code in (404, 410):
                return None
            else:
                time.sleep(2 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ValueError):
            time.sleep(2 * (attempt + 1))
    return None


def _discover_chesscom_candidates(
    *,
    min_rating: int,
    max_rating: int,
    tc: str,
    scan_limit: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Crawl Chess.com bullet archives (2 hops from leaderboard) for 2200+ players."""
    target_tc = parse_time_control(tc)
    lb = _cc_get_json_retry("https://api.chess.com/pub/leaderboards") or {}
    seeds = [p["username"].lower() for p in lb.get("live_bullet", []) if p.get("username")]
    rng = random.Random(seed)
    rng.shuffle(seeds)

    candidates: dict[str, dict[str, Any]] = {}
    crawled_seeds: set[str] = set()
    queue: list[str] = list(seeds[:25])

    def _matches_tc(raw_tc: str) -> bool:
        s = (raw_tc or "").strip()
        if not s or "/" in s:
            return False
        try:
            return parse_time_control(s) == target_tc
        except ValueError:
            return False

    while queue and len(candidates) < scan_limit:
        seed_u = queue.pop(0)
        if seed_u in crawled_seeds:
            continue
        crawled_seeds.add(seed_u)
        arch_data = _cc_get_json_retry(
            f"https://api.chess.com/pub/player/{urllib.parse.quote(seed_u)}/games/archives"
        )
        if not arch_data:
            continue
        archives = list(arch_data.get("archives") or [])
        # Skip the very latest month so fair-play bans have had time to land; take up to 3 prior months
        older = archives[-5:-1] if len(archives) >= 2 else archives
        for arch_url in reversed(older):
            if len(candidates) >= scan_limit:
                break
            gdata = _cc_get_json_retry(arch_url)
            if not gdata:
                continue
            for g in gdata.get("games") or []:
                if not g.get("rated") or g.get("rules") != "chess":
                    continue
                if g.get("time_class") != "bullet" or not _matches_tc(g.get("time_control", "")):
                    continue
                for side_key in ("white", "black"):
                    side = g.get(side_key) or {}
                    u = (side.get("username") or "").strip()
                    r = side.get("rating")
                    if not u or r is None:
                        continue
                    ul = u.lower()
                    if min_rating <= int(r) <= max_rating:
                        prev = candidates.get(ul)
                        if prev is None:
                            candidates[ul] = {"id": ul, "username": u, "rating": int(r), "seen_games": 1}
                        else:
                            prev["seen_games"] += 1
                            prev["rating"] = max(prev["rating"], int(r))
            time.sleep(0.15)
        # If leaderboard seeds run dry, enqueue mid-band opponents (2200-2750) to expand pool
        if not queue and len(candidates) < scan_limit:
            next_hop = [
                u["id"] for u in candidates.values()
                if u["id"] not in crawled_seeds and min_rating <= u["rating"] <= 2750
            ]
            rng.shuffle(next_hop)
            queue.extend(next_hop[:30])
        if len(crawled_seeds) % 10 == 0:
            print(f"  Crawled {len(crawled_seeds)} seed accounts -> {len(candidates)} candidates so far...")

    print(f"Discovered {len(candidates)} Chess.com candidates ({min_rating}-{max_rating} {tc})")
    return candidates


def build_chesscom_cohort(
    *,
    out_dir: Path,
    tc: str = "60+0",
    perf_type: str = "bullet",
    min_rating: int = 2200,
    max_rating: int = 3100,
    scan_limit: int = 1800,
    n_clean: int = 120,
    fetch_max: int = 40,
    seed: int = 42,
    status_workers: int = 6,
) -> Path:
    """Discover Chess.com closed:fair_play_violations + rating-matched active accounts and cache PGNs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "chesscom_user_status.json"

    status_map: dict[str, dict[str, Any]] = {}
    if status_path.is_file():
        with open(status_path, encoding="utf-8") as fh:
            status_map = json.load(fh)

    if len(status_map) < scan_limit:
        candidates = _discover_chesscom_candidates(
            min_rating=min_rating,
            max_rating=max_rating,
            tc=tc,
            scan_limit=scan_limit,
            seed=seed,
        )
        to_check = [c for uid, c in candidates.items() if uid not in status_map]
        print(f"Querying Chess.com profiles for {len(to_check)} candidates ({len(status_map)} cached)...")

        def _check_one(c: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
            url = f"https://api.chess.com/pub/player/{urllib.parse.quote(c['id'])}"
            prof = _cc_get_json_retry(url)
            if not prof:
                return c["id"], None
            return c["id"], {
                "id": c["id"],
                "username": prof.get("username") or c["username"],
                "status": prof.get("status", ""),
                "title": prof.get("title"),
                "joined": prof.get("joined"),
                "last_online": prof.get("last_online"),
                "rating": c["rating"],
                "seen_games": c["seen_games"],
            }

        done = 0
        with ThreadPoolExecutor(max_workers=status_workers) as ex:
            futs = [ex.submit(_check_one, c) for c in to_check]
            for fut in as_completed(futs):
                uid, info = fut.result()
                if info is not None:
                    status_map[uid] = info
                done += 1
                if done % 200 == 0:
                    fp_cnt = sum(1 for v in status_map.values() if v.get("status") == "closed:fair_play_violations")
                    print(f"  [{done}/{len(to_check)}] checked; fair_play bans found so far: {fp_cnt}")

        with open(status_path, "w", encoding="utf-8") as fh:
            json.dump(status_map, fh, indent=2)

    banned_pool = [
        u for u in status_map.values()
        if u.get("status") == "closed:fair_play_violations"
        and (u.get("rating") or 0) >= min_rating
    ]
    clean_pool = [
        u for u in status_map.values()
        if u.get("status") in ("basic", "premium")
        and (u.get("rating") or 0) >= min_rating
    ]

    rng = random.Random(seed)
    banned_buckets: dict[int, int] = defaultdict(int)
    for u in banned_pool:
        banned_buckets[_rating_bucket(u["rating"])] += 1

    clean_by_bucket: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for u in clean_pool:
        clean_by_bucket[_rating_bucket(u["rating"])].append(u)
    for blist in clean_by_bucket.values():
        rng.shuffle(blist)

    target_clean = min(n_clean, max(len(banned_pool) * 2, 60)) if banned_pool else n_clean
    selected_clean: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    total_banned = max(len(banned_pool), 1)
    for bkt, cnt in sorted(banned_buckets.items()):
        want = max(1, round(target_clean * cnt / total_banned))
        for u in clean_by_bucket.get(bkt, [])[:want]:
            selected_clean.append(u)
            used_ids.add(u["id"])
    if len(selected_clean) < target_clean:
        rem = [u for u in clean_pool if u["id"] not in used_ids]
        rng.shuffle(rem)
        selected_clean.extend(rem[: target_clean - len(selected_clean)])
    elif len(selected_clean) > target_clean:
        rng.shuffle(selected_clean)
        selected_clean = selected_clean[:target_clean]

    pgn_dir = out_dir / "pgns" / "chess_com"
    pgn_dir.mkdir(parents=True, exist_ok=True)
    cohort = [(u, 1) for u in banned_pool] + [(u, 0) for u in selected_clean]
    print(
        f"Chess.com cohort: {len(banned_pool)} fair_play_violations + {len(selected_clean)} active clean "
        f"(total profiled={len(status_map)}, tc={tc})"
    )

    manifest_entries: list[dict[str, Any]] = []
    fetched_new = 0
    for idx, (u, label) in enumerate(cohort, 1):
        uname = u["username"]
        pgn_path = pgn_dir / f"{u['id']}.pgn"
        if not pgn_path.is_file() or pgn_path.stat().st_size == 0:
            try:
                n_written = fetch_chesscom_user_games(
                    uname,
                    str(pgn_path),
                    max_games=fetch_max,
                    perf_type=perf_type,
                    rated=True,
                    time_control=tc,
                )
                fetched_new += 1
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as e:
                print(f"  [err] {uname}: {e}")
                n_written = 0
            if fetched_new % 10 == 0 and fetched_new > 0:
                print(f"  [{idx}/{len(cohort)}] cached {uname} ({'BAN' if label else 'CLN'}): {n_written} games")
            time.sleep(0.2)
        manifest_entries.append({
            "id": u["id"],
            "username": uname,
            "site": "chess_com",
            "label": label,
            "rating": u.get("rating"),
            "status": u.get("status"),
            "title": u.get("title"),
            "tc": tc,
            "perf_type": perf_type,
            "pgn_path": str(pgn_path),
        })

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "site": "chess_com",
                "tc": tc,
                "perf_type": perf_type,
                "min_rating": min_rating,
                "accounts": manifest_entries,
            },
            fh,
            indent=2,
        )
    print(f"Wrote Chess.com manifest ({len(manifest_entries)} accounts, {fetched_new} newly fetched) -> {manifest_path}")
    return manifest_path


# ---------------------------------------------------------------------------
# Independent clean baseline cohorts + TC-stats label hygiene
# ---------------------------------------------------------------------------


def _fetch_lichess_perf_games(username: str) -> dict[str, int]:
    url = f"https://lichess.org/api/user/{urllib.parse.quote(username.strip())}"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "humanchessplayer2-cheat_detection"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            perfs = data.get("perfs") or {}
            return {
                str(k): int((v or {}).get("games") or 0)
                for k, v in perfs.items()
                if isinstance(v, dict)
            }
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (404, 410):
                break
            time.sleep(3 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    if last_err is not None:
        print(f"  [tc-stats] Lichess {username}: {last_err}")
    return {}


def _fetch_chesscom_perf_games(username: str) -> dict[str, int]:
    url = f"https://api.chess.com/pub/player/{urllib.parse.quote(username.strip().lower())}/stats"
    data = _cc_get_json_retry(url)
    if not data:
        return {}
    out: dict[str, int] = {}
    for tc in ("chess_bullet", "chess_blitz", "chess_rapid", "chess_daily", "chess_ultrabullet"):
        rec = (data.get(tc) or {}).get("record") or {}
        out[tc] = sum(int(rec.get(k) or 0) for k in ("win", "loss", "draw"))
    return out


def enrich_manifest_tc_stats(
    manifest_path: Path,
    *,
    workers: int = 4,
    force: bool = False,
) -> Path:
    """Attach ``perf_games`` and ``bullet_share`` to every manifest account."""
    manifest_path = Path(manifest_path)
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    site = manifest.get("site", "lichess")
    accounts = manifest.get("accounts", [])
    todo = [
        a for a in accounts
        if force or not a.get("perf_games")
    ]
    print(f"Fetching TC game counts for {len(todo)} accounts ({site})...")
    fetch_fn = _fetch_chesscom_perf_games if site == "chess_com" else _fetch_lichess_perf_games

    def _one(acc: dict[str, Any]) -> tuple[str, dict[str, int]]:
        return str(acc["username"]), fetch_fn(str(acc["username"]))

    by_user: dict[str, dict[str, int]] = {}
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = [ex.submit(_one, a) for a in todo]
            for done, fut in enumerate(as_completed(futs), 1):
                uname, perf = fut.result()
                by_user[uname] = perf
                if done % 50 == 0:
                    print(f"  [{done}/{len(todo)}] fetched TC stats")
    for acc in accounts:
        uname = str(acc["username"])
        perf = by_user.get(uname, acc.get("perf_games") or {})
        if perf:
            acc["perf_games"] = perf
            acc["bullet_share"] = compute_bullet_share(perf, site)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Updated TC stats in {manifest_path}")
    return manifest_path


def _load_eval_exclusions(eval_manifests: Sequence[Path]) -> tuple[set[str], list[int]]:
    excluded: set[str] = set()
    clean_ratings: list[int] = []
    for manifest_path_item in eval_manifests:
        p = Path(manifest_path_item)
        if not p.is_file():
            continue
        with open(p, encoding="utf-8") as fh:
            m = json.load(fh)
        for a in m.get("accounts", []):
            for key in ("username", "id"):
                v = str(a.get(key) or "").strip().lower()
                if v:
                    excluded.add(v)
            if int(a.get("label", 0)) == 0 and a.get("rating") is not None:
                clean_ratings.append(int(a["rating"]))
    return excluded, clean_ratings


def build_baseline_lichess(
    *,
    status_json: Path,
    out_dir: Path,
    eval_manifests: Sequence[Path],
    tc: str = "60+0",
    perf_type: str = "bullet",
    min_rating: int = 2200,
    min_clean_games: int = 200,
    n_clean: int = 130,
    fetch_max: int = 40,
    seed: int = 99,
    sleep_secs: float = 0.25,
) -> Path:
    """Fetch an independent clean Lichess 0.01s baseline cohort."""
    with open(status_json, encoding="utf-8") as fh:
        users = json.load(fh)
    excluded, eval_ratings = _load_eval_exclusions(eval_manifests)
    candidates = []
    for u in users.values():
        if u.get("tosViolation") or u.get("disabled") or u.get("title") == "BOT":
            continue
        if (u.get("bullet_games") or 0) < min_clean_games:
            continue
        if (u.get("bullet_rating") or 0) < min_rating:
            continue
        candidates.append({
            **u,
            "id": u.get("id") or str(u.get("username", "")).lower(),
            "rating": int(u.get("bullet_rating") or 0),
        })
    selected = select_baseline_clean_accounts(
        candidates,
        excluded_usernames=excluded,
        eval_clean_ratings=eval_ratings,
        n_clean=n_clean,
        seed=seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pgn_dir = out_dir / "pgns" / "lichess"
    pgn_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for idx, u in enumerate(selected, 1):
        uname = str(u.get("username") or u["id"])
        aid = str(u["id"]).lower()
        pgn_path = pgn_dir / f"{aid}.pgn"
        if not pgn_path.is_file() or pgn_path.stat().st_size == 0:
            for attempt in range(3):
                try:
                    fetch_user_games(
                        uname,
                        str(pgn_path),
                        max_games=fetch_max,
                        perf_type=perf_type,
                        rated=True,
                        clocks=True,
                        time_control=tc,
                        centiseconds=True,
                    )
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 429:
                        time.sleep(10 * (attempt + 1))
                    elif e.code in (404, 410):
                        break
                    else:
                        print(f"  [baseline err] {uname}: {e}")
                        break
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"  [baseline retry {attempt + 1}] {uname}: {e}")
                    time.sleep(3)
            time.sleep(sleep_secs)
        entries.append({
            "id": aid,
            "username": uname,
            "site": "lichess",
            "split": "baseline",
            "label": 0,
            "rating": u.get("rating"),
            "total_games": u.get("bullet_games"),
            "title": u.get("title"),
            "tc": tc,
            "perf_type": perf_type,
            "pgn_path": str(pgn_path),
        })
        if idx % 20 == 0:
            print(f"  [{idx}/{len(selected)}] cached baseline {uname}")
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "site": "lichess",
                "split": "baseline",
                "clock_precision": "centisecond",
                "baseline_site": "lichess_cs",
                "tc": tc,
                "perf_type": perf_type,
                "min_rating": min_rating,
                "accounts": entries,
            },
            fh,
            indent=2,
        )
    print(f"Wrote baseline manifest ({len(entries)} accounts) -> {manifest_path}")
    return manifest_path


def build_baseline_chesscom(
    *,
    status_json: Path,
    out_dir: Path,
    eval_manifests: Sequence[Path],
    tc: str = "60+0",
    perf_type: str = "bullet",
    min_rating: int = 2200,
    n_clean: int = 130,
    fetch_max: int = 40,
    seed: int = 99,
    workers: int = 4,
) -> Path:
    """Fetch an independent clean Chess.com baseline cohort."""
    with open(status_json, encoding="utf-8") as fh:
        status_map = json.load(fh)
    excluded, eval_ratings = _load_eval_exclusions(eval_manifests)
    candidates = [
        u for u in status_map.values()
        if u.get("status") in ("basic", "premium")
        and (u.get("rating") or 0) >= min_rating
    ]
    selected = select_baseline_clean_accounts(
        candidates,
        excluded_usernames=excluded,
        eval_clean_ratings=eval_ratings,
        n_clean=n_clean,
        seed=seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pgn_dir = out_dir / "pgns" / "chess_com"
    pgn_dir.mkdir(parents=True, exist_ok=True)

    def _fetch_one(u: dict[str, Any]) -> tuple[dict[str, Any], int]:
        uname = str(u.get("username") or u["id"])
        aid = str(u["id"]).lower()
        pgn_path = pgn_dir / f"{aid}.pgn"
        written = 0
        if not pgn_path.is_file() or pgn_path.stat().st_size == 0:
            for attempt in range(3):
                try:
                    written = fetch_chesscom_user_games(
                        uname,
                        str(pgn_path),
                        max_games=fetch_max,
                        perf_type=perf_type,
                        rated=True,
                        time_control=tc,
                    )
                    break
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as e:
                    if isinstance(e, urllib.error.HTTPError) and e.code in (404, 410):
                        break
                    time.sleep(3 * (attempt + 1))
            time.sleep(0.15)
        return u, written

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_fetch_one, u) for u in selected]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 20 == 0:
                print(f"  [{done}/{len(selected)}] cached baseline")

    entries: list[dict[str, Any]] = []
    for u in selected:
        uname = str(u.get("username") or u["id"])
        aid = str(u["id"]).lower()
        pgn_path = pgn_dir / f"{aid}.pgn"
        entries.append({
            "id": aid,
            "username": uname,
            "site": "chess_com",
            "split": "baseline",
            "label": 0,
            "rating": u.get("rating"),
            "status": u.get("status"),
            "title": u.get("title"),
            "tc": tc,
            "perf_type": perf_type,
            "pgn_path": str(pgn_path),
        })
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "site": "chess_com",
                "split": "baseline",
                "clock_precision": "decisecond",
                "baseline_site": "chess_com",
                "tc": tc,
                "perf_type": perf_type,
                "min_rating": min_rating,
                "accounts": entries,
            },
            fh,
            indent=2,
        )
    print(f"Wrote Chess.com baseline manifest ({len(entries)} accounts) -> {manifest_path}")
    return manifest_path


# ---------------------------------------------------------------------------
# Parallel scoring via production danger_score pipeline
# ---------------------------------------------------------------------------


def _iter_account_feature_games(
    entry: dict[str, Any],
    max_games: int,
    tc: str,
    analyzer: EngineAnalyzer,
    cfg: AnalysisConfig,
):
    """Yield ``(gid, eff_tc, b_mode, self_elo, opp_elo, n_moves, feats)``."""
    base_secs, _ = parse_time_control(tc)
    pgn_path = Path(entry["pgn_path"])
    if not pgn_path.is_file() or pgn_path.stat().st_size == 0:
        return
    uname_low = str(entry["username"]).strip().lower()
    text = pgn_path.read_text(encoding="utf-8", errors="replace")
    stream = io.StringIO(text)
    yielded = 0
    while yielded < max_games:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        # On Lichess, post-ban cheater-pool and casual games have no RatingDiff
        # header (rating is frozen). Skip them so we only score true pre-ban games.
        if entry.get("site", "lichess") == "lichess" and not (
            game.headers.get("WhiteRatingDiff")
            or game.headers.get("BlackRatingDiff")
        ):
            continue
        if (game.headers.get("Variant") or "Standard").lower() != "standard":
            continue
        parsed = parse_game(game)
        if parsed is None:
            continue
        if parsed.white.strip().lower() == uname_low:
            color = chess.WHITE
        elif parsed.black.strip().lower() == uname_low:
            color = chess.BLACK
        else:
            continue

        self_elo = parsed.white_elo if color == chess.WHITE else parsed.black_elo
        opp_elo = parsed.black_elo if color == chess.WHITE else parsed.white_elo
        eff_init = parsed.effective_initial_time(color)
        eff_inc = parsed.effective_increment(color)
        b_mode = parsed.berserk_mode(color)
        eff_tc = normalize_effective_tc(eff_init, eff_inc, parsed.time_control or tc)
        eff_secs = float(eff_init) if eff_init is not None else float(base_secs)

        n_moves, feats, timing_stats = _extract_side_features(
            parsed, color, analyzer, cfg, eff_secs, include_timing_stats=True
        )
        if n_moves < 10:
            continue
        gid = (
            game.headers.get("GameId")
            or game.headers.get("Link")
            or game.headers.get("Site")
            or f"{entry['id']}_{yielded}"
        )
        yielded += 1
        yield gid, eff_tc, b_mode, self_elo, opp_elo, n_moves, feats, timing_stats


def _score_account_worker(args: tuple[list[dict[str, Any]], int, str, str]) -> list[dict[str, Any]]:
    accounts, max_games, tc, index_path = args
    base_secs, _ = parse_time_control(tc)
    cfg = AnalysisConfig(initial_time=float(base_secs))
    index = ContextBaselineIndex.load(Path(index_path))
    out: list[dict[str, Any]] = []

    with EngineAnalyzer(cfg) as analyzer:
        for entry in accounts:
            audits: list[dict[str, Any]] = []
            for gid, eff_tc, b_mode, self_elo, opp_elo, n_moves, feats, timing_stats in _iter_account_feature_games(
                entry, max_games, tc, analyzer, cfg
            ):
                res = score_game_against_index(
                    index=index,
                    game_id=gid,
                    features=feats,
                    n_moves=n_moves,
                    effective_tc=eff_tc,
                    berserk_mode=b_mode,
                    self_elo=self_elo,
                    opp_elo=opp_elo,
                    site=entry.get("site", "lichess"),
                    baseline_site=entry.get("baseline_site"),
                    account=entry["username"],
                    speed=entry.get("perf_type", "bullet"),
                    timing_stats=timing_stats,
                )
                if res.status == "ok":
                    audits.append(res.to_dict())
                    if len(audits) >= max_games:
                        break
            analyzer.flush()
            # Lichess API returns newest-first; store chronological (oldest -> newest)
            audits.reverse()
            out.append({**entry, "audits": audits})
    return out


def _baseline_units_worker(args: tuple[list[dict[str, Any]], int, str, str]) -> list[dict[str, Any]]:
    accounts, max_games, tc, unit_site = args
    base_secs, _ = parse_time_control(tc)
    cfg = AnalysisConfig(initial_time=float(base_secs))
    units: list[dict[str, Any]] = []
    with EngineAnalyzer(cfg) as analyzer:
        for entry in accounts:
            for _gid, eff_tc, b_mode, self_elo, opp_elo, n_moves, feats, timing_stats in _iter_account_feature_games(
                entry, max_games, tc, analyzer, cfg
            ):
                units.append(
                    IndexedUnit(
                        player=str(entry["username"]),
                        elo=self_elo,
                        opp_elo=opp_elo,
                        n_moves=int(n_moves),
                        effective_tc=eff_tc,
                        berserk_mode=b_mode,
                        features=feats,
                        site=unit_site,
                        timing_stats=timing_stats,
                    ).to_dict()
                )
            analyzer.flush()
    return units


def extract_baseline_units(
    *,
    manifest_path: Path,
    out_path: Path,
    max_games: int = 20,
    workers: int = 10,
) -> Path:
    """Extract 33-feature IndexedUnits from a baseline manifest (no scoring)."""
    manifest_path = Path(manifest_path)
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    tc = manifest["tc"]
    unit_site = manifest.get("baseline_site") or manifest.get("site", "lichess")
    base_secs, _ = parse_time_control(tc)
    cfg = AnalysisConfig(initial_time=float(base_secs))
    db = open_cache_db(cfg)
    db.close()
    accounts = manifest["accounts"]
    print(f"Extracting baseline units from {len(accounts)} accounts ({unit_site}, max_games={max_games})...")
    t0 = time.time()
    n_w = max(1, min(workers, len(accounts)))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(n_w)]
    for i, acc in enumerate(accounts):
        shards[i % n_w].append(acc)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        parts = pool.map(_baseline_units_worker, [(s, max_games, tc, unit_site) for s in shards])
    units: list[dict[str, Any]] = []
    for part in parts:
        units.extend(part)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(u, separators=(",", ":")) + "\n" for u in units)
    print(f"Wrote {len(units)} baseline units -> {out_path} in {time.time() - t0:.1f}s")
    return out_path


def rebuild_context_index_with_baseline(
    *,
    baseline_units_paths: Sequence[Path],
    exclude_manifests: Sequence[Path],
    out_index_path: Path = DEFAULT_INDEX_PATH,
    units_store_path: Path = DEFAULT_UNITS_STORE,
    replace_sites: Sequence[str] = ("lichess_cs", "chess_com"),
) -> dict[str, int]:
    """Replace site baselines and remove every eval account from the baseline store."""
    excluded, _ = _load_eval_exclusions(exclude_manifests)
    replace_set = set(replace_sites)
    existing = load_units_store(Path(units_store_path))
    kept: list[IndexedUnit] = []
    dropped_eval = 0
    dropped_site = 0
    for u in existing:
        if u.player and str(u.player).strip().lower() in excluded:
            dropped_eval += 1
            continue
        if u.site in replace_set:
            dropped_site += 1
            continue
        kept.append(u)
    new_units: list[IndexedUnit] = []
    for p in baseline_units_paths:
        path = Path(p)
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                u = IndexedUnit.from_dict(json.loads(s))
                if u.player and str(u.player).strip().lower() in excluded:
                    continue
                new_units.append(u)
    all_units = kept + new_units
    with open(units_store_path, "w", encoding="utf-8") as fh:
        for u in all_units:
            fh.write(json.dumps(u.to_dict(), separators=(",", ":")) + "\n")
    idx = build_index_from_units(all_units)
    idx.save(Path(out_index_path))
    counts: dict[str, int] = defaultdict(int)
    for u in all_units:
        counts[u.site] += 1
    print(
        f"Rebuilt baseline: kept={len(kept)} (-{dropped_eval} eval players, -{dropped_site} old site cells), "
        f"added={len(new_units)} baseline units, total={len(all_units)} -> {out_index_path}"
    )
    print(f"  units by site: {dict(counts)}; index cells={len(idx.cells)}")
    return {
        "kept": len(kept),
        "dropped_eval": dropped_eval,
        "dropped_site": dropped_site,
        "added": len(new_units),
        "total": len(all_units),
        "cells": len(idx.cells),
    }


def score_cohort(
    *,
    out_dir: Path,
    max_games: int = 20,
    workers: int = 10,
    index_path: Path = DEFAULT_INDEX_PATH,
    force: bool = False,
) -> Path:
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)

    scored_path = out_dir / "scored_accounts.json"
    existing: dict[str, dict[str, Any]] = {}
    if not force and scored_path.is_file():
        with open(scored_path, encoding="utf-8") as fh:
            prev = json.load(fh)
        for acc in prev.get("accounts", []):
            if acc.get("audits"):
                existing[acc["id"]] = acc

    tc = manifest["tc"]
    base_secs, _ = parse_time_control(tc)
    cfg = AnalysisConfig(initial_time=float(base_secs))
    # Ensure SQLite WAL DB is initialized before spawning workers
    db = open_cache_db(cfg)
    db.close()

    todo = [a for a in manifest["accounts"] if a["id"] not in existing]
    print(f"Scoring {len(todo)} accounts ({len(existing)} already cached), max_games={max_games}, workers={workers}...")

    t0 = time.time()
    if todo:
        n_w = max(1, min(workers, len(todo)))
        shards: list[list[dict[str, Any]]] = [[] for _ in range(n_w)]
        for i, acc in enumerate(todo):
            shards[i % n_w].append(acc)
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_w) as pool:
            parts = pool.map(
                _score_account_worker,
                [(s, max_games, tc, str(index_path)) for s in shards],
            )
        for part in parts:
            for acc in part:
                existing[acc["id"]] = acc

    ordered = [existing[a["id"]] for a in manifest["accounts"] if a["id"] in existing]
    with open(scored_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "site": manifest["site"],
                "tc": tc,
                "perf_type": manifest["perf_type"],
                "max_games": max_games,
                "accounts": ordered,
            },
            fh,
            indent=2,
        )
    elapsed = time.time() - t0
    n_valid = sum(1 for a in ordered if len(a.get("audits", [])) >= 10)
    print(f"Scored {len(ordered)} accounts ({n_valid} with >=10 valid games) in {elapsed:.1f}s -> {scored_path}")
    return scored_path


# ---------------------------------------------------------------------------
# Evaluation report
# ---------------------------------------------------------------------------


def _window_player_z(audits: Sequence[GameAuditResult], fk: str) -> float | None:
    zs = [a.residuals[fk] for a in audits if fk in a.residuals]
    m = len(zs)
    if m == 0:
        return None
    ratios = [a.bt_ratios.get(fk, 0.22) for a in audits if fk in a.residuals]
    mean_ratio = sum(ratios) / len(ratios) if ratios else 0.22
    mean_z = sum(zs) / m
    pred_sd = math.sqrt(mean_ratio * mean_ratio + 1.0 / m)
    return mean_z / max(pred_sd, 1e-6)


def _load_label_audit(out_dir: Path) -> dict[str, dict[str, Any]]:
    """Load optional manual/profile label-audit sidecar for a benchmark cohort."""
    path = Path(out_dir) / "label_audit.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    entries = raw.get("accounts") if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        return {}
    return {str(k).strip().lower(): dict(v) for k, v in entries.items() if isinstance(v, dict)}


def _window_metrics(labels: Sequence[int], scores: Sequence[float]) -> dict[str, Any]:
    return {
        "n_banned": int(sum(labels)),
        "n_clean": int(len(labels) - sum(labels)),
        "roc_auc": roc_auc(labels, scores),
        "pr_auc": pr_auc(labels, scores),
        "tpr_at_5pct_fpr": tpr_at_fpr(labels, scores, 0.05)[0],
        "tpr_at_1pct_fpr": tpr_at_fpr(labels, scores, 0.01)[0],
    }


def evaluate_benchmark(
    *,
    out_dir: Path,
    windows: Sequence[int] = (5, 10, 15, 20),
    primary_window: int = 20,
    min_games_for_primary: int = 10,
    label_filter: str = "same_tc",
    tc_min_share: float = 0.5,
    n_boot: int = 1000,
    seed: int = 42,
    check_leakage: bool = True,
) -> dict[str, Any]:
    scored_path = out_dir / "scored_accounts.json"
    with open(scored_path, encoding="utf-8") as fh:
        data = json.load(fh)

    all_accounts = [a for a in data["accounts"] if a.get("title") != "BOT"]
    overlap = baseline_leakage_overlap(all_accounts)
    if overlap:
        msg = (
            f"BENCHMARK LEAKAGE: {len(overlap)} eval account(s) appear in the "
            f"baseline store: {', '.join(overlap[:10])}"
            + (" ..." if len(overlap) > 10 else "")
        )
        if check_leakage:
            raise ValueError(msg)
        print("WARNING:", msg)

    n_missing_tc = sum(1 for a in all_accounts if a.get("bullet_share") is None)
    if label_filter == "same_tc":
        # Label purity applies to positives: a banned account whose play is
        # mostly blitz/rapid may have cheated there, not in these bullet games.
        # Clean negatives remain valid human bullet games regardless of play mix.
        accounts = [
            a for a in all_accounts
            if int(a.get("label", 0)) == 0 or passes_same_tc_filter(a, tc_min_share)
        ]
    elif label_filter == "same_tc_both":
        accounts = [a for a in all_accounts if passes_same_tc_filter(a, tc_min_share)]
    elif label_filter == "all":
        accounts = list(all_accounts)
    else:
        raise ValueError(
            f"Unknown label_filter {label_filter!r}; use 'same_tc', 'same_tc_both' or 'all'"
        )
    n_excluded_tc = len(all_accounts) - len(accounts)
    kept_ids = {id(a) for a in accounts}
    n_excluded_ban = sum(
        1 for a in all_accounts
        if int(a.get("label", 0)) == 1 and id(a) not in kept_ids
    )
    n_excluded_clean = n_excluded_tc - n_excluded_ban

    # Optional audited label hygiene (e.g. Lichess tosViolation cases likely
    # closed for non-engine reasons, plus ambiguous low-risk labels held out
    # separately rather than silently dropped or counted as positives).
    audit_entries = _load_label_audit(out_dir)

    def _audit_status(acc: dict[str, Any]) -> str:
        entry = audit_entries.get(str(acc.get("username", "")).strip().lower())
        return str(entry.get("status", "")) if entry else ""

    excluded_non_engine = [
        a for a in accounts
        if int(a.get("label", 0)) == 1 and _audit_status(a) == "exclude_non_engine"
    ]
    unknown_label = [
        a for a in accounts
        if int(a.get("label", 0)) == 1 and _audit_status(a) == "unknown"
    ]
    verified_engine = [
        a for a in accounts
        if int(a.get("label", 0)) == 1 and _audit_status(a) == "engine_use_verified"
    ]
    primary_accounts = [
        a for a in accounts
        if not (
            int(a.get("label", 0)) == 1
            and _audit_status(a) == "exclude_non_engine"
        )
    ]

    # Hydrate GameAuditResult objects for the primary engine-use-likely cohort.
    hydrated: list[tuple[dict[str, Any], list[GameAuditResult]]] = []
    for acc in primary_accounts:
        auds = [GameAuditResult.from_dict(d) for d in acc.get("audits", [])]
        hydrated.append((acc, auds))

    def _scored_window_rows(acc_list: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for acc in acc_list:
            auds = [GameAuditResult.from_dict(d) for d in acc.get("audits", [])]
            if len(auds) < min_games_for_primary:
                continue
            snap = compute_window_risk(
                auds[-primary_window:], game_id=acc["id"], window_target=primary_window
            )
            if snap.rolling_risk is None:
                continue
            rows.append({
                "id": acc["id"],
                "username": acc["username"],
                "label": int(acc.get("label", 0)),
                "rolling_risk": float(snap.rolling_risk),
                "audit_status": _audit_status(acc),
                "reason": (audit_entries.get(str(acc.get("username", "")).strip().lower()) or {}).get("reason", ""),
            })
        return rows

    # 1. Window-size curve
    print("=" * 78)
    print(
        f"BAN BENCHMARK: {data['site']} | tc={data['tc']} | total accounts={len(all_accounts)} "
        f"| label_filter={label_filter} (excluded {n_excluded_tc}: {n_excluded_ban} banned, "
        f"{n_excluded_clean} clean; missing_tc_stats={n_missing_tc})"
    )
    print("=" * 78)
    print("\n1. WINDOW-SIZE CURVE (last X valid games per account, requiring >= X games)")
    print(f"{'Window':>6} {'Ban':>5} {'Cln':>5} {'ROC-AUC':>8} {'PR-AUC':>8} {'TPR@5%':>8} {'TPR@1%':>8} {'Med(B)':>7} {'Med(C)':>7}")
    window_summaries: dict[int, dict[str, Any]] = {}
    for w in windows:
        labels: list[int] = []
        scores: list[float] = []
        for acc, auds in hydrated:
            if len(auds) < w:
                continue
            snap = compute_window_risk(auds[-w:], game_id=acc["id"], window_target=w)
            if snap.rolling_risk is None:
                continue
            labels.append(int(acc["label"]))
            scores.append(float(snap.rolling_risk))
        n_b = sum(labels)
        n_c = len(labels) - n_b
        rauc = roc_auc(labels, scores)
        pauc = pr_auc(labels, scores)
        t5, _, thr5 = tpr_at_fpr(labels, scores, 0.05)
        t1, _, thr1 = tpr_at_fpr(labels, scores, 0.01)
        b_scores = [s for s, y in zip(scores, labels) if y == 1]
        c_scores = [s for s, y in zip(scores, labels) if y == 0]
        med_b = _quantile(b_scores, 0.5)
        med_c = _quantile(c_scores, 0.5)
        window_summaries[w] = {
            "n_banned": n_b,
            "n_clean": n_c,
            "roc_auc": rauc,
            "pr_auc": pauc,
            "tpr_at_5pct_fpr": t5,
            "thr_at_5pct_fpr": thr5,
            "tpr_at_1pct_fpr": t1,
            "thr_at_1pct_fpr": thr1,
            "median_banned": med_b,
            "median_clean": med_c,
        }
        print(
            f"{w:>6} {n_b:>5} {n_c:>5} "
            f"{(rauc or 0):>8.3f} {(pauc or 0):>8.3f} "
            f"{(t5 or 0):>7.1%} {(t1 or 0):>7.1%} "
            f"{(med_b or 0):>7.1f} {(med_c or 0):>7.1f}"
        )

    # 2. Primary cohort (up to primary_window games, requiring >= min_games_for_primary)
    primary_rows: list[dict[str, Any]] = []
    for acc, auds in hydrated:
        if len(auds) < min_games_for_primary:
            continue
        tail = auds[-primary_window:]
        snap = compute_window_risk(tail, game_id=acc["id"], window_target=primary_window)
        if snap.rolling_risk is None:
            continue
        elos = [a.self_elo for a in tail if a.self_elo is not None]
        mean_elo = sum(elos) / len(elos) if elos else acc.get("rating")
        elo_delta = (elos[-1] - elos[0]) if len(elos) >= 2 else 0
        primary_rows.append({
            "id": acc["id"],
            "username": acc["username"],
            "label": int(acc["label"]),
            "n_games": len(tail),
            "mean_elo": round(mean_elo, 1) if mean_elo is not None else None,
            "elo_delta": elo_delta,
            "rolling_risk": float(snap.rolling_risk),
            "consistency_penalty": float(snap.consistency_penalty),
            "audit_status": _audit_status(acc),
            "family_scores": dict(snap.family_scores),
            "top_tells": [(t.feature, t.z, t.anomaly) for t in snap.top_tells],
            "tail": tail,
        })

    p_labels = [r["label"] for r in primary_rows]
    p_scores = [r["rolling_risk"] for r in primary_rows]
    b_rows = [r for r in primary_rows if r["label"] == 1]
    c_rows = [r for r in primary_rows if r["label"] == 0]
    b_elos = [r["mean_elo"] for r in b_rows if r["mean_elo"] is not None]
    c_elos = [r["mean_elo"] for r in c_rows if r["mean_elo"] is not None]

    print(
        f"\n2. PRIMARY EVALUATION (last up to {primary_window} games, min {min_games_for_primary} games, "
        f"filter={label_filter}, positives bullet_share>={tc_min_share}, "
        f"non_engine_exclusions_removed={len(excluded_non_engine)}, unknown_included_as_positives={len(unknown_label)}): "
        f"{len(b_rows)} banned vs {len(c_rows)} clean"
    )
    print(
        f"   Mean Elo: banned={sum(b_elos)/max(len(b_elos),1):.0f} "
        f"(median {_quantile(b_elos, 0.5) or 0:.0f}), "
        f"clean={sum(c_elos)/max(len(c_elos),1):.0f} "
        f"(median {_quantile(c_elos, 0.5) or 0:.0f})"
    )
    p_rauc = roc_auc(p_labels, p_scores)
    p_pauc = pr_auc(p_labels, p_scores)
    t5, f5, thr5 = tpr_at_fpr(p_labels, p_scores, 0.05)
    t1, f1, thr1 = tpr_at_fpr(p_labels, p_scores, 0.01)
    ci = bootstrap_ci(p_labels, p_scores, n_boot=n_boot, seed=seed)

    def _ci_str(key: str, as_pct: bool = False) -> str:
        v = ci.get(key)
        if not v:
            return ""
        if as_pct:
            return f" [{v[0]:.1%}, {v[1]:.1%}]"
        return f" [{v[0]:.3f}, {v[1]:.3f}]"

    print(
        f"   ROC-AUC={p_rauc:.3f}{_ci_str('roc_auc')} | PR-AUC={p_pauc:.3f}{_ci_str('pr_auc')} | "
        f"TPR@5%FPR={(t5 or 0):.1%}{_ci_str('tpr_at_5pct_fpr', True)} "
        f"(thr>={thr5:.1f}, actual FPR={(f5 or 0):.1%}) | "
        f"TPR@1%FPR={(t1 or 0):.1%}{_ci_str('tpr_at_1pct_fpr', True)} "
        f"(thr>={thr1:.1f}, actual FPR={(f1 or 0):.1%})"
    )
    if p_scores and p_labels:
        clean_scores = [s for s, y in zip(p_scores, p_labels) if y == 0]
        if clean_scores:
            max_clean = max(clean_scores)
            zfpr = sum(1 for s, y in zip(p_scores, p_labels) if y == 1 and s > max_clean) / max(sum(p_labels), 1)
            print(f"   Zero-FPR TPR (above max clean score {max_clean:.1f}): {zfpr:.1%}")

    # 2b. Unfiltered summary for comparison
    unfiltered_labels: list[int] = []
    unfiltered_scores: list[float] = []
    for acc in all_accounts:
        auds = [GameAuditResult.from_dict(d) for d in acc.get("audits", [])]
        if len(auds) < min_games_for_primary:
            continue
        snap = compute_window_risk(auds[-primary_window:], game_id=acc["id"], window_target=primary_window)
        if snap.rolling_risk is None:
            continue
        unfiltered_labels.append(int(acc["label"]))
        unfiltered_scores.append(float(snap.rolling_risk))
    u_rauc = roc_auc(unfiltered_labels, unfiltered_scores)
    u_pauc = pr_auc(unfiltered_labels, unfiltered_scores)
    u_t5, _, _ = tpr_at_fpr(unfiltered_labels, unfiltered_scores, 0.05)
    u_t1, _, _ = tpr_at_fpr(unfiltered_labels, unfiltered_scores, 0.01)
    print(
        f"\n2b. UNFILTERED (all {sum(unfiltered_labels)} banned vs "
        f"{len(unfiltered_labels) - sum(unfiltered_labels)} clean): "
        f"ROC-AUC={u_rauc:.3f} | PR-AUC={u_pauc:.3f} | "
        f"TPR@5%={(u_t5 or 0):.1%} | TPR@1%={(u_t1 or 0):.1%}"
    )
    unfiltered_summary = {
        "n_banned": sum(unfiltered_labels),
        "n_clean": len(unfiltered_labels) - sum(unfiltered_labels),
        "roc_auc": u_rauc,
        "pr_auc": u_pauc,
        "tpr_at_5pct_fpr": u_t5,
        "tpr_at_1pct_fpr": u_t1,
    }

    audit_report: dict[str, Any] = {"loaded": bool(audit_entries)}
    if audit_entries:
        excluded_rows = _scored_window_rows(excluded_non_engine)
        unknown_rows = _scored_window_rows(unknown_label)
        verified_rows = _scored_window_rows(verified_engine)
        all_same_tc_rows = _scored_window_rows(accounts)
        raw_same_tc = _window_metrics(
            [r["label"] for r in all_same_tc_rows],
            [r["rolling_risk"] for r in all_same_tc_rows],
        )
        engine_only_rows = [
            r for r in primary_rows
            if r["label"] == 0 or r.get("audit_status") != "unknown"
        ]
        engine_only_metrics = _window_metrics(
            [r["label"] for r in engine_only_rows],
            [r["rolling_risk"] for r in engine_only_rows],
        )
        print(
            f"\n2c. LABEL AUDIT (same_tc positives={len([a for a in accounts if int(a.get('label', 0)) == 1])}: "
            f"excluded_non_engine={len(excluded_non_engine)}, unknown_in_primary={len(unknown_label)}, "
            f"cross_site_engine_verified={len(verified_engine)})"
        )
        if excluded_rows:
            ex_vals = sorted(r["rolling_risk"] for r in excluded_rows)
            print(
                f"   EXCLUDED NON-ENGINE: scored={len(excluded_rows)}, median_risk={_quantile(ex_vals, 0.5):.1f}, "
                f"names={', '.join(r['username'] for r in excluded_rows[:12])}"
                + (" ..." if len(excluded_rows) > 12 else "")
            )
        if unknown_rows:
            un_vals = sorted(r["rolling_risk"] for r in unknown_rows)
            print(
                f"   UNKNOWN-LABEL (counted as positives in primary; real ROC likely between this and engine-only): "
                f"scored={len(unknown_rows)}, median_risk={_quantile(un_vals, 0.5):.1f}, "
                f"risk<30={sum(v < 30 for v in un_vals)}/{len(un_vals)}, risk>=65={sum(v >= 65 for v in un_vals)}/{len(un_vals)}"
            )
        print(
            "   ENGINE-USE-LIKELY ONLY (unknown labels held out): "
            f"{engine_only_metrics['n_banned']} banned vs {engine_only_metrics['n_clean']} clean | "
            f"ROC-AUC={(engine_only_metrics['roc_auc'] or 0):.3f} | "
            f"PR-AUC={(engine_only_metrics['pr_auc'] or 0):.3f} | "
            f"TPR@5%={(engine_only_metrics['tpr_at_5pct_fpr'] or 0):.1%} | "
            f"TPR@1%={(engine_only_metrics['tpr_at_1pct_fpr'] or 0):.1%}"
        )
        print(
            f"   RAW SAME-TC (all TOS positives before label audit): "
            f"{raw_same_tc['n_banned']} banned vs {raw_same_tc['n_clean']} clean | "
            f"ROC-AUC={(raw_same_tc['roc_auc'] or 0):.3f} | PR-AUC={(raw_same_tc['pr_auc'] or 0):.3f} | "
            f"TPR@5%={(raw_same_tc['tpr_at_5pct_fpr'] or 0):.1%} | "
            f"TPR@1%={(raw_same_tc['tpr_at_1pct_fpr'] or 0):.1%}"
        )
        audit_report = {
            "loaded": True,
            "status_counts": {
                "exclude_non_engine": len(excluded_non_engine),
                "unknown": len(unknown_label),
                "engine_use_verified": len(verified_engine),
            },
            "excluded_non_engine": {
                "n": len(excluded_non_engine),
                "n_scored": len(excluded_rows),
                "median_risk": _quantile([r["rolling_risk"] for r in excluded_rows], 0.5),
                "accounts": [
                    {"username": r["username"], "rolling_risk": r["rolling_risk"], "reason": r["reason"]}
                    for r in excluded_rows
                ],
            },
            "unknown": {
                "n": len(unknown_label),
                "n_scored": len(unknown_rows),
                "median_risk": _quantile([r["rolling_risk"] for r in unknown_rows], 0.5),
                "risk_lt_30": sum(r["rolling_risk"] < 30 for r in unknown_rows),
                "risk_ge_65": sum(r["rolling_risk"] >= 65 for r in unknown_rows),
                "included_as_positives_in_primary": True,
                "accounts": [
                    {"username": r["username"], "rolling_risk": r["rolling_risk"]}
                    for r in unknown_rows
                ],
            },
            "engine_use_likely_only": engine_only_metrics,
            "engine_use_verified": {
                "n": len(verified_engine),
                "n_scored": len(verified_rows),
                "accounts": [
                    {"username": r["username"], "rolling_risk": r["rolling_risk"]}
                    for r in verified_rows
                ],
            },
            "raw_same_tc": raw_same_tc,
        }

    # 3. Current named tier thresholds
    print("\n3. CURRENT TIER OPERATING POINTS")
    print(
        f"{'Tier':<14} {'Thr':>5} {'Sens(TPR)':>10} {'Spec(TNR)':>10} {'FPR':>7} "
        f"{'Prec(test)':>11} {'F1':>7} {'Prec@5%':>9} {'Prec@1%':>9}"
    )
    tier_ops: dict[str, dict[str, float]] = {}
    for name, thr in (("Watch", 45.0), ("Elevated", 65.0), ("High", 82.0)):
        op = operating_point(p_labels, p_scores, thr)
        tier_ops[name] = op
        print(
            f"{name:<14} {thr:>5.0f} {op['sensitivity']:>9.1%} {op['specificity']:>9.1%} "
            f"{op['fpr']:>6.1%} {op['precision']:>10.1%} {op['f1']:>7.3f} "
            f"{op['prec_at_5pct']:>8.1%} {op['prec_at_1pct']:>8.1%}"
        )

    # 4. Per-family AUCs
    print("\n4. PER-FAMILY SIGNAL (higher family score -> banned)")
    print(f"{'Family':<22} {'ROC-AUC':>8} {'TPR@5%':>8} {'Med(Ban)':>9} {'Med(Cln)':>9}")
    fam_report: dict[str, dict[str, float | None]] = {}
    for fam in (*FAMILIES, "consistency_penalty"):
        if fam == "consistency_penalty":
            f_scores = [r["consistency_penalty"] for r in primary_rows]
        else:
            f_scores = [r["family_scores"].get(fam, 0.0) for r in primary_rows]
        fa = roc_auc(p_labels, f_scores)
        ft5, _, _ = tpr_at_fpr(p_labels, f_scores, 0.05)
        mb = _quantile([s for s, y in zip(f_scores, p_labels) if y == 1], 0.5)
        mc = _quantile([s for s, y in zip(f_scores, p_labels) if y == 0], 0.5)
        fam_report[fam] = {"roc_auc": fa, "tpr_at_5pct": ft5}
        print(f"{fam:<22} {(fa or 0):>8.3f} {(ft5 or 0):>7.1%} {(mb or 0):>9.3f} {(mc or 0):>9.3f}")

    # 5. Per-feature single-feature audit (all current feature keys)
    risk_map = {fk: (fam, direction, weight) for fk, fam, direction, weight, _ in RISK_FEATURES}
    print(
        f"\n5. PER-FEATURE SIGNAL (window player_z across all {len(FEATURE_KEYS)} features, "
        "sorted by best AUC)"
    )
    print(
        f"{'Feature':<28} {'InRisk':>6} {'Dir':>4} {'DirAUC':>7} {'RawAUC':>7} "
        f"{'|z|AUC':>7} {'TPR@5%':>7} {'MedZ(B)':>8} {'MedZ(C)':>8}"
    )
    feat_rows: list[dict[str, Any]] = []
    for fk in FEATURE_KEYS:
        zs_all: list[tuple[int, float]] = []
        for r in primary_rows:
            pz = _window_player_z(r["tail"], fk)
            if pz is not None:
                zs_all.append((r["label"], pz))
        if not zs_all:
            continue
        fl = [y for y, _ in zs_all]
        fz = [z for _, z in zs_all]
        raw_auc = roc_auc(fl, fz)
        abs_auc = roc_auc(fl, [abs(z) for z in fz])
        in_risk = fk in risk_map
        direction = risk_map[fk][1] if in_risk else 0
        if direction > 0:
            dir_scores = fz
        elif direction < 0:
            dir_scores = [-z for z in fz]
        else:
            dir_scores = [abs(z) for z in fz]
        dir_auc = roc_auc(fl, dir_scores)
        ft5, _, _ = tpr_at_fpr(fl, dir_scores, 0.05)
        zb = _quantile([z for y, z in zs_all if y == 1], 0.5)
        zc = _quantile([z for y, z in zs_all if y == 0], 0.5)
        best_auc = max(dir_auc or 0.5, raw_auc or 0.5, 1.0 - (raw_auc or 0.5), abs_auc or 0.5)
        feat_rows.append({
            "feature": fk,
            "in_risk": in_risk,
            "direction": direction,
            "dir_auc": dir_auc,
            "raw_auc": raw_auc,
            "abs_auc": abs_auc,
            "best_auc": best_auc,
            "tpr_at_5pct": ft5,
            "med_z_banned": zb,
            "med_z_clean": zc,
        })
    feat_rows.sort(key=lambda x: -(x["dir_auc"] or 0.0))
    for fr in feat_rows:
        d_str = "+1" if fr["direction"] > 0 else ("-1" if fr["direction"] < 0 else " 0")
        print(
            f"{fr['feature']:<28} {'yes' if fr['in_risk'] else 'no':>6} {d_str:>4} "
            f"{(fr['dir_auc'] or 0):>7.3f} {(fr['raw_auc'] or 0):>7.3f} "
            f"{(fr['abs_auc'] or 0):>7.3f} {(fr['tpr_at_5pct'] or 0):>6.1%} "
            f"{(fr['med_z_banned'] or 0):>+8.2f} {(fr['med_z_clean'] or 0):>+8.2f}"
        )

    # 6. Error analysis: top false negatives & top false positives
    print("\n6. LOWEST-SCORING BANNED ACCOUNTS (potential subtle cheaters or sandbaggers)")
    for r in sorted(b_rows, key=lambda x: x["rolling_risk"])[:10]:
        tells_s = ", ".join(f"{f}({z:+.1f})" for f, z, _ in r["top_tells"][:3])
        print(
            f"   {r['username']:<22} risk={r['rolling_risk']:5.1f} n={r['n_games']:2d} "
            f"elo={r['mean_elo']} (d={r['elo_delta']:+d}) | {tells_s}"
        )

    print("\n7. HIGHEST-SCORING CLEAN ACCOUNTS (false positives)")
    for r in sorted(c_rows, key=lambda x: -x["rolling_risk"])[:10]:
        tells_s = ", ".join(f"{f}({z:+.1f})" for f, z, _ in r["top_tells"][:3])
        print(
            f"   {r['username']:<22} risk={r['rolling_risk']:5.1f} n={r['n_games']:2d} "
            f"elo={r['mean_elo']} (d={r['elo_delta']:+d}) | {tells_s}"
        )

    report = {
        "site": data["site"],
        "tc": data["tc"],
        "label_filter": {
            "mode": label_filter,
            "applies_to": "positives" if label_filter == "same_tc" else ("both" if label_filter == "same_tc_both" else "none"),
            "tc_min_share": tc_min_share,
            "n_excluded_tc": n_excluded_tc,
            "n_excluded_banned": n_excluded_ban,
            "n_excluded_clean": n_excluded_clean,
            "n_missing_tc_stats": n_missing_tc,
        },
        "baseline_leakage_overlap": len(overlap),
        "label_audit": audit_report,
        "window_summaries": window_summaries,
        "primary": {
            "window": primary_window,
            "min_games": min_games_for_primary,
            "n_banned": len(b_rows),
            "n_clean": len(c_rows),
            "roc_auc": p_rauc,
            "roc_auc_ci95": ci.get("roc_auc"),
            "pr_auc": p_pauc,
            "pr_auc_ci95": ci.get("pr_auc"),
            "tpr_at_5pct_fpr": t5,
            "tpr_at_5pct_fpr_ci95": ci.get("tpr_at_5pct_fpr"),
            "thr_at_5pct_fpr": thr5,
            "tpr_at_1pct_fpr": t1,
            "tpr_at_1pct_fpr_ci95": ci.get("tpr_at_1pct_fpr"),
            "thr_at_1pct_fpr": thr1,
            "tiers": tier_ops,
        },
        "unfiltered": unfiltered_summary,
        "families": fam_report,
        "features": feat_rows,
    }
    report_path = out_dir / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nSaved full JSON report -> {report_path}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build-lichess", help="Select rating-matched cohort and cache PGNs.")
    p_b.add_argument("--status-json", required=True)
    p_b.add_argument("--out-dir", default="cheat_detection/runs/ban_benchmark")
    p_b.add_argument("--tc", default="60+0")
    p_b.add_argument("--perf-type", default="bullet")
    p_b.add_argument("--min-rating", type=int, default=2200)
    p_b.add_argument("--min-banned-games", type=int, default=20)
    p_b.add_argument("--min-clean-games", type=int, default=200)
    p_b.add_argument("--n-clean", type=int, default=120)
    p_b.add_argument("--fetch-max", type=int, default=40)
    p_b.add_argument("--seed", type=int, default=42)
    p_b.add_argument("--sleep", type=float, default=0.6)

    p_c = sub.add_parser("build-chesscom", help="Discover Chess.com fair_play_violations cohort and cache PGNs.")
    p_c.add_argument("--out-dir", default="cheat_detection/runs/ban_benchmark_chesscom")
    p_c.add_argument("--tc", default="60+0")
    p_c.add_argument("--perf-type", default="bullet")
    p_c.add_argument("--min-rating", type=int, default=2200)
    p_c.add_argument("--max-rating", type=int, default=3100)
    p_c.add_argument("--scan-limit", type=int, default=1800)
    p_c.add_argument("--n-clean", type=int, default=120)
    p_c.add_argument("--fetch-max", type=int, default=40)
    p_c.add_argument("--seed", type=int, default=42)
    p_c.add_argument("--status-workers", type=int, default=6)

    p_s = sub.add_parser("score", help="Score cached cohort PGNs in parallel.")
    p_s.add_argument("--out-dir", default="cheat_detection/runs/ban_benchmark")
    p_s.add_argument("--max-games", type=int, default=20)
    p_s.add_argument("--workers", type=int, default=10)
    p_s.add_argument("--index", default=str(DEFAULT_INDEX_PATH))
    p_s.add_argument("--force", action="store_true", help="Re-score all accounts (ignoring cache).")

    p_e = sub.add_parser("eval", help="Evaluate scored cohort and print metrics.")
    p_e.add_argument("--out-dir", default="cheat_detection/runs/ban_benchmark")
    p_e.add_argument("--windows", type=int, nargs="+", default=[5, 10, 15, 20])
    p_e.add_argument("--primary-window", type=int, default=20)
    p_e.add_argument("--min-games", type=int, default=10)
    p_e.add_argument("--label-filter", choices=["same_tc", "same_tc_both", "all"], default="same_tc")
    p_e.add_argument("--tc-min-share", type=float, default=0.5)
    p_e.add_argument("--n-boot", type=int, default=1000)
    p_e.add_argument("--allow-baseline-overlap", action="store_true")

    p_bl = sub.add_parser("build-baseline-lichess", help="Fetch independent clean Lichess 0.01s baseline PGNs.")
    p_bl.add_argument("--status-json", required=True)
    p_bl.add_argument("--out-dir", required=True)
    p_bl.add_argument("--eval-manifest", nargs="+", required=True)
    p_bl.add_argument("--tc", default="60+0")
    p_bl.add_argument("--perf-type", default="bullet")
    p_bl.add_argument("--min-rating", type=int, default=2200)
    p_bl.add_argument("--min-clean-games", type=int, default=200)
    p_bl.add_argument("--n-clean", type=int, default=130)
    p_bl.add_argument("--fetch-max", type=int, default=40)
    p_bl.add_argument("--seed", type=int, default=99)
    p_bl.add_argument("--sleep", type=float, default=0.25)

    p_bc = sub.add_parser("build-baseline-chesscom", help="Fetch independent clean Chess.com baseline PGNs.")
    p_bc.add_argument("--status-json", required=True)
    p_bc.add_argument("--out-dir", required=True)
    p_bc.add_argument("--eval-manifest", nargs="+", required=True)
    p_bc.add_argument("--tc", default="60+0")
    p_bc.add_argument("--perf-type", default="bullet")
    p_bc.add_argument("--min-rating", type=int, default=2200)
    p_bc.add_argument("--n-clean", type=int, default=130)
    p_bc.add_argument("--fetch-max", type=int, default=40)
    p_bc.add_argument("--seed", type=int, default=99)
    p_bc.add_argument("--workers", type=int, default=4)

    p_et = sub.add_parser("enrich-tc-stats", help="Attach bullet share / TC counts to an eval manifest.")
    p_et.add_argument("--manifest", required=True)
    p_et.add_argument("--workers", type=int, default=4)
    p_et.add_argument("--force", action="store_true")

    p_eu = sub.add_parser("extract-baseline-units", help="Extract IndexedUnits from a baseline manifest.")
    p_eu.add_argument("--manifest", required=True)
    p_eu.add_argument("--out", required=True)
    p_eu.add_argument("--max-games", type=int, default=20)
    p_eu.add_argument("--workers", type=int, default=10)

    p_ri = sub.add_parser("rebuild-index", help="Replace baseline sites and exclude eval accounts from context index.")
    p_ri.add_argument("--baseline-units", nargs="+", required=True)
    p_ri.add_argument("--exclude-manifest", nargs="+", required=True)
    p_ri.add_argument("--index", default=str(DEFAULT_INDEX_PATH))
    p_ri.add_argument("--units-store", default=str(DEFAULT_UNITS_STORE))

    args = ap.parse_args()
    out_dir = Path(args.out_dir) if hasattr(args, "out_dir") else Path(".")

    if args.cmd == "build-lichess":
        build_lichess_cohort(
            status_json=Path(args.status_json),
            out_dir=out_dir,
            tc=args.tc,
            perf_type=args.perf_type,
            min_rating=args.min_rating,
            min_banned_games=args.min_banned_games,
            min_clean_games=args.min_clean_games,
            n_clean=args.n_clean,
            fetch_max=args.fetch_max,
            seed=args.seed,
            sleep_secs=args.sleep,
        )
    elif args.cmd == "build-chesscom":
        build_chesscom_cohort(
            out_dir=out_dir,
            tc=args.tc,
            perf_type=args.perf_type,
            min_rating=args.min_rating,
            max_rating=args.max_rating,
            scan_limit=args.scan_limit,
            n_clean=args.n_clean,
            fetch_max=args.fetch_max,
            seed=args.seed,
            status_workers=args.status_workers,
        )
    elif args.cmd == "score":
        score_cohort(
            out_dir=out_dir,
            max_games=args.max_games,
            workers=args.workers,
            index_path=Path(args.index),
            force=args.force,
        )
    elif args.cmd == "eval":
        evaluate_benchmark(
            out_dir=out_dir,
            windows=args.windows,
            primary_window=args.primary_window,
            min_games_for_primary=args.min_games,
            label_filter=args.label_filter,
            tc_min_share=args.tc_min_share,
            n_boot=args.n_boot,
            check_leakage=not args.allow_baseline_overlap,
        )
    elif args.cmd == "build-baseline-lichess":
        build_baseline_lichess(
            status_json=Path(args.status_json),
            out_dir=out_dir,
            eval_manifests=[Path(p) for p in args.eval_manifest],
            tc=args.tc,
            perf_type=args.perf_type,
            min_rating=args.min_rating,
            min_clean_games=args.min_clean_games,
            n_clean=args.n_clean,
            fetch_max=args.fetch_max,
            seed=args.seed,
            sleep_secs=args.sleep,
        )
    elif args.cmd == "build-baseline-chesscom":
        build_baseline_chesscom(
            status_json=Path(args.status_json),
            out_dir=out_dir,
            eval_manifests=[Path(p) for p in args.eval_manifest],
            tc=args.tc,
            perf_type=args.perf_type,
            min_rating=args.min_rating,
            n_clean=args.n_clean,
            fetch_max=args.fetch_max,
            seed=args.seed,
            workers=args.workers,
        )
    elif args.cmd == "enrich-tc-stats":
        enrich_manifest_tc_stats(
            Path(args.manifest), workers=args.workers, force=args.force
        )
    elif args.cmd == "extract-baseline-units":
        extract_baseline_units(
            manifest_path=Path(args.manifest),
            out_path=Path(args.out),
            max_games=args.max_games,
            workers=args.workers,
        )
    elif args.cmd == "rebuild-index":
        rebuild_context_index_with_baseline(
            baseline_units_paths=[Path(p) for p in args.baseline_units],
            exclude_manifests=[Path(p) for p in args.exclude_manifest],
            out_index_path=Path(args.index),
            units_store_path=Path(args.units_store),
        )


if __name__ == "__main__":
    main()
