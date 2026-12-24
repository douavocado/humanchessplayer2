"""Leave-One-Player-Out (LOPO) metric robustness audit & human peer comparison.

Answers two questions that single-baseline summary tables cannot:
  1. **Metric Robustness (False-Positive Rate on Real Innocent Humans):**
     Holding out each real human account from the corpus dispersion one at a
     time (Leave-One-Player-Out), what fraction of real innocent accounts get
     flagged (``|player_z| >= 2`` or outside band when ``between_std`` is noisy,
     and ``|player_z| >= 3``) on each feature?
  2. **Side-by-Side Human Peer Comparison:**
     How does a target bot/account compare across all human-likeness features against ``K``
     randomly sampled real human accounts from the rating band and/or specific
     requested usernames (drawn from the corpus or fetched live from Lichess /
     Chess.com)?

Usage:
    venv/bin/python -m cheat_detection.analyze peers \\
        --corpus cheat_detection/corpora/bullet_1plus0_2300_plus.pgn \\
        --rating 2500 2800 --tc 60+0 --min-games 20 --workers 6 \\
        --target-report cheat_detection/runs/audit_2026_12_21/live_report.json \\
        --random-peers 6 --seed 42 \\
        --out-json cheat_detection/runs/gui_peers/peer_audit.json \\
        --out-md cheat_detection/runs/gui_peers/peer_audit.md
"""
from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing as mp
import os
import random
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Self

import chess
import chess.engine
import chess.pgn
import numpy as np

from .config import AnalysisConfig
from .engine_analysis import (
    Candidate,
    EngineAnalyzer,
    PositionEval,
    _score_to_cp,
    open_cache_db,
)
from .features import FEATURE_KEYS
from .fetch_chesscom import fetch_chesscom_user_games
from .fetch_lichess import fetch_user_games, parse_time_control
from .pgn_loader import check_time_control, parse_game, parse_tc_seconds
from .pipeline import Unit, units_for_game
from .report import FEATURE_META


class _LazyEngineAnalyzer:
    """SQLite-cached analyser that spawns Stockfish lazily only on a cache miss."""

    _MEMO_MAX = 150_000

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self._db = open_cache_db(config)
        self._engine: chess.engine.SimpleEngine | None = None
        self._memo: dict[str, PositionEval] = {}
        self._pending: list[tuple[str, str]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.flush()
        self._db.close()
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    def _ensure_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.config.stockfish_path)
            self._engine.configure({
                "Threads": self.config.threads,
                "Hash": self.config.hash_mb,
            })
        return self._engine

    def flush(self) -> None:
        if self._pending:
            self._db.executemany(
                "INSERT OR IGNORE INTO evals VALUES (?, ?)", self._pending
            )
            self._db.commit()
            self._pending = []

    def analyse(self, fen: str) -> PositionEval:
        pe = self._memo.get(fen)
        if pe is not None:
            return pe
        row = self._db.execute("SELECT c FROM evals WHERE fen = ?", (fen,)).fetchone()
        if row is not None:
            pe = PositionEval([Candidate(m, int(cp)) for m, cp in json.loads(row[0])])
            if len(self._memo) >= self._MEMO_MAX:
                self._memo.clear()
            self._memo[fen] = pe
            return pe

        board = chess.Board(fen)
        if board.is_game_over():
            pe = PositionEval([])
        else:
            eng = self._ensure_engine()
            infos = eng.analyse(
                board,
                chess.engine.Limit(depth=self.config.depth),
                multipv=self.config.multipv,
            )
            cands = [
                Candidate(
                    move_uci=info["pv"][0].uci(),
                    cp=_score_to_cp(info["score"], board.turn, self.config.mate_cp),
                )
                for info in infos
                if info.get("pv") and info.get("score") is not None
            ]
            pe = PositionEval(cands)

        if len(self._memo) >= self._MEMO_MAX:
            self._memo.clear()
        self._memo[fen] = pe
        self._pending.append(
            (fen, json.dumps([[c.move_uci, c.cp] for c in pe.candidates]))
        )
        if len(self._pending) >= 200:
            self.flush()
        return pe

    def eval_after_move(self, fen: str, move_uci: str) -> int | None:
        pe = self.analyse(fen)
        direct = pe.cp_for(move_uci)
        if direct is not None:
            return direct
        board = chess.Board(fen)
        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError:
            return None
        if move not in board.legal_moves:
            return None
        board.push(move)
        after = self.analyse(board.fen())
        return -after.best_cp() if after.candidates else None


def _split_pgn_text(pgn_path: str, n_chunks: int, max_games: int | None = None) -> list[str]:
    with open(pgn_path, encoding="utf-8", errors="replace") as fh:
        raw = fh.read()
    if not raw.strip():
        return []
    parts = raw.split("\n[Event ")
    games = [parts[0]] + ["[Event " + p for p in parts[1:]]
    if max_games is not None:
        games = games[:max_games]
    step = max(1, (len(games) + n_chunks - 1) // n_chunks)
    return ["\n".join(games[i:i + step]) for i in range(0, len(games), step) if games[i:i + step]]


def _chunk_worker(args: tuple) -> list[Unit]:
    chunk_txt, cfg, rating_band, player_filter, min_moves = args
    out: list[Unit] = []
    fh = io.StringIO(chunk_txt)
    with _LazyEngineAnalyzer(cfg) as analyzer:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            rec = parse_game(g)
            if rec is None:
                continue
            if not check_time_control(rec, cfg.initial_time, strict=cfg.strict_tc):
                continue
            out.extend(
                units_for_game(
                    rec,
                    analyzer,
                    cfg,
                    player_filter=player_filter,
                    rating_band=rating_band,
                    min_moves=min_moves,
                )
            )
    return out


def collect_units_fast(
    pgn_path: str,
    cfg: AnalysisConfig,
    *,
    rating_band: tuple[int, int] | None = None,
    player_filter: set[str] | None = None,
    max_games: int | None = None,
    min_moves: int = 10,
) -> list[Unit]:
    """Chunked parallel unit collector that avoids spawning Stockfish on cache hits."""
    open_cache_db(cfg).close()
    workers = max(1, cfg.workers)
    chunks = _split_pgn_text(pgn_path, max(1, workers * 2), max_games=max_games)
    if not chunks:
        return []
    tasks = [(c, cfg, rating_band, player_filter, min_moves) for c in chunks]
    if workers <= 1 or len(tasks) == 1:
        parts = [_chunk_worker(t) for t in tasks]
    else:
        n_w = min(workers, len(tasks))
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_w) as pool:
            parts = pool.map(_chunk_worker, tasks)
    return [u for part in parts for u in part]


def _summarize_account_units(player: str, units: list[Unit], source: str = "corpus") -> dict[str, Any]:
    elos = [u.elo for u in units if u.elo is not None]
    feats: dict[str, dict[str, float | int | None]] = {}
    for k in FEATURE_KEYS:
        vals = [float(u.features[k]) for u in units if u.features.get(k) is not None]
        if not vals:
            feats[k] = {"mean": None, "std": None, "n": 0}
        else:
            arr = np.asarray(vals, dtype=float)
            feats[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) >= 2 else 0.0,
                "n": len(arr),
            }
    return {
        "player": player,
        "source": source,
        "n_games": len(units),
        "elo_mean": float(np.mean(elos)) if elos else None,
        "features": feats,
    }


def _account_from_report_json(report_path: str, label: str | None = None) -> dict[str, Any]:
    with open(report_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    rep = raw["baseline_report"] if ("baseline_report" in raw and "features" not in raw) else raw
    feats: dict[str, dict[str, float | int | None]] = {}
    for f in rep.get("features", []):
        k = f["key"]
        feats[k] = {
            "mean": f.get("bot_value"),
            "std": f.get("bot_std"),
            "n": int(f.get("bot_n") or 0),
        }
    for k in FEATURE_KEYS:
        feats.setdefault(k, {"mean": None, "std": None, "n": 0})
    name = label or os.path.splitext(os.path.basename(report_path))[0]
    n_units = int((rep.get("bot") or {}).get("n_units") or 0)
    return {
        "player": name,
        "source": "target",
        "n_games": n_units,
        "elo_mean": None,
        "features": feats,
    }


def _fit_dispersion_from_summaries(
    accounts: Sequence[dict[str, Any]],
    *,
    exclude_player: str | None = None,
    min_games: int = 12,
) -> dict[str, dict[str, float]]:
    excl = exclude_player.lower() if exclude_player else None
    keep = [
        a for a in accounts
        if a["n_games"] >= min_games and (excl is None or a["player"].lower() != excl)
    ]
    disp: dict[str, dict[str, float]] = {}
    for k in FEATURE_KEYS:
        means: list[float] = []
        sampvars: list[float] = []
        for a in keep:
            fs = a["features"].get(k) or {}
            m, s, n = fs.get("mean"), fs.get("std"), int(fs.get("n") or 0)
            if m is None or n < max(3, min_games // 2):
                continue
            means.append(float(m))
            sampvars.append(((float(s) ** 2) / n) if (s is not None and n >= 2) else 0.0)
        if len(means) < 5:
            continue
        arr = np.asarray(means, dtype=float)
        raw_var = float(arr.var(ddof=1))
        noise = float(np.mean(sampvars))
        disp[k] = {
            "n_players": float(len(arr)),
            "pop_mean": float(arr.mean()),
            "between_std": max(raw_var - noise, 1e-12) ** 0.5,
            "raw_std_of_means": max(raw_var, 1e-12) ** 0.5,
            "band_2p5": float(np.percentile(arr, 2.5)),
            "band_97p5": float(np.percentile(arr, 97.5)),
        }
    return disp


def score_summary_against_dispersion(
    acct: dict[str, Any], disp: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """Apply the finite-sample calibrated ``outlier_check`` rules to an account summary."""
    pzs: dict[str, float | None] = {}
    in_bands: dict[str, bool] = {}
    outliers: list[str] = []
    abs_pzs: list[float] = []

    for k in FEATURE_KEYS:
        fs = acct["features"].get(k) or {}
        val = fs.get("mean")
        std = fs.get("std")
        n = int(fs.get("n") or 0)
        d = disp.get(k)
        if val is None or n < 1 or not d:
            pzs[k] = None
            continue
        in_b = bool(d["band_2p5"] <= val <= d["band_97p5"])
        in_bands[k] = in_b
        if d["between_std"] > 0.5 * d["raw_std_of_means"]:
            se2 = ((float(std) ** 2) / n) if (std is not None and n >= 2) else 0.0
            pred_std = math.sqrt(d["between_std"] ** 2 + se2)
            pz = (float(val) - d["pop_mean"]) / pred_std
            pzs[k] = pz
            abs_pzs.append(abs(pz))
            if abs(pz) >= 2.0:
                outliers.append(k)
        else:
            pzs[k] = None
            if not in_b:
                outliers.append(k)

    worst_feat = None
    max_pz = 0.0
    for k, v in pzs.items():
        if v is not None and abs(v) > max_pz:
            max_pz = abs(v)
            worst_feat = k

    return {
        **acct,
        "player_z": pzs,
        "in_band": in_bands,
        "outliers": outliers,
        "n_outliers": len(outliers),
        "mean_abs_pz": float(np.mean(abs_pzs)) if abs_pzs else 0.0,
        "max_abs_pz": float(max_pz),
        "worst_feature": worst_feat,
    }


def _perf_for_tc(initial_time: float) -> str:
    if initial_time < 180:
        return "bullet"
    if initial_time < 480:
        return "blitz"
    return "rapid"


def run_peer_audit(
    corpus_pgn: str,
    rating_band: tuple[int, int],
    cfg: AnalysisConfig,
    *,
    tc_str: str = "60+0",
    min_games: int = 20,
    max_corpus_games: int | None = None,
    target_report: str | None = None,
    target_pgn: str | None = None,
    target_players: Sequence[str] | None = None,
    target_label: str | None = None,
    peer_users: Sequence[str] | None = None,
    fetch_missing_peers: bool = True,
    peer_site: str = "lichess",
    peer_max_games: int = 60,
    random_peers: int = 6,
    seed: int = 42,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run LOPO metric robustness + side-by-side human peer comparison."""
    log = on_log or (lambda _m: None)
    t0 = time.perf_counter()

    # Collect all corpus units matching time control; keep both band units and
    # any specifically requested peer usernames even if their Elo sits slightly outside band.
    requested_low = {u.strip().lower() for u in (peer_users or []) if u.strip()}
    log(
        f"Loading corpus {corpus_pgn} (TC={tc_str}, band={rating_band[0]}-{rating_band[1]}, "
        f"workers={cfg.workers})..."
    )
    all_units = collect_units_fast(
        corpus_pgn,
        cfg,
        rating_band=None if requested_low else rating_band,
        max_games=max_corpus_games,
    )

    by_band_player: dict[str, list[Unit]] = defaultdict(list)
    by_any_player: dict[str, list[Unit]] = defaultdict(list)
    canonical_name: dict[str, str] = {}

    for u in all_units:
        low = u.player.lower()
        canonical_name.setdefault(low, u.player)
        if low in requested_low:
            by_any_player[low].append(u)
        if u.elo is not None and rating_band[0] <= u.elo <= rating_band[1]:
            by_band_player[low].append(u)

    qual_summaries: list[dict[str, Any]] = []
    for low, units in sorted(by_band_player.items()):
        if len(units) >= min_games:
            qual_summaries.append(
                _summarize_account_units(canonical_name[low], units, source="corpus")
            )

    log(
        f"Corpus loaded in {time.perf_counter() - t0:.1f}s: "
        f"{sum(len(v) for v in by_band_player.values())} band units across "
        f"{len(by_band_player)} accounts ({len(qual_summaries)} with >= {min_games} games)."
    )
    if len(qual_summaries) < 6:
        raise ValueError(
            f"Only {len(qual_summaries)} accounts have >= {min_games} games in "
            f"{rating_band[0]}-{rating_band[1]} (need >= 6 for Leave-One-Player-Out dispersion). "
            f"Lower --min-games or widen --rating."
        )

    full_disp = _fit_dispersion_from_summaries(qual_summaries, min_games=min_games)

    # Leave-One-Player-Out scoring of every qualifying real human account
    log(f"Running Leave-One-Player-Out robustness check across {len(qual_summaries)} accounts...")
    scored_corpus: list[dict[str, Any]] = []
    feat_eval_n: dict[str, int] = defaultdict(int)
    feat_out_hits: dict[str, int] = defaultdict(int)
    feat_3sig_hits: dict[str, int] = defaultdict(int)

    for acct in qual_summaries:
        disp_lopo = _fit_dispersion_from_summaries(
            qual_summaries, exclude_player=acct["player"], min_games=min_games
        )
        scored = score_summary_against_dispersion(acct, disp_lopo)
        scored_corpus.append(scored)
        for k in FEATURE_KEYS:
            fs = acct["features"].get(k) or {}
            if fs.get("mean") is not None and int(fs.get("n") or 0) >= 3 and k in disp_lopo:
                feat_eval_n[k] += 1
                if k in scored["outliers"]:
                    feat_out_hits[k] += 1
                pz_v = scored["player_z"].get(k)
                if pz_v is not None and abs(pz_v) >= 3.0:
                    feat_3sig_hits[k] += 1

    # Target bot / account
    target_scored: dict[str, Any] | None = None
    if target_report:
        t_sum = _account_from_report_json(target_report, label=target_label)
        target_scored = score_summary_against_dispersion(t_sum, full_disp)
        log(
            f"Scored target report '{target_scored['player']}' (n={target_scored['n_games']}): "
            f"{target_scored['n_outliers']} outliers, mean|pz|={target_scored['mean_abs_pz']:.3f}."
        )
    elif target_pgn:
        p_filt = {p.lower() for p in target_players} if target_players else None
        t_units = collect_units_fast(target_pgn, cfg, player_filter=p_filt)
        if t_units:
            lbl = target_label or (
                "+".join(target_players) if target_players else os.path.basename(target_pgn)
            )
            t_sum = _summarize_account_units(lbl, t_units, source="target")
            target_scored = score_summary_against_dispersion(t_sum, full_disp)
            log(
                f"Scored target PGN '{lbl}' (n={len(t_units)}): "
                f"{target_scored['n_outliers']} outliers, mean|pz|={target_scored['mean_abs_pz']:.3f}."
            )

    # Extra specified peer usernames (from corpus even if < min_games, or fetched live)
    extra_peers: dict[str, dict[str, Any]] = {}
    corpus_by_low = {a["player"].lower(): a for a in scored_corpus}
    for raw_u in peer_users or []:
        uname = raw_u.strip()
        if not uname:
            continue
        low = uname.lower()
        if low in corpus_by_low:
            continue
        units_found = by_band_player.get(low) or by_any_player.get(low) or []
        if units_found:
            log(f"Found specified peer '{canonical_name[low]}' in corpus ({len(units_found)} games).")
            s_acct = _summarize_account_units(
                canonical_name[low], units_found, source="corpus_specified"
            )
            extra_peers[low] = score_summary_against_dispersion(s_acct, full_disp)
        elif fetch_missing_peers:
            log(
                f"Specified peer '{uname}' not in corpus; fetching up to {peer_max_games} "
                f"{tc_str} games from {peer_site}..."
            )
            with tempfile.TemporaryDirectory() as td:
                tmp_pgn = os.path.join(td, f"{low}.pgn")
                perf = _perf_for_tc(cfg.initial_time)
                base_s, inc_s = parse_time_control(tc_str)
                norm_tc = f"{base_s}+{inc_s}"
                try:
                    if peer_site == "chess_com":
                        n_dl = fetch_chesscom_user_games(
                            uname,
                            tmp_pgn,
                            max_games=peer_max_games,
                            perf_type=perf,
                            time_control=norm_tc,
                            on_log=log,
                        )
                    else:
                        n_dl = fetch_user_games(
                            uname,
                            tmp_pgn,
                            max_games=peer_max_games,
                            perf_type=perf,
                            time_control=norm_tc,
                            on_log=log,
                        )
                except (OSError, ValueError) as exc:
                    log(f"WARNING: failed to fetch '{uname}' from {peer_site}: {exc}")
                    continue
                if n_dl <= 0 or not os.path.exists(tmp_pgn):
                    log(f"WARNING: 0 qualifying {norm_tc} games found for '{uname}' on {peer_site}.")
                    continue
                with EngineAnalyzer(cfg) as analyzer:
                    from .pipeline import iter_units

                    f_units = list(
                        iter_units(tmp_pgn, analyzer, cfg, player_filter={low})
                    )
                if not f_units:
                    log(f"WARNING: 0 analysable units for '{uname}'.")
                    continue
                s_acct = _summarize_account_units(
                    f_units[0].player, f_units, source=f"live_{peer_site}"
                )
                extra_peers[low] = score_summary_against_dispersion(s_acct, full_disp)
                log(
                    f"Scored live peer '{s_acct['player']}' ({len(f_units)} games): "
                    f"{extra_peers[low]['n_outliers']} outliers, "
                    f"mean|pz|={extra_peers[low]['mean_abs_pz']:.3f}."
                )
        else:
            log(f"WARNING: specified peer '{uname}' not found in corpus (live fetch disabled).")

    # Per-feature LOPO robustness summary + target percentile among human accounts
    lopo_features: list[dict[str, Any]] = []
    for k in FEATURE_KEYS:
        d = full_disp.get(k)
        n_ev = feat_eval_n.get(k, 0)
        h_means = [
            float(a["features"][k]["mean"])
            for a in scored_corpus
            if a["features"].get(k, {}).get("mean") is not None
        ]
        t_val = (
            target_scored["features"].get(k, {}).get("mean")
            if target_scored is not None
            else None
        )
        t_pz = target_scored["player_z"].get(k) if target_scored is not None else None
        t_out = (k in target_scored["outliers"]) if target_scored is not None else False
        t_pct = None
        if t_val is not None and h_means:
            t_pct = float(100.0 * sum(1 for hm in h_means if hm <= float(t_val)) / len(h_means))

        lopo_features.append({
            "key": k,
            "label": FEATURE_META.get(k, (k, ""))[0],
            "n_accounts": n_ev,
            "pop_mean": d["pop_mean"] if d else None,
            "between_std": d["between_std"] if d else None,
            "raw_std_of_means": d["raw_std_of_means"] if d else None,
            "bt_to_raw": (
                (d["between_std"] / d["raw_std_of_means"])
                if (d and d["raw_std_of_means"] > 0)
                else None
            ),
            "band_2p5": d["band_2p5"] if d else None,
            "band_97p5": d["band_97p5"] if d else None,
            "fpr_2sigma_pct": (100.0 * feat_out_hits[k] / n_ev) if n_ev else None,
            "fpr_3sigma_pct": (100.0 * feat_3sig_hits[k] / n_ev) if n_ev else None,
            "human_account_means": [round(x, 6) for x in h_means],
            "target_value": t_val,
            "target_pz": t_pz,
            "target_outlier": t_out,
            "target_human_pct": t_pct,
        })

    out_Counts = [a["n_outliers"] for a in scored_corpus]
    max_Pzs = [a["max_abs_pz"] for a in scored_corpus]
    mean_Pzs = [a["mean_abs_pz"] for a in scored_corpus]

    audit: dict[str, Any] = {
        "corpus_pgn": corpus_pgn,
        "tc": tc_str,
        "initial_time": cfg.initial_time,
        "rating_band": list(rating_band),
        "min_games": min_games,
        "n_qualifying_accounts": len(scored_corpus),
        "human_account_summary": {
            "outliers_median": float(np.median(out_Counts)),
            "outliers_mean": float(np.mean(out_Counts)),
            "outliers_p90": float(np.percentile(out_Counts, 90)),
            "outliers_p95": float(np.percentile(out_Counts, 95)),
            "mean_abs_pz_median": float(np.median(mean_Pzs)),
            "max_abs_pz_median": float(np.median(max_Pzs)),
            "max_abs_pz_p95": float(np.percentile(max_Pzs, 95)),
        },
        "target": target_scored,
        "lopo_features": lopo_features,
        "corpus_accounts": scored_corpus,
        "extra_peers": list(extra_peers.values()),
        "selection_params": {
            "random_peers": random_peers,
            "peer_users": list(peer_users or []),
            "seed": seed,
        },
    }
    audit["selected_peers"] = select_peers(
        audit, random_peers=random_peers, peer_users=peer_users, seed=seed
    )
    return audit


def retarget_peer_audit(
    audit: dict[str, Any], target_report: str, *, label: str | None = None
) -> dict[str, Any]:
    """Re-score a different saved ``target_report`` JSON against an already-loaded audit in memory."""
    corpus_accts: list[dict[str, Any]] = list(audit.get("corpus_accounts") or [])
    min_g = int(audit.get("min_games") or 12)
    full_disp = _fit_dispersion_from_summaries(corpus_accts, min_games=min_g)
    t_sum = _account_from_report_json(target_report, label=label)
    target_scored = score_summary_against_dispersion(t_sum, full_disp)
    audit["target"] = target_scored

    for lf in audit.get("lopo_features") or []:
        k = lf["key"]
        h_means = lf.get("human_account_means") or []
        t_val = (target_scored["features"].get(k) or {}).get("mean")
        lf["target_value"] = t_val
        lf["target_pz"] = target_scored["player_z"].get(k)
        lf["target_outlier"] = k in target_scored["outliers"]
        lf["target_human_pct"] = (
            float(100.0 * sum(1 for hm in h_means if hm <= float(t_val)) / len(h_means))
            if (t_val is not None and h_means)
            else None
        )
    return audit


def select_peers(
    audit: dict[str, Any],
    *,
    random_peers: int = 6,
    peer_users: Sequence[str] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select specified usernames + ``random_peers`` random accounts from a loaded audit."""
    corpus_accts: list[dict[str, Any]] = list(audit.get("corpus_accounts") or [])
    extra_accts: list[dict[str, Any]] = list(audit.get("extra_peers") or [])
    by_low = {a["player"].lower(): a for a in corpus_accts}
    for e in extra_accts:
        by_low.setdefault(e["player"].lower(), e)

    chosen: list[dict[str, Any]] = []
    chosen_low: set[str] = set()
    target = audit.get("target")
    target_low = target["player"].lower() if target else None

    for raw in peer_users or []:
        u = raw.strip().lower()
        if u and u in by_low and u not in chosen_low:
            acct = dict(by_low[u])
            acct["peer_role"] = "specified"
            chosen.append(acct)
            chosen_low.add(u)

    pool = [
        a for a in corpus_accts
        if a["player"].lower() not in chosen_low and a["player"].lower() != target_low
    ]
    if random_peers > 0 and pool:
        rng = random.Random(seed)
        k = min(int(random_peers), len(pool))
        for a in rng.sample(pool, k):
            acct = dict(a)
            acct["peer_role"] = "random"
            chosen.append(acct)
            chosen_low.add(a["player"].lower())

    return chosen


def format_peer_audit_markdown(audit: dict[str, Any]) -> str:
    hs = audit["human_account_summary"]
    target = audit.get("target")
    peers = audit.get("selected_peers") or []
    n_features = len(audit.get("lopo_features") or []) or len(FEATURE_KEYS)
    lines = [
        "# Human Peer Comparison & LOPO Metric Robustness Audit",
        "",
        (
            f"- Corpus: `{audit['corpus_pgn']}` | TC `{audit['tc']}` | "
            f"Band `{audit['rating_band'][0]}–{audit['rating_band'][1]}` | "
            f"Qualifying accounts (`n >= {audit['min_games']}`): **{audit['n_qualifying_accounts']}**"
        ),
        (
            f"- Held-out innocent human account distribution: "
            f"outliers/{n_features} median `{hs['outliers_median']:.1f}` (mean `{hs['outliers_mean']:.2f}`, "
            f"p95 `{hs['outliers_p95']:.1f}`), median `mean|pz| = {hs['mean_abs_pz_median']:.2f}`, "
            f"p95 `max|pz| = {hs['max_abs_pz_p95']:.2f}`"
        ),
    ]
    if target:
        lines.append(
            f"- Target **`{target['player']}`** (`n={target['n_games']}`): "
            f"**{target['n_outliers']}** outlier(s), `mean|pz| = {target['mean_abs_pz']:.3f}`, "
            f"`max|pz| = {target['max_abs_pz']:.2f}` (`{target.get('worst_feature') or 'none'}`)"
        )
    lines.append("")

    # 1. Account overview table (Target + Selected Human Peers)
    accts_to_show = ([target] if target else []) + peers
    if accts_to_show:
        lines.extend([
            "## Account Summary: Target vs. Selected Real Human Peers",
            "",
            f"| Account | Role | Elo | Games | Outliers (/{n_features}) | mean\\|pz\\| | max\\|pz\\| | Top Divergent Feature |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for a in accts_to_show:
            role = "TARGET" if a is target else a.get("peer_role", a.get("source", "peer"))
            elo_s = f"{a['elo_mean']:.0f}" if a.get("elo_mean") is not None else "—"
            wf = a.get("worst_feature") or "—"
            lines.append(
                f"| **{a['player']}** | {role} | {elo_s} | {a['n_games']} "
                f"| {a['n_outliers']} | {a['mean_abs_pz']:.3f} | {a['max_abs_pz']:.2f} | `{wf}` |"
            )
        lines.append("")

    # 2. LOPO Metric Robustness Table
    lines.extend([
        "## Leave-One-Player-Out (LOPO) Metric Robustness Across Real Human Accounts",
        "",
        "| Feature | nAcc | Human Pop ± bt_sd | SNR (bt/raw) | LOPO FPR (≥2σ) | LOPO (≥3σ) | Target (pz / pct) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for lf in audit["lopo_features"]:
        pm = f"{lf['pop_mean']:.3f} ± {lf['between_std']:.3f}" if lf["pop_mean"] is not None else "n/a"
        snr = f"{lf['bt_to_raw']:.2f}" if lf["bt_to_raw"] is not None else "n/a"
        f2 = f"{lf['fpr_2sigma_pct']:.1f}%" if lf["fpr_2sigma_pct"] is not None else "n/a"
        f3 = f"{lf['fpr_3sigma_pct']:.1f}%" if lf["fpr_3sigma_pct"] is not None else "n/a"
        if lf["target_value"] is not None:
            pz_s = f"{lf['target_pz']:+.2f}" if lf["target_pz"] is not None else "band"
            pct_s = f"p{lf['target_human_pct']:.0f}" if lf["target_human_pct"] is not None else ""
            flag = " ⚑" if lf["target_outlier"] else ""
            t_col = f"{lf['target_value']:.3f} ({pz_s}, {pct_s}){flag}"
        else:
            t_col = "—"
        lines.append(
            f"| {lf['label']} (`{lf['key']}`) | {lf['n_accounts']} | {pm} | {snr} | {f2} | {f3} | {t_col} |"
        )
    lines.append("")
    return "\n".join(lines)


def add_peers_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--corpus", required=True, help="human corpus PGN for LOPO & random peers")
    p.add_argument("--rating", type=int, nargs=2, default=[2500, 2800], metavar=("MIN", "MAX"),
                   help="rating band for qualifying human accounts (default: 2500 2800)")
    p.add_argument("--tc", default="60+0", help="exact time control (default: 60+0)")
    p.add_argument("--allow-tc-mismatch", action="store_true")
    p.add_argument("--min-games", type=int, default=20,
                   help="minimum games per corpus account for dispersion & LOPO (default: 20)")
    p.add_argument("--max-corpus-games", type=int, help="optional cap on corpus games read")
    p.add_argument("--target-report", help="saved report JSON (Diagnostic or Off-Policy) to compare")
    p.add_argument("--target-pgn", help="alternative: target PGN to analyse and compare")
    p.add_argument("--target-player", nargs="+", help="player name(s) in --target-pgn")
    p.add_argument("--target-label", help="display name for target")
    p.add_argument("--random-peers", type=int, default=6,
                   help="number of random real human accounts to sample for side-by-side comparison")
    p.add_argument("--peer-users", nargs="+",
                   help="specific human username(s) to compare (from corpus or fetched live)")
    p.add_argument("--no-fetch-missing", action="store_true",
                   help="do not fetch missing --peer-users from live Lichess/Chess.com APIs")
    p.add_argument("--peer-site", choices=["lichess", "chess_com"], default="lichess",
                   help="site to fetch missing --peer-users from (default: lichess)")
    p.add_argument("--peer-max-games", type=int, default=60,
                   help="max games to fetch per live peer user (default: 60)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for random peer sampling")
    p.add_argument("--workers", type=int, default=4, help="parallel workers (default: 4)")
    p.add_argument("--depth", type=int, help="Stockfish depth on cache misses (default: 10)")
    p.add_argument("--threads", type=int, help="Stockfish threads per worker (default: 2)")
    p.add_argument("--out-json", help="write full peer audit JSON here")
    p.add_argument("--out-md", help="write markdown report here")


def run_peers_from_args(args: argparse.Namespace) -> int:
    cfg = AnalysisConfig(
        initial_time=parse_tc_seconds(args.tc),
        strict_tc=not getattr(args, "allow_tc_mismatch", False),
        workers=max(1, int(args.workers or 1)),
    )
    if getattr(args, "depth", None) is not None:
        cfg.depth = args.depth
    if getattr(args, "threads", None) is not None:
        cfg.threads = args.threads

    peer_users: list[str] = []
    for raw in getattr(args, "peer_users", None) or []:
        for part in raw.split(","):
            if part.strip():
                peer_users.append(part.strip())

    audit = run_peer_audit(
        args.corpus,
        (int(args.rating[0]), int(args.rating[1])),
        cfg,
        tc_str=args.tc,
        min_games=int(args.min_games),
        max_corpus_games=args.max_corpus_games,
        target_report=args.target_report,
        target_pgn=args.target_pgn,
        target_players=args.target_player,
        target_label=args.target_label,
        peer_users=peer_users,
        fetch_missing_peers=not getattr(args, "no_fetch_missing", False),
        peer_site=args.peer_site,
        peer_max_games=int(args.peer_max_games),
        random_peers=int(args.random_peers),
        seed=int(args.seed),
        on_log=print,
    )
    md = format_peer_audit_markdown(audit)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"Wrote peer audit markdown -> {args.out_md}")
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(audit, fh, indent=2)
        print(f"Wrote peer audit JSON -> {args.out_json}")
    if not args.out_md and not args.out_json:
        print(md)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="cheat_detection.peer_audit",
        description="Leave-One-Player-Out metric robustness & human peer comparison.",
    )
    add_peers_args(p)
    return run_peers_from_args(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
