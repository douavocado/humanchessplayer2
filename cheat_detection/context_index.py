"""Multi-factor context-conditioned human baseline index.

Conditions all human-likeness features jointly on four game-context axes:
1. ``effective_tc``: mover's actual starting clock + increment (e.g. ``60+0``,
   ``90+0`` for a berserked ``180+0``/``180+2`` arena game, ``180+0``, ``180+2``,
   ``300+0``, ``30+0``).
2. ``berserk_mode``: ``equal_clock``, ``self_berserk``, ``opp_berserk``, or
   ``both_berserk`` (halved symmetric clock).
3. ``self_band``: ``1700_2000``, ``2000_2300``, ``2300_2550``, ``2550_2800``,
   ``2800_plus``.
4. ``diff_bucket`` (``self_elo - opp_elo``):
   - ``underdog`` (``< -150``)
   - ``peer`` (``-150 .. +150``)
   - ``favorite`` (``+151 .. +400``)
   - ``heavy_mismatch`` (``> +400``, common in Arena tournaments)

Cells are stored across a 5-level hierarchy with Empirical-Bayes shrinkage
toward parent cells so sparse combinations (e.g. ``90+0 | self_berserk |
2300_2550 | heavy_mismatch``) borrow stability smoothly without cliff jumps.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import subprocess
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import chess

from .config import AnalysisConfig
from .engine_analysis import Candidate, EngineAnalyzer, PositionEval
from .features import (
    FEATURE_KEYS,
    MoveFeatures,
    aggregate_features,
    compute_timing_sufficient_stats,
    extract_move_features,
    get_policy_model,
)
from .pgn_loader import GameRecord as PgnGameRecord
from .pgn_loader import iter_games

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INDEX_PATH = Path(__file__).resolve().parent / "baselines" / "context_index.json"
DEFAULT_UNITS_STORE = Path(__file__).resolve().parent / "baselines" / "context_units.jsonl"

CANONICAL_BASE_SECS = (15, 30, 45, 60, 90, 120, 150, 180, 240, 300, 600, 900)

SELF_BANDS: tuple[tuple[str, int, int | None], ...] = (
    ("1700_2000", 0, 1999),
    ("2000_2300", 2000, 2299),
    ("2300_2550", 2300, 2549),
    ("2550_2800", 2550, 2799),
    ("2800_plus", 2800, None),
)

DIFF_BUCKETS: tuple[str, ...] = (
    "underdog",
    "peer",
    "favorite",
    "heavy_mismatch",
)


def classify_self_band(elo: int | None) -> str:
    if elo is None:
        return "2300_2550"
    for name, lo, hi in SELF_BANDS:
        if elo >= lo and (hi is None or elo <= hi):
            return name
    return "2300_2550"


def classify_diff_bucket(self_elo: int | None, opp_elo: int | None) -> str:
    if self_elo is None or opp_elo is None:
        return "any"
    diff = int(self_elo) - int(opp_elo)
    if diff < -150:
        return "underdog"
    if diff <= 150:
        return "peer"
    if diff <= 400:
        return "favorite"
    return "heavy_mismatch"


def snap_base_seconds(raw_secs: float | None) -> int | None:
    """Snap slightly noisy clock readings (e.g. 89s or 59s) to canonical base clocks."""
    if raw_secs is None or raw_secs <= 0:
        return None
    best = min(CANONICAL_BASE_SECS, key=lambda c: abs(c - raw_secs))
    if abs(best - raw_secs) <= max(2.0, 0.06 * best):
        return int(best)
    return round(raw_secs)


def normalize_effective_tc(
    initial_secs: float | None,
    increment_secs: int | None = 0,
    fallback_tc: str = "60+0",
) -> str:
    snapped = snap_base_seconds(initial_secs)
    if snapped is None:
        s = (fallback_tc or "60+0").strip().lower()
        if s.endswith("s") and s[:-1].isdigit():
            snapped = snap_base_seconds(float(s[:-1]))
            return f"{snapped or 60}+0"
        if "+" in s:
            parts = s.split("+", 1)
            try:
                b = snap_base_seconds(float(parts[0])) or 60
                inc = int(float(parts[1]))
                return f"{b}+{inc}"
            except ValueError:
                return "60+0"
        try:
            b = snap_base_seconds(float(s)) or 60
            return f"{b}+0"
        except ValueError:
            return "60+0"
    inc = max(0, int(increment_secs or 0))
    return f"{snapped}+{inc}"


def tc_speed_category(effective_tc: str) -> str:
    try:
        b_str, i_str = effective_tc.split("+", 1)
        est = int(b_str) + 40 * int(i_str)
    except ValueError:
        return "bullet"
    if est < 180:
        return "bullet"
    if est < 480:
        return "blitz"
    if est < 1500:
        return "rapid"
    return "classical"


def cell_key(
    effective_tc: str,
    berserk_mode: str,
    self_band: str,
    diff_bucket: str,
    site: str = "lichess",
) -> str:
    base = f"{effective_tc}|{berserk_mode}|{self_band}|{diff_bucket}"
    s = (site or "lichess").strip().lower()
    if s and s != "lichess":
        return f"site:{s}|{base}"
    return base


@dataclass
class IndexedUnit:
    player: str
    elo: int | None
    opp_elo: int | None
    n_moves: int
    effective_tc: str
    berserk_mode: str
    features: dict[str, float | None]
    site: str = "lichess"
    timing_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> IndexedUnit:
        return cls(
            player=str(d.get("player", "?")),
            elo=d.get("elo"),
            opp_elo=d.get("opp_elo"),
            n_moves=int(d.get("n_moves", 0)),
            effective_tc=str(d.get("effective_tc", "60+0")),
            berserk_mode=str(d.get("berserk_mode", "equal_clock")),
            features=dict(d.get("features") or {}),
            site=str(d.get("site", "lichess") or "lichess"),
            timing_stats=dict(d.get("timing_stats") or {}),
        )


@dataclass
class CellFeatureStats:
    n_units: int
    n_players: int
    mean: float
    within_std: float
    between_std: float
    q025: float
    q50: float
    q975: float


@dataclass
class ContextCell:
    key: str
    n_units: int
    n_players: int
    features: dict[str, CellFeatureStats] = field(default_factory=dict)


@dataclass
class ResolvedFeaturePrior:
    mean: float
    within_std: float
    between_std: float
    q025: float
    q50: float
    q975: float
    n_units: int
    n_players: int


@dataclass
class ResolvedExpectation:
    matched_key: str
    fallback_level: int
    effective_tc: str
    berserk_mode: str
    self_band: str
    diff_bucket: str
    n_units: int
    n_players: int
    features: dict[str, ResolvedFeaturePrior]


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _summarize_cell(key: str, units: list[IndexedUnit], min_player_units: int = 4) -> ContextCell:
    distinct_players = {u.player.lower() for u in units if u.player and u.player != "?"}
    feat_stats: dict[str, CellFeatureStats] = {}

    for fk in FEATURE_KEYS:
        vals: list[float] = []
        by_player: dict[str, list[float]] = defaultdict(list)
        for u in units:
            v = u.features.get(fk)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            fv = float(v)
            vals.append(fv)
            if u.player and u.player != "?":
                by_player[u.player.lower()].append(fv)
        n_u = len(vals)
        if n_u < 5:
            continue
        vals.sort()
        mean_u = sum(vals) / n_u
        var_u = sum((x - mean_u) ** 2 for x in vals) / max(1, n_u - 1)
        within_std = math.sqrt(max(var_u, 1e-12))

        qual_players = [pvals for pvals in by_player.values() if len(pvals) >= min_player_units]
        n_p = len(qual_players)
        if n_p >= 6:
            p_means = [sum(pv) / len(pv) for pv in qual_players]
            pm_bar = sum(p_means) / n_p
            raw_var = sum((m - pm_bar) ** 2 for m in p_means) / max(1, n_p - 1)
            # Pooled within-account variance across qualifying players
            w_num = 0.0
            w_den = 0
            for pv, pm in zip(qual_players, p_means):
                w_num += sum((x - pm) ** 2 for x in pv)
                w_den += len(pv) - 1
            within_acc_var = (w_num / w_den) if w_den > 0 else var_u
            noise_var = sum(within_acc_var / len(pv) for pv in qual_players) / n_p
            between_std = math.sqrt(max(0.0, raw_var - noise_var))
        else:
            between_std = 0.0

        feat_stats[fk] = CellFeatureStats(
            n_units=n_u,
            n_players=n_p,
            mean=mean_u,
            within_std=within_std,
            between_std=between_std,
            q025=_quantile(vals, 0.025),
            q50=_quantile(vals, 0.50),
            q975=_quantile(vals, 0.975),
        )

    return ContextCell(
        key=key,
        n_units=len(units),
        n_players=len(distinct_players),
        features=feat_stats,
    )


class ContextBaselineIndex:
    """Hierarchical multi-factor human baseline grid with Empirical-Bayes lookup."""

    def __init__(self, cells: dict[str, ContextCell] | None = None, meta: dict[str, Any] | None = None) -> None:
        self.cells: dict[str, ContextCell] = cells or {}
        self.meta: dict[str, Any] = meta or {}

    @property
    def indexed_tcs(self) -> list[str]:
        tcs = set()
        for k in self.cells:
            parts = k.split("|")
            tc = parts[1] if parts[0].startswith("site:") and len(parts) > 1 else parts[0]
            if not tc.startswith("speed:") and tc != "any":
                tcs.add(tc)
        return sorted(tcs)

    def has_tc(self, effective_tc: str, min_units: int = 40, site: str = "lichess") -> bool:
        c = self.cells.get(cell_key(effective_tc, "any", "any", "any", site=site))
        return c is not None and c.n_units >= min_units

    def resolve(
        self,
        *,
        effective_tc: str,
        berserk_mode: str = "equal_clock",
        self_elo: int | None = None,
        opp_elo: int | None = None,
        site: str = "lichess",
        shrinkage_k: float = 25.0,
    ) -> ResolvedExpectation | None:
        """Resolve context-conditioned feature priors with smooth hierarchical shrinkage."""
        if not self.cells:
            return None

        band = classify_self_band(self_elo)
        diff = classify_diff_bucket(self_elo, opp_elo)
        spd = tc_speed_category(effective_tc)
        norm_site = (site or "lichess").strip().lower()

        def _candidates_for(s: str) -> list[tuple[int, str]]:
            cands: list[tuple[int, str]] = []
            if diff != "any":
                cands.append((0, cell_key(effective_tc, berserk_mode, band, diff, site=s)))
                if berserk_mode == "both_berserk":
                    cands.append((1, cell_key(effective_tc, "equal_clock", band, diff, site=s)))
                cands.append((1, cell_key(effective_tc, "any", band, diff, site=s)))
            cands.append((2, cell_key(effective_tc, berserk_mode, band, "any", site=s)))
            cands.append((3, cell_key(effective_tc, "any", band, "any", site=s)))
            if diff != "any":
                cands.append((4, cell_key(effective_tc, "any", "any", diff, site=s)))
            cands.append((4, cell_key(effective_tc, "any", "any", "any", site=s)))
            if diff != "any":
                cands.append((5, cell_key(f"speed:{spd}", "any", band, diff, site=s)))
            cands.append((5, cell_key(f"speed:{spd}", "any", band, "any", site=s)))
            cands.append((6, cell_key(f"speed:{spd}", "any", "any", "any", site=s)))
            cands.append((7, cell_key("any", "any", "any", "any", site=s)))
            return cands

        def _collect_present(cands: list[tuple[int, str]]) -> list[tuple[int, ContextCell]]:
            out: list[tuple[int, ContextCell]] = []
            seen: set[str] = set()
            for lvl, ck in cands:
                if ck in seen:
                    continue
                seen.add(ck)
                cell = self.cells.get(ck)
                if cell is not None and cell.n_units >= 8:
                    out.append((lvl, cell))
            return out

        # Prefer site-specific cells (preserving clock precision, e.g. 0.1s on chess.com
        # or 0.01s on lichess_cs vs 1s on lichess) without blending across incompatible
        # clock granularities. Only stay on norm_site if it has a TC- or speed-specific
        # cell (level <= 6), so a bullet-only site baseline never shadows a blitz cell.
        present_site = _collect_present(_candidates_for(norm_site)) if norm_site != "lichess" else []
        present_base = _collect_present(_candidates_for("lichess"))
        if present_site and (not present_base or present_site[0][0] <= 6 or present_base[0][0] >= 7):
            present = present_site
        else:
            present = present_base

        if not present:
            return None

        primary_lvl, primary_cell = present[0]
        resolved_feats: dict[str, ResolvedFeaturePrior] = {}

        for fk in FEATURE_KEYS:
            chain = [(lvl, c.features[fk]) for lvl, c in present if fk in c.features]
            if not chain:
                continue
            _, finest = chain[0]
            parent = None
            if len(chain) >= 2 and finest.n_units < 120:
                min_parent_n = max(120, 2 * finest.n_units)
                for _, cand in chain[1:]:
                    if cand.n_units >= min_parent_n:
                        parent = cand
                        break
                if parent is None:
                    for _, cand in reversed(chain[1:]):
                        if cand.n_units > finest.n_units:
                            parent = cand
                            break
            if parent is not None:
                w = finest.n_units / (finest.n_units + shrinkage_k)
                mean = w * finest.mean + (1.0 - w) * parent.mean
                within_std = math.sqrt(
                    w * (finest.within_std ** 2) + (1.0 - w) * (parent.within_std ** 2)
                )
                q025 = w * finest.q025 + (1.0 - w) * parent.q025
                q50 = w * finest.q50 + (1.0 - w) * parent.q50
                q975 = w * finest.q975 + (1.0 - w) * parent.q975
            else:
                mean = finest.mean
                within_std = finest.within_std
                q025 = finest.q025
                q50 = finest.q50
                q975 = finest.q975

            # Resolve between-player SD ratio with Empirical-Bayes shrinkage so sparse
            # cells (where noisy small-sample ANOVA clips between_std to 0.0) inherit
            # the stable population between/within ratio instead of collapsing pred_sd.
            anchor_ratio: float | None = None
            for _, cand_st in chain:
                if cand_st.n_players >= 30 and cand_st.between_std > 0.0 and cand_st.within_std > 1e-12:
                    anchor_ratio = cand_st.between_std / cand_st.within_std
                    break
            if anchor_ratio is None:
                for _, cand_st in chain:
                    if cand_st.n_players >= 12 and cand_st.between_std > 0.0 and cand_st.within_std > 1e-12:
                        anchor_ratio = cand_st.between_std / cand_st.within_std
                        break
            if anchor_ratio is None:
                anchor_ratio = 0.22

            local_st = None
            for _, cand_st in chain:
                if cand_st.n_players >= 12 and cand_st.between_std > 0.0 and cand_st.within_std > 1e-12:
                    local_st = cand_st
                    break

            if local_st is not None:
                local_ratio = local_st.between_std / local_st.within_std
                wp = local_st.n_players / (local_st.n_players + 30.0)
                ratio = wp * local_ratio + (1.0 - wp) * anchor_ratio
                ratio = max(ratio, 0.5 * anchor_ratio)
            else:
                ratio = anchor_ratio

            between_std = ratio * within_std

            resolved_feats[fk] = ResolvedFeaturePrior(
                mean=mean,
                within_std=max(within_std, 1e-9),
                between_std=max(between_std, 0.0),
                q025=q025,
                q50=q50,
                q975=q975,
                n_units=finest.n_units,
                n_players=finest.n_players,
            )

        return ResolvedExpectation(
            matched_key=primary_cell.key,
            fallback_level=primary_lvl,
            effective_tc=effective_tc,
            berserk_mode=berserk_mode,
            self_band=band,
            diff_bucket=diff,
            n_units=primary_cell.n_units,
            n_players=primary_cell.n_players,
            features=resolved_feats,
        )

    def save(self, path: Path = DEFAULT_INDEX_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "meta": self.meta,
            "cells": {
                k: {
                    "n_units": c.n_units,
                    "n_players": c.n_players,
                    "features": {fk: asdict(st) for fk, st in c.features.items()},
                }
                for k, c in sorted(self.cells.items())
            },
        }
        path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_INDEX_PATH) -> ContextBaselineIndex:
        path = Path(path)
        if not path.is_file():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        cells: dict[str, ContextCell] = {}
        for k, cdict in (raw.get("cells") or {}).items():
            fmap = {
                fk: CellFeatureStats(**fdict)
                for fk, fdict in (cdict.get("features") or {}).items()
            }
            cells[k] = ContextCell(
                key=k,
                n_units=int(cdict.get("n_units", 0)),
                n_players=int(cdict.get("n_players", 0)),
                features=fmap,
            )
        return cls(cells=cells, meta=dict(raw.get("meta") or {}))


def build_index_from_units(
    units: Iterable[IndexedUnit],
    *,
    min_cell_units: int = 8,
    meta: dict[str, Any] | None = None,
) -> ContextBaselineIndex:
    """Aggregate IndexedUnits across all hierarchical context cells."""
    buckets: dict[str, list[IndexedUnit]] = defaultdict(list)
    total_units = 0
    for u in units:
        total_units += 1
        tc = u.effective_tc
        bm = u.berserk_mode
        band = classify_self_band(u.elo)
        diff = classify_diff_bucket(u.elo, u.opp_elo)
        spd = f"speed:{tc_speed_category(tc)}"
        s = (u.site or "lichess").strip().lower()

        keys = {
            cell_key(tc, bm, band, diff, site=s),
            cell_key(tc, "any", band, diff, site=s),
            cell_key(tc, bm, band, "any", site=s),
            cell_key(tc, "any", band, "any", site=s),
            cell_key(tc, "any", "any", diff, site=s),
            cell_key(tc, "any", "any", "any", site=s),
            cell_key(spd, "any", band, diff, site=s),
            cell_key(spd, "any", band, "any", site=s),
            cell_key(spd, "any", "any", "any", site=s),
            cell_key("any", "any", "any", "any", site=s),
        }
        for k in keys:
            buckets[k].append(u)

    cells: dict[str, ContextCell] = {}
    for k, cell_units in buckets.items():
        if len(cell_units) < min_cell_units:
            continue
        cell = _summarize_cell(k, cell_units)
        if cell.features:
            cells[k] = cell

    full_meta = {"total_units": total_units, **(meta or {})}
    return ContextBaselineIndex(cells=cells, meta=full_meta)


# ---------------------------------------------------------------------------
# Fast SQLite-first multi-TC PGN unit extractor & on-demand expander
# ---------------------------------------------------------------------------

def _load_sqlite_fens(cache_path: str, fens: list[str]) -> dict[str, PositionEval]:
    out: dict[str, PositionEval] = {}
    if not fens or not os.path.isfile(cache_path):
        return out
    con = sqlite3.connect(f"file:{cache_path}?mode=ro", uri=True, timeout=30.0)
    try:
        step = 800
        for i in range(0, len(fens), step):
            sub = fens[i : i + step]
            placeholders = ",".join("?" for _ in sub)
            rows = con.execute(
                f"SELECT fen, c FROM evals WHERE fen IN ({placeholders})",
                sub,
            ).fetchall()
            for fen, raw in rows:
                out[fen] = PositionEval([Candidate(m, cp) for m, cp in json.loads(raw)])
    finally:
        con.close()
    return out


class _DictBackedAnalyzer:
    """Uses pre-fetched SQLite evals and spawns Stockfish lazily only on cache misses."""

    def __init__(self, cfg: AnalysisConfig, preloaded: dict[str, PositionEval]) -> None:
        self._cfg = cfg
        self._preloaded = preloaded
        self._live: EngineAnalyzer | None = None

    def _ensure_live(self) -> EngineAnalyzer:
        if self._live is None:
            self._live = EngineAnalyzer(self._cfg)
            self._live.__enter__()
        return self._live

    def analyse(self, fen: str) -> PositionEval:
        pe = self._preloaded.get(fen)
        if pe is not None:
            return pe
        pe = self._ensure_live().analyse(fen)
        self._preloaded[fen] = pe
        return pe

    def eval_after_move(self, fen_before: str, move_uci: str) -> int | None:
        pe = self.analyse(fen_before)
        direct = pe.cp_for(move_uci)
        if direct is not None:
            return direct
        board = chess.Board(fen_before)
        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError:
            return None
        if move not in board.legal_moves:
            return None
        board.push(move)
        after = self.analyse(board.fen())
        if not after.candidates:
            return None
        return -after.best_cp()

    def close(self) -> None:
        if self._live is not None:
            self._live.__exit__(None, None, None)
            self._live = None


def _indexed_units_for_game(
    game: PgnGameRecord,
    analyzer: Any,
    base_cfg: AnalysisConfig,
    *,
    min_elo: int = 1650,
    min_moves: int = 10,
    site: str = "lichess",
) -> list[IndexedUnit]:
    out: list[IndexedUnit] = []
    policy_model = get_policy_model()
    for color, name, elo, opp_elo in (
        (chess.WHITE, game.white, game.white_elo, game.black_elo),
        (chess.BLACK, game.black, game.black_elo, game.white_elo),
    ):
        if not name or name == "?" or elo is None or elo < min_elo:
            continue
        eff_init = game.effective_initial_time(color)
        eff_inc = game.effective_increment(color)
        if eff_init is None or eff_init <= 0:
            continue
        eff_tc = normalize_effective_tc(eff_init, eff_inc, game.time_control)
        b_mode = game.berserk_mode(color)
        side_cfg = replace(base_cfg, initial_time=float(eff_init))

        mfeats: list[MoveFeatures] = []
        last_halfmove_ply: int | None = None
        last_halfmove_to_sq: int | None = None
        last_own_ply: int | None = None
        last_own_to_sq: int | None = None

        for rec in game.moves:
            try:
                cur_to_sq: int | None = chess.Move.from_uci(rec.move_uci).to_square
            except ValueError:
                cur_to_sq = None

            if rec.mover != color or rec.kind == "human_seed":
                last_halfmove_ply = rec.ply
                last_halfmove_to_sq = cur_to_sq
                if rec.mover == color:
                    last_own_ply = rec.ply
                    last_own_to_sq = cur_to_sq
                continue

            prev_opp_sq = last_halfmove_to_sq if last_halfmove_ply == rec.ply - 1 else None
            prev_own_sq = last_own_to_sq if last_own_ply == rec.ply - 2 else None

            pe = analyzer.analyse(rec.fen_before)
            if pe.candidates:
                played_cp = analyzer.eval_after_move(rec.fen_before, rec.move_uci)
                mf = extract_move_features(
                    rec,
                    pe,
                    played_cp,
                    side_cfg,
                    prev_opp_to_sq=prev_opp_sq,
                    prev_own_to_sq=prev_own_sq,
                    policy_model=policy_model,
                )
                if mf is not None:
                    mfeats.append(mf)

            last_halfmove_ply = rec.ply
            last_halfmove_to_sq = cur_to_sq
            last_own_ply = rec.ply
            last_own_to_sq = cur_to_sq

        if len(mfeats) < min_moves:
            continue

        out.append(
            IndexedUnit(
                player=name,
                elo=elo,
                opp_elo=opp_elo,
                n_moves=len(mfeats),
                effective_tc=eff_tc,
                berserk_mode=b_mode,
                features=aggregate_features(mfeats, side_cfg),
                site=site,
                timing_stats=compute_timing_sufficient_stats(mfeats, side_cfg),
            )
        )
    return out


def _analyse_uncached_games_worker(
    games: list[PgnGameRecord],
    cfg: AnalysisConfig,
    min_elo: int,
    min_moves: int,
    site: str = "lichess",
) -> list[IndexedUnit]:
    worker_cfg = replace(cfg, workers=1)
    units: list[IndexedUnit] = []
    with EngineAnalyzer(worker_cfg) as analyzer:
        for gi, g in enumerate(games):
            units.extend(_indexed_units_for_game(
                g, analyzer, worker_cfg, min_elo=min_elo, min_moves=min_moves, site=site
            ))
            if (gi + 1) % 25 == 0:
                analyzer.flush()
    return units


def extract_indexed_units_from_pgn(
    pgn_path: str | Path,
    cfg: AnalysisConfig | None = None,
    *,
    min_elo: int = 1650,
    min_moves: int = 10,
    max_games: int | None = None,
    chunk_size: int = 500,
    site: str = "lichess",
) -> list[IndexedUnit]:
    """Extract IndexedUnits across any mix of TCs/berserks in *pgn_path*."""
    cfg = cfg or AnalysisConfig()
    cache_path = cfg.cache_path()
    all_units: list[IndexedUnit] = []
    chunk: list[PgnGameRecord] = []

    def _process_chunk(games_chunk: list[PgnGameRecord]) -> None:
        needed: set[str] = set()
        for g in games_chunk:
            for col, elo in ((chess.WHITE, g.white_elo), (chess.BLACK, g.black_elo)):
                if elo is None or elo < min_elo:
                    continue
                for rec in g.moves:
                    if rec.mover == col and rec.kind != "human_seed":
                        needed.add(rec.fen_before)

        preloaded = _load_sqlite_fens(cache_path, list(needed))
        # Check which games have every primary FEN cached; check non-top-MPV replies lazily.
        cached_games: list[PgnGameRecord] = []
        uncached_games: list[PgnGameRecord] = []
        for g in games_chunk:
            miss = False
            for col, elo in ((chess.WHITE, g.white_elo), (chess.BLACK, g.black_elo)):
                if elo is None or elo < min_elo:
                    continue
                for rec in g.moves:
                    if rec.mover == col and rec.kind != "human_seed" and rec.fen_before not in preloaded:
                        miss = True
                        break
                if miss:
                    break
            if miss:
                uncached_games.append(g)
            else:
                cached_games.append(g)

        if cached_games:
            # Batch-fetch any off-MPV reply FENs for cached games in one SQLite round-trip.
            reply_fens: set[str] = set()
            for g in cached_games:
                for col, elo in ((chess.WHITE, g.white_elo), (chess.BLACK, g.black_elo)):
                    if elo is None or elo < min_elo:
                        continue
                    for rec in g.moves:
                        if rec.mover != col or rec.kind == "human_seed":
                            continue
                        pe = preloaded.get(rec.fen_before)
                        if pe and pe.cp_for(rec.move_uci) is None:
                            b = chess.Board(rec.fen_before)
                            mv = chess.Move.from_uci(rec.move_uci)
                            if mv in b.legal_moves:
                                b.push(mv)
                                if not (b.is_checkmate() or b.is_stalemate() or b.is_insufficient_material()):
                                    rf = b.fen()
                                    if rf not in preloaded:
                                        reply_fens.add(rf)
            if reply_fens:
                preloaded.update(_load_sqlite_fens(cache_path, list(reply_fens)))

            dict_an = _DictBackedAnalyzer(replace(cfg, workers=1), preloaded)
            try:
                for g in cached_games:
                    all_units.extend(
                        _indexed_units_for_game(
                            g, dict_an, cfg, min_elo=min_elo, min_moves=min_moves, site=site
                        )
                    )
            finally:
                dict_an.close()

        if uncached_games:
            n_workers = max(1, min(int(cfg.workers or 1), len(uncached_games)))
            if n_workers <= 1:
                all_units.extend(_analyse_uncached_games_worker(
                    uncached_games, cfg, min_elo, min_moves, site=site
                ))
            else:
                stripes = [uncached_games[i::n_workers] for i in range(n_workers)]
                with ProcessPoolExecutor(max_workers=n_workers) as pool:
                    futs = [
                        pool.submit(
                            _analyse_uncached_games_worker, st, cfg, min_elo, min_moves, site
                        )
                        for st in stripes
                        if st
                    ]
                    for fut in futs:
                        all_units.extend(fut.result())

    for g in iter_games(str(pgn_path), max_games=max_games):
        chunk.append(g)
        if len(chunk) >= chunk_size:
            _process_chunk(chunk)
            chunk.clear()
    if chunk:
        _process_chunk(chunk)
    return all_units


def load_units_store(path: Path = DEFAULT_UNITS_STORE) -> list[IndexedUnit]:
    path = Path(path)
    if not path.is_file():
        return []
    units: list[IndexedUnit] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                units.append(IndexedUnit.from_dict(json.loads(s)))
    return units


def append_units_store(units: Iterable[IndexedUnit], path: Path = DEFAULT_UNITS_STORE) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8") as fh:
        for u in units:
            fh.write(json.dumps(u.to_dict(), separators=(",", ":")) + "\n")
            count += 1
    return count


def default_zst_dump_paths() -> list[Path]:
    home = Path.home()
    candidates = sorted((home / "Downloads").glob("lichess_db_standard_rated_*.pgn.zst"), reverse=True)
    candidates.extend(sorted((REPO_ROOT / "cheat_detection" / "corpora").glob("*.pgn.zst"), reverse=True))
    return [p for p in candidates if p.is_file()]


def stream_dynamic_tc_slice(
    zst_path: Path,
    target_tc: str,
    out_pgn: Path,
    *,
    max_games: int = 450,
    max_per_player: int = 8,
    min_elo: int = 1700,
) -> int:
    """Stream a balanced multi-band slice for *target_tc* on demand from a local .pgn.zst dump."""
    out_pgn = Path(out_pgn)
    out_pgn.parent.mkdir(parents=True, exist_ok=True)

    # Also match parent base*2 tournament games if target_tc is a berserk half (e.g. 90+0 -> 180+0 tournament).
    try:
        t_base, t_inc = (int(x) for x in target_tc.split("+", 1))
    except ValueError:
        return 0
    doubled_tc = f"{t_base * 2}+0" if t_inc == 0 else None

    band_quotas = {
        "1700_2000": max(60, max_games // 4),
        "2000_2300": max(80, max_games // 4),
        "2300_2550": max(100, max_games // 3),
        "2550_plus": max(80, max_games // 4),
    }
    band_kept = {k: 0 for k in band_quotas}
    player_counts: dict[str, int] = defaultdict(int)
    total_kept = 0

    proc = subprocess.Popen(
        ["zstd", "-dc", str(zst_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    try:
        with out_pgn.open("w", encoding="utf-8") as out_fh:
            buf: list[str] = []
            headers: dict[str, str] = {}
            in_moves = False

            def _maybe_keep(lines: list[str], hdrs: dict[str, str]) -> None:
                nonlocal total_kept
                tc_hdr = hdrs.get("TimeControl", "")
                event_hdr = (hdrs.get("Event") or "").lower()
                is_direct = tc_hdr == target_tc
                is_berserk_cand = (
                    doubled_tc is not None
                    and tc_hdr in (doubled_tc, f"{t_base * 2}+2")
                    and "tournament" in event_hdr
                )
                if not (is_direct or is_berserk_cand):
                    return
                try:
                    welo = int(hdrs.get("WhiteElo", ""))
                    belo = int(hdrs.get("BlackElo", ""))
                except ValueError:
                    return
                top_elo = max(welo, belo)
                if top_elo < min_elo:
                    return
                text = "".join(lines)
                if "[%clk " not in text:
                    return
                if is_berserk_cand and not is_direct:
                    # Require at least one halved move-1 clock tag in the opening text
                    half_mm = t_base // 60
                    half_ss = t_base % 60
                    half_tag = f"[%clk 0:{half_mm:02d}:{half_ss:02d}]"
                    if half_tag not in text[:550]:
                        return
                bkey = (
                    "1700_2000"
                    if top_elo < 2000
                    else ("2000_2300" if top_elo < 2300 else ("2300_2550" if top_elo < 2550 else "2550_plus"))
                )
                if band_kept[bkey] >= band_quotas[bkey]:
                    return
                w_user = hdrs.get("White", "").strip().lower()
                b_user = hdrs.get("Black", "").strip().lower()
                if (w_user and player_counts[w_user] >= max_per_player) or (
                    b_user and player_counts[b_user] >= max_per_player
                ):
                    return
                out_fh.write(text if text.endswith("\n\n") else text.rstrip() + "\n\n")
                band_kept[bkey] += 1
                total_kept += 1
                if w_user:
                    player_counts[w_user] += 1
                if b_user:
                    player_counts[b_user] += 1

            for line in proc.stdout:
                if line.startswith("[Event ") and buf and in_moves:
                    _maybe_keep(buf, headers)
                    if total_kept >= max_games or all(band_kept[k] >= band_quotas[k] for k in band_quotas):
                        break
                    buf = [line]
                    headers = {"Event": line.split('"', 2)[1] if '"' in line else ""}
                    in_moves = False
                    continue
                buf.append(line)
                if not in_moves:
                    if line.startswith("[") and '"' in line:
                        parts = line[1:].split('"', 2)
                        key = parts[0].strip()
                        if len(parts) >= 2:
                            headers[key] = parts[1]
                    elif line.strip() and not line.startswith("["):
                        in_moves = True
            if buf and in_moves and total_kept < max_games:
                _maybe_keep(buf, headers)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
    return total_kept


def ensure_tc_indexed(
    index: ContextBaselineIndex,
    effective_tc: str,
    *,
    cfg: AnalysisConfig | None = None,
    index_path: Path = DEFAULT_INDEX_PATH,
    units_store: Path = DEFAULT_UNITS_STORE,
    max_games: int = 360,
) -> ContextBaselineIndex:
    """Dynamically expand and save the context index for *effective_tc* if missing and a local .zst dump exists."""
    if index.has_tc(effective_tc, min_units=40):
        return index
    dumps = default_zst_dump_paths()
    if not dumps:
        return index
    dyn_pgn = REPO_ROOT / "cheat_detection" / "corpora" / f"dynamic_{effective_tc.replace('+', 'plus')}.pgn"
    kept = stream_dynamic_tc_slice(dumps[0], effective_tc, dyn_pgn, max_games=max_games)
    if kept <= 0:
        return index
    run_cfg = cfg or AnalysisConfig(threads=1, workers=1)
    new_units = extract_indexed_units_from_pgn(dyn_pgn, run_cfg)
    if not new_units:
        return index
    append_units_store(new_units, units_store)
    all_units = load_units_store(units_store)
    rebuilt = build_index_from_units(all_units, meta={"dynamic_expanded": effective_tc})
    rebuilt.save(index_path)
    return rebuilt
