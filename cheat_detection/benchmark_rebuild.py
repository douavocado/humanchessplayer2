"""Rebuild cheat-detection baselines and refit risk calibration.

This module is the reproducible rebuild entry point for the mate-aware feature
set added to ``cheat_detection.features``:

  1. ``units``   — re-extract human ``IndexedUnit``s from PGN corpora with the
                   current feature extractor (which now emits ``acpl_nonmate*``
                   and mate-conversion features), replace the matching
                   ``(site, effective_tc)`` groups in ``context_units.jsonl``
                   and rebuild ``context_index.json``.
  2. ``rescore`` — re-run a ban-benchmark cohort with the rebuilt index
                   (``scored_accounts.json`` must be regenerated because each
                   audit stores its residuals/features from scoring time).
  3. ``refit``   — fit feature weights, family weights and rolling/game
                   calibration on the labelled cheater cohort and write
                   ``risk_calibration.json`` (loaded automatically by
                   ``danger_score``).
  4. ``all``     — run units -> rescore -> refit (and refresh eval reports).

Nothing is executed by importing this module; the caller runs commands on the
machine that has the corpora / benchmark PGN caches.

Default source discovery scans ``cheat_detection/corpora/baseline_build``:
  * ``lichess_<TC>/raw_1s.pgn``      -> site ``lichess``
  * ``lichess_<TC>/raw_cs.pgn``      -> site ``lichess_cs``
  * ``chess_com_<TC>/raw.pgn`` or ``pgns/*.pgn`` -> site ``chess_com``
For corpora outside that layout pass a source-spec JSON::

    {"sources": [
      {"name": "lichess_60plus0", "site": "lichess_cs",
       "pgns": ["cheat_detection/corpora/.../raw_cs.pgn"], "min_elo": 1650},
      {"name": "chess_com_180plus0", "site": "chess_com",
       "pgns": ["cheat_detection/corpora/.../pgns/*.pgn"]},
      {"name": "lichess_60plus0_baseline", "manifest":
       "cheat_detection/runs/.../baseline_lichess/manifest.json"}
    ]}

Only ``(site, effective_tc)`` groups present in the newly extracted units are
replaced in the units store; uncovered old groups are kept and reported so a
partial corpus checkout never silently wipes other time controls.  (Old kept
units without the new features still render n/a for those features and use
the raw-ACPL fallback in danger_score until their corpora are re-extracted.)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from . import danger_score
from .config import AnalysisConfig
from .context_index import (
    DEFAULT_INDEX_PATH,
    DEFAULT_UNITS_STORE,
    IndexedUnit,
    build_index_from_units,
    extract_indexed_units_from_pgn,
    load_units_store,
)
from .risk_fit import add_risk_fit_args, fit_risk_from_cohorts, save_risk_config

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class CorpusSource:
    name: str
    site: str
    pgns: list[Path] = field(default_factory=list)
    min_elo: int = 1650
    min_moves: int = 10


def _parse_dir_tc(name: str) -> str | None:
    m = re.search(r"(\d+)plus(\d+)", name.lower())
    if not m:
        m = re.search(r"(\d+)\+(\d+)", name.lower())
    if not m:
        return None
    return f"{int(m.group(1))}+{int(m.group(2))}"


def _expand_pgn_specs(patterns: Sequence[str], base: Path | None = None) -> list[Path]:
    out: list[Path] = []
    for pat in patterns:
        p = Path(pat)
        if not p.is_absolute() and base is not None and not p.exists():
            cand = base / p
            if cand.exists():
                p = cand
        matches = sorted(glob.glob(str(p))) if any(c in str(p) for c in "*?[") else [str(p)]
        for m in matches:
            mp = Path(m)
            if mp.is_file():
                out.append(mp)
    # preserve first occurrence order, dedupe
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in out:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def discover_baseline_sources(
    root: Path | str = REPO_ROOT / "cheat_detection" / "corpora" / "baseline_build",
) -> list[CorpusSource]:
    """Auto-discover PGNs in the repository's baseline_build layout."""
    root = Path(root)
    if not root.is_dir():
        return []
    sources: list[CorpusSource] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        low = d.name.lower()
        if low.startswith("lichess_"):
            if (d / "raw_cs.pgn").is_file():
                sources.append(CorpusSource(
                    name=f"{d.name}_cs", site="lichess_cs",
                    pgns=[d / "raw_cs.pgn"],
                ))
            if (d / "raw_1s.pgn").is_file():
                sources.append(CorpusSource(
                    name=f"{d.name}_1s", site="lichess",
                    pgns=[d / "raw_1s.pgn"],
                ))
            if not any(s.name.startswith(d.name) for s in sources):
                pgns = _expand_pgn_specs(["raw.pgn", "pgns/*.pgn"], base=d)
                if pgns:
                    sources.append(CorpusSource(name=d.name, site="lichess", pgns=pgns))
        elif low.startswith("chess_com_"):
            manifest = d / "manifest.json"
            source_site = "chess_com"
            min_elo = 1650
            pgns: list[Path] = []
            if manifest.is_file():
                try:
                    m = json.loads(manifest.read_text(encoding="utf-8"))
                    source_site = str(m.get("baseline_site") or m.get("site") or source_site)
                    min_elo = int(m.get("min_rating") or min_elo)
                    for acc in m.get("accounts", []):
                        pp = acc.get("pgn_path")
                        if not pp:
                            continue
                        cand = Path(pp)
                        if not cand.is_absolute() and not cand.exists():
                            for base in (manifest.parent, REPO_ROOT):
                                if (base / cand).is_file():
                                    cand = base / cand
                                    break
                        if cand.is_file():
                            pgns.append(cand)
                except (OSError, ValueError, TypeError):
                    pgns = []
            if not pgns:
                pgns = _expand_pgn_specs(["raw.pgn", "pgns/*.pgn"], base=d)
            if pgns:
                sources.append(CorpusSource(
                    name=d.name, site=source_site, pgns=pgns, min_elo=min_elo,
                ))
    return sources


def load_source_spec(path: Path | str) -> list[CorpusSource]:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    entries = raw.get("sources") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError("source spec must be a list or {'sources': [...]} JSON")
    out: list[CorpusSource] = []
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            raise ValueError(f"source spec entry {i} must be an object")
        pgn_patterns = e.get("pgns") or ([e["pgn"]] if e.get("pgn") else [])
        if isinstance(pgn_patterns, str):
            pgn_patterns = [pgn_patterns]
        pgns = _expand_pgn_specs(pgn_patterns, base=p.parent)
        site = e.get("site")
        min_elo = int(e.get("min_elo", 1650))
        min_moves = int(e.get("min_moves", 10))
        name = e.get("name")
        if e.get("manifest"):
            mp = Path(e["manifest"])
            if not mp.is_absolute() and not mp.exists():
                mp = p.parent / mp
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            site = site or manifest.get("baseline_site") or manifest.get("site") or "lichess"
            min_elo = int(e.get("min_elo", manifest.get("min_rating", min_elo)))
            for acc in manifest.get("accounts", []):
                pp = acc.get("pgn_path")
                if not pp:
                    continue
                cand = Path(pp)
                if not cand.is_absolute() and not cand.exists():
                    for base in (mp.parent, REPO_ROOT):
                        if (base / cand).is_file():
                            cand = base / cand
                            break
                if cand.is_file():
                    pgns.append(cand.resolve())
            name = name or mp.parent.name
        out.append(CorpusSource(
            name=str(name or site or f"source_{i}"),
            site=str(site or "lichess"),
            pgns=pgns,
            min_elo=min_elo,
            min_moves=min_moves,
        ))
    return out


def _atomic_copy_backup(path: Path, suffix: str = ".bak_before_rebuild") -> Path | None:
    if not path.is_file():
        return None
    bak = path.with_name(path.name + suffix)
    shutil.copy2(path, bak)
    return bak


def reextract_context_units(
    sources: Sequence[CorpusSource],
    *,
    cfg: AnalysisConfig | None = None,
    units_store: Path | str = DEFAULT_UNITS_STORE,
    index_path: Path | str = DEFAULT_INDEX_PATH,
    keep_existing: bool = True,
    backup: bool = True,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Re-extract units from *sources* and rebuild the context units/index."""
    log = on_log or (lambda _m: None)
    if not sources:
        raise ValueError("No corpus sources supplied or discovered")
    cfg = cfg or AnalysisConfig(workers=1)
    units_store = Path(units_store)
    index_path = Path(index_path)

    new_units: list[IndexedUnit] = []
    seen_exact: set[str] = set()
    per_source: dict[str, dict[str, Any]] = {}
    for src in sources:
        if not src.pgns:
            log(f"WARNING: source {src.name} has no PGN files; skipping")
            continue
        t0 = __import__("time").time()
        src_units: list[IndexedUnit] = []
        for pgn in src.pgns:
            log(f"Extracting {pgn} (site={src.site}, min_elo={src.min_elo})...")
            got = extract_indexed_units_from_pgn(
                pgn, cfg,
                min_elo=src.min_elo,
                min_moves=src.min_moves,
                site=src.site,
            )
            src_units.extend(got)
        # Deduplicate only byte-identical units (guards overlapping dirs/files).
        kept_src: list[IndexedUnit] = []
        for u in src_units:
            key = json.dumps(u.to_dict(), sort_keys=True, separators=(",", ":"))
            if key in seen_exact:
                continue
            seen_exact.add(key)
            kept_src.append(u)
        new_units.extend(kept_src)
        keys: Counter[str] = Counter(f"{u.site}|{u.effective_tc}" for u in kept_src)
        per_source[src.name] = {
            "pgns": [str(p) for p in src.pgns],
            "units": len(kept_src),
            "by_site_tc": dict(sorted(keys.items())),
            "seconds": round(__import__("time").time() - t0, 1),
        }
        log(f"  {src.name}: {len(kept_src)} units {dict(keys)}")

    if not new_units:
        raise RuntimeError("Extraction produced 0 units; aborting without touching stores")

    replace_keys = {(u.site, u.effective_tc) for u in new_units}
    old_units = load_units_store(units_store) if keep_existing else []
    kept_old = [
        u for u in old_units
        if (u.site, u.effective_tc) not in replace_keys
    ]
    dropped_old = len(old_units) - len(kept_old)
    all_units = kept_old + new_units

    backups: dict[str, str | None] = {"units": None, "index": None}
    if backup:
        b1 = _atomic_copy_backup(units_store)
        b2 = _atomic_copy_backup(index_path)
        backups = {
            "units": str(b1) if b1 else None,
            "index": str(b2) if b2 else None,
        }

    units_store.parent.mkdir(parents=True, exist_ok=True)
    tmp = units_store.with_name(units_store.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for u in all_units:
            fh.write(json.dumps(u.to_dict(), separators=(",", ":")) + "\n")
    os.replace(tmp, units_store)

    idx = build_index_from_units(
        all_units,
        meta={
            "rebuild": "mate_aware_features_v1",
            "replaced_site_tcs": sorted(f"{s}|{tc}" for s, tc in replace_keys),
        },
    )
    idx.save(index_path)

    new_counts = Counter(f"{u.site}|{u.effective_tc}" for u in all_units)
    missing_nonmate = Counter(
        f"{u.site}|{u.effective_tc}"
        for u in all_units
        if (u.features or {}).get("acpl_nonmate") is None
    )
    summary = {
        "units_store": str(units_store),
        "index_path": str(index_path),
        "backups": backups,
        "per_source": per_source,
        "replace_site_tcs": sorted(f"{s}|{tc}" for s, tc in replace_keys),
        "old_units": len(old_units),
        "old_units_dropped": dropped_old,
        "kept_old_units": len(kept_old),
        "new_units": len(new_units),
        "total_units": len(all_units),
        "index_cells": len(idx.cells),
        "counts_by_site_tc": dict(sorted(new_counts.items())),
        "missing_nonmate_by_site_tc": dict(sorted(missing_nonmate.items())),
    }
    log(
        f"Rebuilt index: kept_old={len(kept_old)} (dropped replaced={dropped_old}), "
        f"added={len(new_units)}, total={len(all_units)}, cells={len(idx.cells)}"
    )
    if missing_nonmate:
        log(
            "WARNING: some kept site/TC groups still lack acpl_nonmate "
            f"(old units): {dict(sorted(missing_nonmate.items()))}"
        )
    return summary


def rescore_cohorts(
    run_dirs: Sequence[Path | str],
    *,
    index_path: Path | str = DEFAULT_INDEX_PATH,
    max_games: int = 20,
    workers: int = 10,
    force: bool = True,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Re-score each ban-benchmark cohort directory against the current index."""
    from .ban_benchmark import score_cohort

    log = on_log or (lambda _m: None)
    out: dict[str, str] = {}
    for rd in run_dirs:
        p = Path(rd)
        if not (p / "manifest.json").is_file():
            log(f"Skipping {p}: missing manifest.json")
            continue
        log(f"Rescoring {p} (force={force}, max_games={max_games}, workers={workers})...")
        scored = score_cohort(
            out_dir=p,
            max_games=max_games,
            workers=workers,
            index_path=Path(index_path),
            force=force,
        )
        out[str(p)] = str(scored)
    return out


def refresh_cohort_evals(
    run_dirs: Sequence[Path | str],
    *,
    windows: Sequence[int] = (5, 10, 15, 20),
    primary_window: int = 20,
    min_games: int = 10,
    label_filter: str = "same_tc",
    tc_min_share: float = 0.5,
    n_boot: int = 1000,
    check_leakage: bool = True,
) -> dict[str, Any]:
    """Re-run ban_benchmark.evaluate_benchmark for each cohort with current risk config."""
    from .ban_benchmark import evaluate_benchmark

    out: dict[str, Any] = {}
    for rd in run_dirs:
        p = Path(rd)
        if not (p / "scored_accounts.json").is_file():
            continue
        out[str(p)] = evaluate_benchmark(
            out_dir=p,
            windows=windows,
            primary_window=primary_window,
            min_games_for_primary=min_games,
            label_filter=label_filter,
            tc_min_share=tc_min_share,
            n_boot=n_boot,
            check_leakage=check_leakage,
        )
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_units_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--corpus-root", default=str(
        REPO_ROOT / "cheat_detection" / "corpora" / "baseline_build"
    ))
    p.add_argument("--source-spec", default=None,
                   help="optional JSON source spec (overrides auto-discovery)")
    p.add_argument("--units-store", default=str(DEFAULT_UNITS_STORE))
    p.add_argument("--index", default=str(DEFAULT_INDEX_PATH))
    p.add_argument("--workers", type=int, default=1,
                   help="Stockfish worker processes for uncached PGN extraction")
    p.add_argument("--min-moves", type=int, default=10)
    p.add_argument("--no-keep-existing", action="store_true",
                   help="build a fresh units store instead of keeping uncovered site/TCs")
    p.add_argument("--no-backup", action="store_true")


def _add_rescore_args(p: argparse.ArgumentParser, *, include_run_dir: bool = True) -> None:
    if include_run_dir:
        p.add_argument("--run-dir", action="append", required=True,
                       help="ban-benchmark cohort dir containing manifest.json")
    p.add_argument("--index", default=str(DEFAULT_INDEX_PATH))
    p.add_argument("--max-games", type=int, default=20)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--no-force", action="store_true",
                   help="reuse cached scored accounts instead of rescoring all")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pu = sub.add_parser("units", help="Re-extract units with mate-aware features and rebuild context index")
    _add_units_args(pu)

    pr = sub.add_parser("rescore", help="Force-rescore ban-benchmark cohorts against current index")
    _add_rescore_args(pr)

    pf = sub.add_parser("refit", help="Refit risk weights and calibration on scored cohorts")
    add_risk_fit_args(pf)

    pa = sub.add_parser("all", help="units -> rescore -> refit (and refresh eval reports)")
    _add_units_args(pa)
    pa.add_argument("--run-dir", action="append", required=True)
    pa.add_argument("--score-workers", type=int, default=10)
    pa.add_argument("--max-games", type=int, default=20)
    pa.add_argument("--out-config", default="cheat_detection/risk_calibration.json")
    pa.add_argument("--report-json", default=None)
    pa.add_argument("--window", type=int, default=20)
    pa.add_argument("--min-games-bench", type=int, default=10)
    pa.add_argument("--label-filter", choices=["same_tc", "same_tc_both", "all"], default="same_tc")
    pa.add_argument("--tc-min-share", type=float, default=0.5)
    pa.add_argument("--l2", type=float, default=0.5)
    pa.add_argument("--min-game-calibration-rows", type=int, default=40)
    pa.add_argument("--skip-eval", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.cmd == "units":
        sources = (
            load_source_spec(args.source_spec)
            if args.source_spec else discover_baseline_sources(Path(args.corpus_root))
        )
        cfg = AnalysisConfig(workers=max(1, args.workers))
        for s in sources:
            s.min_moves = max(s.min_moves, args.min_moves)
        summary = reextract_context_units(
            sources, cfg=cfg,
            units_store=Path(args.units_store),
            index_path=Path(args.index),
            keep_existing=not args.no_keep_existing,
            backup=not args.no_backup,
            on_log=print,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "rescore":
        rescore_cohorts(
            args.run_dir,
            index_path=Path(args.index),
            max_games=args.max_games,
            workers=args.workers,
            force=not args.no_force,
            on_log=print,
        )
        return 0

    if args.cmd == "refit":
        from .risk_fit import run_refit_from_args

        return run_refit_from_args(args)

    if args.cmd == "all":
        sources = (
            load_source_spec(args.source_spec)
            if args.source_spec else discover_baseline_sources(Path(args.corpus_root))
        )
        cfg = AnalysisConfig(workers=max(1, args.workers))
        for s in sources:
            s.min_moves = max(s.min_moves, args.min_moves)
        units_summary = reextract_context_units(
            sources, cfg=cfg,
            units_store=Path(args.units_store),
            index_path=Path(args.index),
            keep_existing=not args.no_keep_existing,
            backup=not args.no_backup,
            on_log=print,
        )
        print(json.dumps(units_summary, indent=2))
        rescore_cohorts(
            args.run_dir,
            index_path=Path(args.index),
            max_games=args.max_games,
            workers=args.score_workers,
            force=True,
            on_log=print,
        )
        report = fit_risk_from_cohorts(
            [Path(p) for p in args.run_dir],
            window=args.window,
            min_games=args.min_games_bench,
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
        danger_score.apply_risk_config(report["fit"])
        print(f"Risk calibration written -> {args.out_config}")
        if not args.skip_eval:
            refresh_cohort_evals(
                args.run_dir,
                primary_window=args.window,
                min_games=args.min_games_bench,
                label_filter=args.label_filter,
                tc_min_share=args.tc_min_share,
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
