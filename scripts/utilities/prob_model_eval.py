#!/usr/bin/env python3
"""Compare move-probability models (legacy vs policy nets) with the cheat
detection tooling: off-policy replay, position suite, and self-play + report.

Modes (combine with --modes; default offpolicy,suite,sim):

  offpolicy : teacher-force each model through the same real human game
              sides (identical jobs and seeds), score paired human-move
              agreement / move quality / human-likeness vs the baseline.
  suite     : run the curated position Monte Carlo suite per model.
  sim       : self-play N games per model, then cheat_detection report +
              outlier check against the human baseline.

Outputs go to --out-dir (default cheat_detection/runs/prob_models):
  offpolicy/<model>.jsonl + _eval.json/_eval.md, suite/<model>.json,
  sim/<model>.pgn + _report.json/_report.md, and summary.md.

Example:
  venv/bin/python scripts/utilities/prob_model_eval.py \
      --models legacy policy_m11_full.pt policy_m2_mixed.pt \
      --modes offpolicy suite sim --max-units 30 --games 60 --workers 6
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

BASELINE = os.path.join(REPO, "cheat_detection", "baselines",
                        "bullet_1plus0_2300_plus.json")
DISPERSION = os.path.join(REPO, "cheat_detection", "baselines",
                          "dispersion_2500_2800.json")
PGN = os.path.join(REPO, "cheat_detection", "corpora",
                   "bullet_1plus0_2300_plus.pgn")
SUITE = os.path.join(REPO, "cheat_detection", "suites",
                     "default_bullet_60plus0.json")


def model_slug(model):
    if model in (None, "", "legacy", "baseline"):
        return "legacy"
    base = os.path.basename(model)
    return os.path.splitext(base)[0]


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(REPO, path)


# ---------------------------------------------------------------------------
# Off-policy replay
# ---------------------------------------------------------------------------

def run_offpolicy(models, out_dir, max_units=30, workers=6, seed=1,
                  rating=(2500, 2800), min_moves=10, tc="60+0", depth=10):
    from cheat_detection.baseline import Baseline
    from cheat_detection.config import AnalysisConfig
    from cheat_detection.engine_analysis import EngineAnalyzer
    from cheat_detection.offpolicy_replay import (
        evaluate_replays,
        format_offpolicy_markdown,
        run_offpolicy_replay,
        save_replays_jsonl,
    )
    from simulation.game_runner import BotSpec

    out_dir = os.path.join(out_dir, "offpolicy")
    os.makedirs(out_dir, exist_ok=True)
    cfg = AnalysisConfig(initial_time=float(tc.split("+")[0]), depth=depth)
    baseline = Baseline.from_json(BASELINE) if os.path.isfile(BASELINE) else None

    all_evals = {}
    for model in models:
        slug = model_slug(model)
        t0 = time.time()
        print(f"\n=== offpolicy: {model} ===", flush=True)
        bot_spec = BotSpec(rating=2550, prob_model=model)
        replays = run_offpolicy_replay(
            PGN, rating_band=rating, bot_spec=bot_spec,
            initial_time=cfg.initial_time, strict_tc=True,
            max_units=max_units, min_moves=min_moves, seed=seed,
            workers=workers, on_log=lambda m: print("  " + m, flush=True))
        jsonl = os.path.join(out_dir, slug + ".jsonl")
        save_replays_jsonl(replays, jsonl)

        with EngineAnalyzer(cfg) as analyzer:
            ev = evaluate_replays(
                replays, analyzer, cfg, min_moves=min_moves,
                baseline=baseline,
                dispersion_path=DISPERSION if os.path.isfile(DISPERSION) else None,
                on_progress=lambda n: None)
        with open(os.path.join(out_dir, slug + "_eval.json"), "w") as fh:
            json.dump({k: v for k, v in ev.items() if k != "baseline_markdown"},
                      fh, indent=2)
        with open(os.path.join(out_dir, slug + "_eval.md"), "w") as fh:
            fh.write(format_offpolicy_markdown(ev))
        all_evals[slug] = ev
        ov = ev["overall"]
        print(f"  {slug}: n={ev['n_positions_paired']} exact={ov.get('exact_match_rate', 0):.3f} "
              f"T1={ov.get('bot_t1', 0):.3f} ACPL={ov.get('bot_acpl', 0):.1f} "
              f"blunder={ov.get('bot_blunder', 0):.3f} "
              f"outliers={ev.get('outlier_summary', {}).get('player_outliers', 'n/a')} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return all_evals


# ---------------------------------------------------------------------------
# Position suite
# ---------------------------------------------------------------------------

def run_suite(models, out_dir, draws=10, seed=1, max_workers=1):
    from cheat_detection.position_suite import (
        format_suite_markdown,
        load_suite,
        run_position_suite,
    )
    from simulation.game_runner import BotSpec

    out_dir = os.path.join(out_dir, "suite")
    os.makedirs(out_dir, exist_ok=True)
    positions = load_suite(SUITE)
    all_res = {}
    for model in models:
        slug = model_slug(model)
        t0 = time.time()
        print(f"\n=== suite: {model} ===", flush=True)
        res = run_position_suite(
            positions, bot_spec=BotSpec(rating=2550, prob_model=model),
            draws=draws, seed=seed, on_log=None)
        with open(os.path.join(out_dir, slug + ".json"), "w") as fh:
            json.dump(res, fh, indent=2)
        with open(os.path.join(out_dir, slug + ".md"), "w") as fh:
            fh.write(format_suite_markdown(res))
        all_res[slug] = res
        print(f"  {slug}: regressions={res['n_regressions']} ({time.time() - t0:.0f}s)",
              flush=True)
    return all_res


# ---------------------------------------------------------------------------
# Simulated self-play + cheat detection
# ---------------------------------------------------------------------------

def run_sim(models, out_dir, games=60, workers=6, seed=1, tc="60+0",
            max_plies=400):
    from cheat_detection.baseline import Baseline
    from cheat_detection.config import AnalysisConfig
    from cheat_detection.outlier_check import evaluate as evaluate_outliers
    from cheat_detection.parallel import collect_units
    from cheat_detection.pgn_loader import iter_games
    from cheat_detection.report import build_report

    out_dir = os.path.join(out_dir, "sim")
    os.makedirs(out_dir, exist_ok=True)
    baseline = Baseline.from_json(BASELINE)
    cfg = AnalysisConfig(initial_time=float(tc.split("+")[0]), depth=10)
    all_res = {}
    for mi, model in enumerate(models):
        slug = model_slug(model)
        pgn = os.path.join(out_dir, slug + ".pgn")
        print(f"\n=== sim: {model} ===", flush=True)
        t0 = time.time()
        # Keep both sides named "SimBot" so one player filter captures the
        # whole model on both colours (one unit per game side).
        cmd = [sys.executable, "-m", "simulation.run",
               "--games", str(games), "--tc", tc,
               "--seed", str(seed + mi * 1000), "--workers", str(workers),
               "--max-plies", str(max_plies),
               "--prob-model", model if model else "legacy",
               "--a-name", "SimBot", "--b-name", "SimBot",
               "--out", pgn, "--plain"]
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                           check=False)
        if r.returncode != 0:
            print("  sim failed:", r.stderr[-2000:], flush=True)
            continue
        print(f"  {len(list(iter_games(pgn)))} games played in {time.time() - t0:.0f}s",
              flush=True)

        cfg.workers = workers
        units = collect_units(pgn, cfg, player_filter={"simbot"},
                              min_moves=10, on_progress=None)
        if not units:
            print("  no qualifying SimBot units", flush=True)
            continue
        md, report_dict = build_report(units, baseline, cfg)
        json_path = os.path.join(out_dir, f"{slug}_report.json")
        with open(json_path, "w") as fh:
            json.dump(report_dict, fh, indent=2)
        with open(os.path.join(out_dir, f"{slug}_report.md"), "w") as fh:
            fh.write(md)
        try:
            summary, rows = evaluate_outliers(json_path, DISPERSION)
            with open(os.path.join(out_dir, f"{slug}_outliers.json"), "w") as fh:
                json.dump({"summary": summary, "rows": rows}, fh, indent=2)
            all_res[slug] = {"units": len(units),
                             "n_moves": sum(u.n_moves for u in units),
                             "outlier_summary": summary}
            print(f"  {slug}: units={len(units)} "
                  f"z_flags={sum(1 for f in report_dict['features'] if f['flagged'])} "
                  f"outliers={summary.get('player_outliers')} "
                  f"mean|z|={summary.get('mean_abs_player_z', 0):.2f}",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            print("  outlier check failed:", e, flush=True)
    return all_res


def write_summary(models, out_dir):
    """Collate whatever results exist under out_dir into summary.md/json."""
    op_dir = os.path.join(out_dir, "offpolicy")
    su_dir = os.path.join(out_dir, "suite")
    si_dir = os.path.join(out_dir, "sim")
    lines = ["# Move-probability model comparison (legacy vs policy nets)", ""]
    summary = {"models": {}, "offpolicy": {}, "suite": {}, "sim": {}}

    def _load(path):
        if not os.path.isfile(path):
            return None
        with open(path) as fh:
            return json.load(fh)

    models = [m for m in models if True]
    # --- off-policy ---
    lines += ["## Off-policy replay (same human games, teacher-forced)", ""]
    lines.append("| model | n | exact match | bot T1 | human T1 | bot ACPL | human ACPL | bot blunder | bot EMT | outliers |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in models:
        slug = model_slug(model)
        ev = _load(os.path.join(op_dir, slug + "_eval.json"))
        if ev is None:
            continue
        ov = ev["overall"]
        summary["offpolicy"][slug] = ov
        lines.append(
            f"| {slug} | {ev['n_positions_paired']} | {ov.get('exact_match_rate', 0):.4f} "
            f"| {ov.get('bot_t1', 0):.4f} | {ov.get('human_t1', 0):.4f} "
            f"| {ov.get('bot_acpl', 0):.2f} | {ov.get('human_acpl', 0):.2f} "
            f"| {ov.get('bot_blunder', 0):.4f} | {ov.get('bot_emt', 0):.3f} "
            f"| {ev.get('outlier_summary', {}).get('player_outliers', 'n/a')} |")
    lines.append("")

    # --- suite ---
    lines += ["## Position suite (default_bullet_60plus0, 10 draws/position)", ""]
    lines.append("| model | regressions | positions | draws |")
    lines.append("|---|---:|---:|---:|")
    for model in models:
        slug = model_slug(model)
        res = _load(os.path.join(su_dir, slug + ".json"))
        if res is None:
            continue
        summary["suite"][slug] = {
            "regressions": res["n_regressions"],
            "n_positions": res["n_positions"],
            "draws": res["draws_per_position"]}
        lines.append(f"| {slug} | {res['n_regressions']} | {res['n_positions']} "
                     f"| {res['draws_per_position']} |")
    lines.append("")

    # --- sim + cheat detection ---
    lines += ["## Self-play + cheat detection (60 games/model, 60+0)", ""]
    keys = ["t1_match_rate", "t2_match_rate", "t3_match_rate", "acpl",
            "acpl_middlegame", "acpl_endgame", "blunder_rate",
            "mean_emt", "instant_move_rate", "long_think_rate"]
    lines.append("| model | units | z-flags | outliers | mean|z| | "
                 "T1 | T2 | T3 | ACPL | ACPL mid | blunder | mean EMT |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in models:
        slug = model_slug(model)
        rep = _load(os.path.join(si_dir, slug + "_report.json"))
        outl = _load(os.path.join(si_dir, slug + "_outliers.json"))
        if rep is None:
            continue
        feats = {f["key"]: f for f in rep["features"]}
        def bv(k, feats=feats):
            f = feats.get(k)
            return f["bot_value"] if f else None
        os_s = (outl or {}).get("summary", {}) if outl else {}
        zflags = sum(1 for f in rep["features"] if f.get("flagged"))
        summary["sim"][slug] = {
            "units": rep["bot"]["n_units"], "n_moves": rep["bot"]["n_moves"],
            "z_flags": zflags, "outlier_summary": os_s,
            "features": {k: bv(k) for k in keys},
        }
        vals = [bv(k) for k in ("t1_rate", "t2_rate",
                                "t3_rate", "acpl",
                                "acpl_middlegame", "blunder_rate",
                                "movetime_mean")]
        lines.append(
            f"| {slug} | {rep['bot']['n_units']} | {zflags} "
            f"| {os_s.get('player_outliers', 'n/a')} "
            f"| {os_s.get('mean_abs_player_z', float('nan')):.2f} | "
            + " | ".join("n/a" if v is None else (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
                         for v in vals) + " |")
    lines.append("")
    md = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write(md)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(md)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["legacy", "policy_m11_full.pt",
                             "policy_m2_mixed.pt", "policy_m2b_full.pt"],
                    help="model specs: 'legacy' or a checkpoint filename")
    ap.add_argument("--modes", nargs="+",
                    default=["offpolicy", "suite", "sim"],
                    choices=["offpolicy", "suite", "sim", "summary"])
    ap.add_argument("--out-dir", default=os.path.join(
        REPO, "cheat_detection", "runs", "prob_models"))
    ap.add_argument("--max-units", type=int, default=30)
    ap.add_argument("--min-moves", type=int, default=10)
    ap.add_argument("--offpolicy-seed", type=int, default=1)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--sim-workers", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6,
                    help="offpolicy replay workers")
    ap.add_argument("--tc", default="60+0")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    models = args.models

    if "offpolicy" in args.modes:
        run_offpolicy(models, args.out_dir, max_units=args.max_units,
                      workers=args.workers, seed=args.offpolicy_seed,
                      min_moves=args.min_moves, tc=args.tc)
    if "suite" in args.modes:
        run_suite(models, args.out_dir, draws=args.draws, seed=args.offpolicy_seed)
    if "sim" in args.modes:
        run_sim(models, args.out_dir, games=args.games,
                workers=args.sim_workers, seed=args.offpolicy_seed, tc=args.tc)
    if "summary" in args.modes:
        write_summary(models, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
