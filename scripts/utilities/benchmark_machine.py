"""Cross-platform machine benchmark for HumanChessPlayer.

Measures the real components that govern live-play responsiveness on the
current machine and compares them against the repo's reference baselines:

  - System summary (OS, CPU, cores, RAM, Linux power profile)
  - Stockfish UCI bench (1 thread and configured STOCKFISH_THREADS / 4 threads)
  - PyTorch ProbModel NN inference latency across thread counts
  - Full Engine.update_info + make_move compute wall time with NN vs Stockfish
    breakdown (reproducibly seeded by default; skipped with --quick)
  - Board vision pipeline (remove_background_colours, get_fen_from_image,
    turn detection, clock OCR)
  - Optional live-session [PERF] log percentiles (--log logs/latest/client.log)

Usage:
    venv/bin/python -m scripts.utilities.benchmark_machine
    venv/bin/python -m scripts.utilities.benchmark_machine --model policy_m2_mixed.pt
    venv/bin/python -m scripts.utilities.benchmark_machine --quick
    venv/bin/python -m scripts.utilities.benchmark_machine --profile xephyr --log logs/latest/client.log
"""

from __future__ import annotations

import argparse
import os
import platform
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import chess
import cv2
import numpy as np
import torch

from common.constants import PATH_TO_STOCKFISH
from common.search_constants import STOCKFISH_HASH_MB, STOCKFISH_THREADS

REPO_ROOT = Path(__file__).resolve().parents[2]

# Representative fixed positions spanning all game phases (White to move).
BENCH_POSITIONS = [
    ("opening", "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", 58.0, 58.0),
    ("midgame_1", "r1bq1rk1/pp2bppp/2nppn2/8/3NP3/2N1B3/PPP1BPPP/R2Q1RK1 w - - 6 9", 48.0, 46.0),
    ("midgame_2", "r2q1rk1/1p1nbppp/p2ppn2/8/3NP1b1/2N1BP2/PPPQ2PP/2KR1B1R w - - 1 11", 40.0, 41.0),
    ("midgame_3", "2r2rk1/1p1qbppp/p2p1n2/4p3/4P3/1NN1BP2/PPPQ2PP/2KR3R w - - 2 14", 35.0, 33.0),
    ("endgame_1", "4r1k1/pp3ppp/2p5/8/3P4/4P1P1/PP3P1P/3R2K1 w - - 0 25", 22.0, 20.0),
    ("scramble", "6k1/5p2/4p1p1/3pP2p/3P3P/5PP1/6K1/8 w - - 0 40", 6.0, 7.0),
]

# Reference numbers from the dev machine (simulation/latency_model.py & CLAUDE.md)
REF_FEN_MS = 12.0
REF_DET_OVERHEAD_MS = 158.0


def _cpu_model() -> str:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _ram_gib() -> float | None:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024 * 1024)
        except (OSError, ValueError):
            pass
    elif sys.platform == "win32":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / (1024 ** 3)
        except (AttributeError, OSError):
            return None
    return None


def _power_profile() -> str | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        res = subprocess.run(
            ["powerprofilesctl", "get"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except OSError:
        pass
    return None


def bench_stockfish(threads: int, hash_mb: int = 16, depth: int = 13) -> dict | None:
    """Run Stockfish's built-in UCI ``bench`` command and parse nodes/sec."""
    if not Path(PATH_TO_STOCKFISH).is_file():
        return None
    cmd_input = f"bench {hash_mb} {threads} {depth}\nquit\n"
    res = subprocess.run(
        [PATH_TO_STOCKFISH],
        input=cmd_input,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    output = res.stdout + "\n" + res.stderr
    nps_m = re.search(r"Nodes/second\s*:\s*(\d+)", output)
    ms_m = re.search(r"Total time \(ms\)\s*:\s*(\d+)", output)
    nodes_m = re.search(r"Nodes searched\s*:\s*(\d+)", output)
    if not nps_m:
        return None
    return {
        "threads": threads,
        "nps": int(nps_m.group(1)),
        "time_ms": int(ms_m.group(1)) if ms_m else None,
        "nodes": int(nodes_m.group(1)) if nodes_m else None,
    }


def bench_vision(profile: str | None = None, runs: int = 25) -> dict:
    """Benchmark remove_background_colours and get_fen_from_image."""
    if profile:
        os.environ["HCP_CALIBRATION_PROFILE"] = profile

    from chessimage.image_scrape_utils import (
        STEP,
        check_turn_from_last_moved,
        get_fen_from_image,
        remove_background_colours,
    )

    board_img = None
    source_desc = f"synthetic {STEP * 8}x{STEP * 8}"
    if profile:
        shots_dir = REPO_ROOT / "auto_calibration" / "offline_screenshots" / profile
        cfg_path = REPO_ROOT / "auto_calibration" / "calibrations" / f"{profile}.json"
        if shots_dir.is_dir() and cfg_path.is_file():
            import json

            cfg = json.loads(cfg_path.read_text())
            b = cfg.get("coordinates", {}).get("board")
            pngs = sorted(shots_dir.glob("play_*.png")) or sorted(shots_dir.glob("*.png"))
            if b and pngs:
                full = cv2.imread(str(pngs[0]))
                if full is not None:
                    board_img = full[b["y"]:b["y"] + b["height"], b["x"]:b["x"] + b["width"]]
                    source_desc = f"{pngs[0].name} ({board_img.shape[1]}x{board_img.shape[0]})"

    if board_img is None:
        size = STEP * 8
        board_img = np.zeros((size, size, 3), dtype=np.uint8)
        for r in range(8):
            for c in range(8):
                col = (210, 238, 238) if (r + c) % 2 == 0 else (86, 150, 118)
                board_img[r * STEP:(r + 1) * STEP, c * STEP:(c + 1) * STEP] = col

    # Warmup
    fen = get_fen_from_image(board_img, bottom="w")
    check_turn_from_last_moved(fen, board_img, bottom="w")

    bg_ms, fen_ms, turn_ms = [], [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        remove_background_colours(board_img)
        bg_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        fen = get_fen_from_image(board_img, bottom="w")
        fen_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        check_turn_from_last_moved(fen, board_img, bottom="w")
        turn_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "source": source_desc,
        "bg_p50": float(np.median(bg_ms)),
        "bg_min": float(np.min(bg_ms)),
        "fen_p50": float(np.median(fen_ms)),
        "fen_min": float(np.min(fen_ms)),
        "turn_p50": float(np.median(turn_ms)),
    }


def bench_engine(
    quick: bool = False,
    prob_model: str | None = None,
    seed: int | None = 42,
) -> dict:
    """Benchmark ProbModel NN inference and (optionally) full Engine.make_move."""
    from engine import Engine

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    t_init = time.perf_counter()
    eng = Engine(playing_level=2, prob_model=prob_model)
    init_ms = (time.perf_counter() - t_init) * 1000.0

    try:
        model_name = getattr(eng.prob_model, "name", type(eng.prob_model).__name__)
        model_desc = (
            eng.prob_model.describe()
            if hasattr(eng.prob_model, "describe")
            else str(model_name)
        )
        board = chess.Board(BENCH_POSITIONS[1][1])
        # Time the installed probability model through its portable entry
        # point (works for the legacy scorer blend and a policy net alike).
        from engine_components.human_move_logic import _context_for
        orig_threads = torch.get_num_threads()
        candidate_threads = sorted({t for t in (1, 2, 4, orig_threads) if t <= max(1, os.cpu_count() or 1)}, reverse=True)

        def _predict_once():
            ctx = _context_for(eng, board)
            return eng.prob_model.predict_moves(ctx)

        nn_results = {}
        for nth in candidate_threads:
            torch.set_num_threads(nth)
            _predict_once()  # warmup
            ts = []
            for _ in range(12):
                t0 = time.perf_counter()
                _predict_once()
                ts.append((time.perf_counter() - t0) * 1000.0)
            nn_results[nth] = float(np.median(ts))
        torch.set_num_threads(orig_threads)

        make_move_rows = []
        if not quick:
            # Instrument NN vs Stockfish time inside update_info + make_move.
            counters = {"nn_calls": 0, "nn_ms": 0.0, "sf_calls": 0, "sf_ms": 0.0}
            orig_predict = eng.prob_model.predict_moves
            orig_sf_analyse = eng.stockfish_engine.analyse
            orig_ponder_analyse = eng.ponder_stockfish_engine.analyse

            def _timed_predict(*a, **kw):
                t0 = time.perf_counter()
                out = orig_predict(*a, **kw)
                counters["nn_ms"] += (time.perf_counter() - t0) * 1000.0
                counters["nn_calls"] += 1
                return out

            def _timed_sf_analyse(*a, **kw):
                t0 = time.perf_counter()
                out = orig_sf_analyse(*a, **kw)
                counters["sf_ms"] += (time.perf_counter() - t0) * 1000.0
                counters["sf_calls"] += 1
                return out

            def _timed_ponder_analyse(*a, **kw):
                t0 = time.perf_counter()
                out = orig_ponder_analyse(*a, **kw)
                counters["sf_ms"] += (time.perf_counter() - t0) * 1000.0
                counters["sf_calls"] += 1
                return out

            eng.prob_model.predict_moves = _timed_predict
            eng.stockfish_engine.analyse = _timed_sf_analyse
            eng.ponder_stockfish_engine.analyse = _timed_ponder_analyse

            eng.update_info(
                {
                    "side": True,
                    "self_initial_time": 60,
                    "opp_initial_time": 60,
                    "opp_rating": 2550,
                    "self_rating": 2550,
                    "fens": [BENCH_POSITIONS[0][1]],
                    "self_clock_times": [58.0],
                    "opp_clock_times": [58.0],
                    "last_moves": [],
                },
                auto_update_analytics=False,
            )
            for label, fen, own_t, opp_t in BENCH_POSITIONS:
                counters["nn_calls"] = 0
                counters["nn_ms"] = 0.0
                counters["sf_calls"] = 0
                counters["sf_ms"] = 0.0
                t0 = time.perf_counter()
                eng.update_info(
                    {
                        "fens": [fen],
                        "self_clock_times": [own_t],
                        "opp_clock_times": [opp_t],
                        "last_moves": [],
                    }
                )
                upd_ms = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                out = eng.make_move()
                mk_ms = (time.perf_counter() - t1) * 1000.0
                make_move_rows.append(
                    {
                        "label": label,
                        "update_ms": upd_ms,
                        "make_move_ms": mk_ms,
                        "total_ms": upd_ms + mk_ms,
                        "nn_calls": counters["nn_calls"],
                        "nn_ms": counters["nn_ms"],
                        "sf_calls": counters["sf_calls"],
                        "sf_ms": counters["sf_ms"],
                        "decided_s": float(out["time_take"]),
                    }
                )

        return {
            "model_name": model_name,
            "model_desc": model_desc,
            "seed": seed,
            "init_ms": init_ms,
            "default_torch_threads": orig_threads,
            "nn_by_threads": nn_results,
            "make_move": make_move_rows,
        }
    finally:
        eng.close_engines()


def parse_live_log(log_path: Path) -> dict[str, list[float]]:
    """Extract [PERF] latency arrays (in ms) from a live ``client.log``."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return {
        "Engine make_move": [float(m) * 1000.0 for m in re.findall(r"Time taken to get move from engine: ([0-9.]+)", text)],
        "Realised move time": [float(m) for m in re.findall(r"REALISED MOVE TIME for \w+: ([0-9.]+)ms", text)],
        "Mouse execution": [float(m) for m in re.findall(r"Mouse execution: ([0-9.]+)ms", text)],
        "Detection/overhead": [float(m) for m in re.findall(r"Detection/overhead: ([0-9.]+)ms", text)],
        "Avg scan time": [float(m) for m in re.findall(r"Avg scan time \(last 10\): ([0-9.]+)ms", text)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark this machine for HumanChessPlayer.")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional calibration profile name (uses its real board size/screenshot for vision bench)",
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Optional live client.log path to summarize real-game [PERF] timings",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional probability model checkpoint (e.g. policy_tr_mixed_pin_e8.pt, legacy)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for reproducible Engine.make_move runs (default: 42; use -1 for unseeded)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip multi-position Engine.make_move benchmark (faster)",
    )
    args = parser.parse_args(argv)

    print("=" * 72)
    print("HumanChessPlayer — Machine Benchmark")
    print("=" * 72)
    ram = _ram_gib()
    ram_str = f"{ram:.1f} GiB" if ram is not None else "unknown"
    pwr = _power_profile()
    pwr_str = f" | power={pwr}" if pwr else ""
    print(f"OS:     {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"CPU:    {_cpu_model()} ({os.cpu_count()} logical cores{pwr_str})")
    print(f"RAM:    {ram_str}")
    print(f"Stack:  Python {platform.python_version()} | PyTorch {torch.__version__} | OpenCV {cv2.__version__}")
    print(f"Engine: {Path(PATH_TO_STOCKFISH).name} (STOCKFISH_THREADS={STOCKFISH_THREADS}, Hash={STOCKFISH_HASH_MB}MB)")

    # 1. Stockfish
    print("\n--- Stockfish Bench ---")
    sf_threads = sorted({1, STOCKFISH_THREADS, min(4, os.cpu_count() or 1)})
    for nth in sf_threads:
        res = bench_stockfish(threads=nth, hash_mb=16 if nth == 1 else 64)
        if res:
            print(f"  {nth}T: {res['nps']:>10,d} nps  ({res['time_ms']} ms for {res['nodes']:,d} nodes)")
        else:
            print(f"  {nth}T: FAILED (binary not found or errored)")

    # 2. Vision
    print("\n--- Vision Pipeline ---")
    vis = bench_vision(profile=args.profile)
    ratio = vis["fen_p50"] / REF_FEN_MS
    print(f"  Board sample:              {vis['source']}")
    print(f"  remove_background_colours: p50={vis['bg_p50']:5.2f} ms  (min {vis['bg_min']:.2f} ms)")
    print(f"  get_fen_from_image total:  p50={vis['fen_p50']:5.2f} ms  (min {vis['fen_min']:.2f} ms | ref ~{REF_FEN_MS:.0f} ms, {ratio:.2f}x)")
    print(f"  turn detection:            p50={vis['turn_p50']:5.2f} ms")

    # 3. NN + Engine
    print("\n--- Neural Net & Engine Compute ---")
    seed = None if args.seed is not None and args.seed < 0 else args.seed
    eng = bench_engine(quick=args.quick, prob_model=args.model, seed=seed)
    seed_str = f"seed={eng['seed']}" if eng["seed"] is not None else "unseeded"
    print(f"  Prob model:      {eng['model_desc']} ({seed_str})")
    print(f"  Engine.__init__: {eng['init_ms']:.0f} ms (default torch threads={eng['default_torch_threads']})")
    for nth, ms in eng["nn_by_threads"].items():
        print(f"  ProbModel NN ({nth}T): p50={ms:5.2f} ms")
    if eng["make_move"]:
        totals = [r["total_ms"] for r in eng["make_move"]]
        nn_totals = [r["nn_ms"] for r in eng["make_move"]]
        sf_totals = [r["sf_ms"] for r in eng["make_move"]]
        for r in eng["make_move"]:
            print(
                f"  make_move [{r['label']:10s}]: update={r['update_ms']:4.0f} ms  "
                f"make_move={r['make_move_ms']:4.0f} ms  total={r['total_ms']:4.0f} ms  "
                f"[NN: {r['nn_calls']:2d}c {r['nn_ms']:5.1f} ms | SF: {r['sf_calls']:2d}c {r['sf_ms']:4.0f} ms]  "
                f"(decided {r['decided_s']:.2f}s)"
            )
        print(
            f"  Overall compute: p50={np.median(totals):.0f} ms, mean={np.mean(totals):.0f} ms "
            f"(NN mean={np.mean(nn_totals):.1f} ms, SF mean={np.mean(sf_totals):.0f} ms)"
        )

    # 4. Optional live log stats
    if args.log:
        log_path = Path(args.log)
        print(f"\n--- Live Log Summary ({log_path}) ---")
        if not log_path.is_file():
            print(f"  File not found: {log_path}")
        else:
            stats = parse_live_log(log_path)
            for name, vals in stats.items():
                if not vals:
                    continue
                arr = np.array(vals)
                extra = f" (ref ~{REF_DET_OVERHEAD_MS:.0f} ms)" if name == "Detection/overhead" else ""
                print(
                    f"  {name:20s}: n={len(arr):4d} | p50={np.median(arr):6.1f} ms  "
                    f"mean={arr.mean():6.1f} ms  p90={np.percentile(arr, 90):6.1f} ms  "
                    f"max={arr.max():6.1f} ms{extra}"
                )

    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
