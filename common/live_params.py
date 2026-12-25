"""Zero-latency live parameter updates from the Control Center GUI.

The GUI sends newline-delimited JSON messages over the child process's stdin
pipe whenever the user changes an Engine, Pacing & Logging setting while
main.py is running:

    {"type": "update_params", "params": {"difficulty": 5, "quickness": 1.2, ...}}

A single daemon thread blocks in ``stdin.readline()`` (0% CPU when idle, no
polling, no locks or checks on the move-making hot path). When a message
arrives it mutates the live scalar attributes on ``ENGINE``, ``mp_original``,
``constants`` / ``search_constants``, and ``SessionLogger`` directly — atomic
attribute swaps under the GIL that take effect on the very next move (even
intragame) with zero added gameplay latency.
"""
from __future__ import annotations

import json
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, TextIO

from common import constants, platform_compat, search_constants, strength_profiles
from common.logging import LogLevel

LOG_LEVEL_MAP = {
    "DEBUG": LogLevel.DEBUG,
    "PERF": LogLevel.PERF,
    "INFO": LogLevel.INFO,
    "WARN": LogLevel.WARN,
    "ERROR": LogLevel.ERROR,
}


def capture_defaults() -> Dict[str, Any]:
    """Snapshot module defaults BEFORE CLI overrides patch them."""
    return {
        "difficulty": constants.DIFFICULTY,
        "quickness": constants.QUICKNESS,
        "mouse_quickness": constants.MOUSE_QUICKNESS,
        "reeval_order": search_constants.REEVAL_ORDER,
        "midgame_breadth_bonus": search_constants.MIDGAME_BREADTH_STRENGTH_BONUS,
        "opening_book_fast_path": constants.OPENING_BOOK_FAST_PATH,
        "prob_model": constants.PROB_MODEL,
        "human_search_mode": search_constants.HUMAN_SEARCH_MODE,
        "sounds_enabled": platform_compat.is_sounds_enabled(),
    }


def apply_live_params(
    params: Dict[str, Any],
    *,
    engine: Any,
    mp_module: Any = None,
    logger: Any = None,
    defaults: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Validate and apply a live parameter update dict in-place.

    Keys present with value ``None`` revert that override to its default from
    ``defaults`` (matching blank text fields in the GUI). Keys absent from
    ``params`` are left untouched.

    Returns a list of ``"key=value"`` strings for parameters whose effective
    value actually changed.
    """
    if not isinstance(params, dict):
        raise ValueError("params must be a JSON object")

    defs = defaults if defaults is not None else capture_defaults()
    changes: List[str] = []

    # 1. Difficulty (-d) -> engine.playing_level
    if "difficulty" in params:
        raw = params["difficulty"]
        val = int(defs["difficulty"]) if raw is None else int(raw)
        if val <= 0:
            raise ValueError(f"difficulty must be > 0, got {val}")
        constants.DIFFICULTY = val
        if mp_module is not None:
            mp_module.DIFFICULTY = val
        if engine is not None and getattr(engine, "playing_level", None) != val:
            engine.playing_level = val
            changes.append(f"difficulty={val}")

    # 2. Target rating + Quickness (-q) -> engine.target_rating, effective_rating, quickness
    # Follows Engine.__init__ precedence: explicit quickness > target_rating > default.
    if "quickness" in params or "target_rating" in params:
        if "target_rating" in params:
            raw_r = params["target_rating"]
            new_target_rating = None if raw_r is None else int(raw_r)
        else:
            new_target_rating = getattr(engine, "target_rating", None) if engine is not None else None

        dial = strength_profiles.resolve(new_target_rating) if new_target_rating is not None else {}
        new_effective_rating = dial.get("effective_rating")

        if "quickness" in params:
            raw_q = params["quickness"]
            explicit_q = None if raw_q is None else float(raw_q)
            if explicit_q is not None and explicit_q <= 0:
                raise ValueError(f"quickness must be > 0, got {explicit_q}")
        else:
            explicit_q = None

        if explicit_q is not None:
            new_quickness = explicit_q
        elif "quickness" in dial:
            new_quickness = float(dial["quickness"])
        else:
            new_quickness = float(defs["quickness"])

        constants.QUICKNESS = new_quickness
        if mp_module is not None:
            mp_module.QUICKNESS = new_quickness

        if engine is not None:
            old_r = getattr(engine, "target_rating", None)
            old_q = getattr(engine, "quickness", None)
            engine.target_rating = new_target_rating
            engine.effective_rating = new_effective_rating
            engine.quickness = new_quickness
            if old_r != new_target_rating:
                r_label = f"{new_target_rating} (eff {new_effective_rating})" if new_target_rating is not None else "default"
                changes.append(f"target_rating={r_label}")
            if old_q != new_quickness:
                changes.append(f"quickness={new_quickness:.3g}")

    # 3. Mouse quickness (-m) -> mp_original.MOUSE_QUICKNESS
    if "mouse_quickness" in params:
        raw_m = params["mouse_quickness"]
        val_m = float(defs["mouse_quickness"]) if raw_m is None else float(raw_m)
        if val_m <= 0:
            raise ValueError(f"mouse_quickness must be > 0, got {val_m}")
        old_m = getattr(mp_module, "MOUSE_QUICKNESS", constants.MOUSE_QUICKNESS) if mp_module is not None else constants.MOUSE_QUICKNESS
        constants.MOUSE_QUICKNESS = val_m
        if mp_module is not None:
            mp_module.MOUSE_QUICKNESS = val_m
        if old_m != val_m:
            changes.append(f"mouse_quickness={val_m:.3g}")

    # 4. Re-eval order -> engine.reeval_order
    if "reeval_order" in params:
        raw_ro = params["reeval_order"]
        val_ro = str(defs["reeval_order"]) if raw_ro is None else str(raw_ro).strip()
        if val_ro not in search_constants.REEVAL_ORDERS:
            raise ValueError(f"reeval_order must be one of {search_constants.REEVAL_ORDERS}, got {val_ro!r}")
        search_constants.REEVAL_ORDER = val_ro
        if engine is not None and getattr(engine, "reeval_order", None) != val_ro:
            engine.reeval_order = val_ro
            changes.append(f"reeval_order={val_ro}")

    # 5. Midgame breadth bonus -> engine.midgame_breadth_strength_bonus
    if "midgame_breadth_bonus" in params:
        raw_b = params["midgame_breadth_bonus"]
        val_b = int(defs["midgame_breadth_bonus"]) if raw_b is None else int(raw_b)
        search_constants.MIDGAME_BREADTH_STRENGTH_BONUS = val_b
        if engine is not None and getattr(engine, "midgame_breadth_strength_bonus", None) != val_b:
            engine.midgame_breadth_strength_bonus = val_b
            changes.append(f"breadth_bonus={val_b}")

    # 6. Opening book fast path -> engine.opening_book_fast_path
    if "opening_book_fast_path" in params:
        val_ob = bool(params["opening_book_fast_path"])
        constants.OPENING_BOOK_FAST_PATH = val_ob
        if engine is not None and getattr(engine, "opening_book_fast_path", None) != val_ob:
            engine.opening_book_fast_path = val_ob
            if not val_ob:
                engine.book_fast_move = None
            changes.append(f"opening_book_fast_path={val_ob}")

    # 6b. Move-probability model -> engine.set_prob_model
    if "prob_model" in params:
        raw_pm = params["prob_model"]
        val_pm = str(defs.get("prob_model", "legacy")) if raw_pm is None else str(raw_pm).strip()
        if not val_pm:
            val_pm = str(defs.get("prob_model", "legacy"))
        constants.PROB_MODEL = val_pm
        if engine is not None:
            old_desc = getattr(getattr(engine, "prob_model", None), "describe", lambda: None)()
            new_desc = engine.set_prob_model(val_pm)
            if new_desc != old_desc:
                changes.append(f"prob_model={new_desc}")

    # 6c. Human search mode -> engine.set_human_search_mode
    if "human_search_mode" in params:
        raw_sm = params["human_search_mode"]
        default_sm = str(defs.get("human_search_mode", search_constants.HUMAN_SEARCH_MODE))
        val_sm = default_sm if raw_sm is None else str(raw_sm).strip()
        if not val_sm:
            val_sm = default_sm
        if val_sm not in search_constants.HUMAN_SEARCH_MODES:
            raise ValueError(
                f"human_search_mode must be one of {search_constants.HUMAN_SEARCH_MODES}, got {val_sm!r}"
            )
        search_constants.HUMAN_SEARCH_MODE = val_sm
        if engine is not None and getattr(engine, "human_search_mode", None) != val_sm:
            new_sm = engine.set_human_search_mode(val_sm)
            changes.append(f"human_search_mode={new_sm}")

    # 7. Log level -> logger._client.min_level & logger._engine.min_level
    if "log_level" in params and logger is not None:
        raw_ll = params["log_level"]
        if raw_ll is not None:
            key = str(raw_ll).strip().upper()
            if key not in LOG_LEVEL_MAP:
                raise ValueError(f"log_level must be one of {tuple(LOG_LEVEL_MAP)}, got {raw_ll!r}")
            lvl = LOG_LEVEL_MAP[key]
            client_ch = getattr(logger, "_client", None)
            engine_ch = getattr(logger, "_engine", None)
            old_lvl = getattr(client_ch, "min_level", None)
            if client_ch is not None:
                client_ch.min_level = lvl
            if engine_ch is not None:
                engine_ch.min_level = lvl
            if old_lvl != lvl:
                changes.append(f"log_level={key}")

    # 8. Verbose console (-v) -> logger.console_output
    if "verbose" in params and logger is not None:
        val_v = bool(params["verbose"])
        old_v = getattr(logger, "console_output", None)
        logger.console_output = val_v
        if old_v != val_v:
            changes.append(f"verbose={val_v}")

    # 9. Notification sounds -> platform_compat.SOUNDS_ENABLED
    if "sounds_enabled" in params:
        raw_s = params["sounds_enabled"]
        val_s = bool(defs.get("sounds_enabled", True)) if raw_s is None else bool(raw_s)
        old_s = platform_compat.is_sounds_enabled()
        platform_compat.set_sounds_enabled(val_s)
        if old_s != val_s:
            changes.append(f"sounds={'on' if val_s else 'off'}")

    return changes


def start_stdin_listener(
    *,
    get_engine: Callable[[], Any],
    mp_module: Any = None,
    logger: Any = None,
    defaults: Optional[Dict[str, Any]] = None,
    stream: Optional[TextIO] = None,
) -> threading.Thread:
    """Start a blocking daemon thread reading live-param JSON lines from stdin."""
    src = sys.stdin if stream is None else stream
    defs = defaults if defaults is not None else capture_defaults()

    def _loop() -> None:
        try:
            for raw_line in iter(src.readline, ""):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    if not isinstance(msg, dict) or msg.get("type") != "update_params":
                        continue
                    changes = apply_live_params(
                        msg.get("params", {}),
                        engine=get_engine(),
                        mp_module=mp_module,
                        logger=logger,
                        defaults=defs,
                    )
                    if changes:
                        summary = ", ".join(changes)
                        print(f"[LIVE] Updated params: {summary}", flush=True)
                        if logger is not None and hasattr(logger, "client_info"):
                            logger.client_info(f"Live params updated: {summary}")
                except Exception as exc:
                    print(f"[LIVE] Ignored invalid update: {exc}", flush=True)
        except Exception:
            pass

    thread = threading.Thread(target=_loop, name="hcp-live-params", daemon=True)
    thread.start()
    return thread
