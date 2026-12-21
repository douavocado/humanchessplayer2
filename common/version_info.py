"""Lightweight git + bot-config version stamping for logs and game history.

Captured once per process (cached) and never raises — if ``git`` is unavailable
or the directory is not a git repo, fields degrade cleanly to ``"unknown"``.
"""

from __future__ import annotations

import functools
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_git(args: list[str], cwd: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.check_output(
            ["git", *args],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8", errors="replace").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _read_bot_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    try:
        from common import constants as c

        for key, attr in (
            ("difficulty", "DIFFICULTY"),
            ("quickness", "QUICKNESS"),
            ("mouse_quickness", "MOUSE_QUICKNESS"),
            ("eval_noise_scale", "HUMAN_EVAL_NOISE_SCALE"),
            ("human_prior_min_eval", "HUMAN_PRIOR_MIN_EVAL"),
            ("human_prior_weight", "HUMAN_PRIOR_WEIGHT"),
        ):
            if hasattr(c, attr):
                cfg[key] = getattr(c, attr)
    except (ImportError, AttributeError):
        return cfg
    return cfg


@functools.lru_cache(maxsize=1)
def get_bot_version_info() -> dict[str, Any]:
    """Return cached git revision and key engine-config metadata."""
    commit = _run_git(["rev-parse", "--short", "HEAD"]) or "unknown"
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    subject = _run_git(["log", "-1", "--format=%s"]) or ""
    status = _run_git(["status", "--porcelain", "--untracked-files=no"])
    dirty = bool(status) if commit != "unknown" else False
    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
        "git_subject": subject,
        "bot_config": _read_bot_config(),
    }


def format_version_banner(info: dict[str, Any] | None = None) -> str:
    """Single-line version + config banner suitable for log headers."""
    v = info if info is not None else get_bot_version_info()
    state = "dirty" if v.get("git_dirty") else "clean"
    parts = [f"git={v.get('git_commit', 'unknown')} ({v.get('git_branch', 'unknown')}, {state})"]
    cfg = v.get("bot_config") or {}
    if cfg:
        cfg_str = " ".join(f"{k}={val}" for k, val in cfg.items())
        parts.append(cfg_str)
    return " | ".join(parts)
