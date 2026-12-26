"""Configuration persistence, profile discovery, and CLI command builders."""
from __future__ import annotations

import json
import shlex
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
CALIBRATIONS_DIR = REPO_ROOT / "auto_calibration" / "calibrations"
OFFLINE_SCREENSHOTS_DIR = REPO_ROOT / "auto_calibration" / "offline_screenshots"
XEPHYR_SCRIPT = REPO_ROOT / "scripts" / "utilities" / "xephyr_session.sh"
MODEL_WEIGHTS_DIR = REPO_ROOT / "models" / "model_weights"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "humanchessplayer" / "launcher.json"

SITE_URLS = {
    "lichess": "https://lichess.org",
    "chess_com": "https://www.chess.com/play/online",
}


@dataclass
class ProfileInfo:
    name: str
    path: Path
    site: str = "lichess"
    timestamp: str = ""
    board_size: int = 0

    @property
    def label(self) -> str:
        return f"{self.name} ({self.site})"


@dataclass
class LauncherConfig:
    # Xephyr settings
    xephyr_display: str = ":2"
    xephyr_size: str = "1920x1080"
    xephyr_browser: str = "auto"
    xephyr_url: str = "https://lichess.org"
    xephyr_profile_dir: str = ""
    xephyr_glamor: str = "auto"  # auto | yes | no
    xephyr_mute_audio: bool = False

    # Play (main.py) settings
    use_xephyr: bool = True
    calibration_profile: str = ""
    time_seconds: int = 60
    increment_seconds: int = 0
    games: int = 5
    arena: bool = False
    berserk: bool = False
    rule_berserk: bool = False
    rule_berserk_rating_gap: str = "200"
    rule_berserk_opp_factor: str = "80"
    arena_auto_join: bool = False
    arena_join_at: str = ""
    arena_max_games: int = 0
    arena_tournament_url: str = ""
    arena_tournament_name: str = ""
    auto_start: bool = False
    rematch_probability: float = 0.5

    # Engine & pacing overrides (empty string = use default from constants)
    difficulty: str = ""
    quickness: str = ""
    mouse_quickness: str = ""
    target_rating: str = ""  # "" | "2200" | "2450" | "2700" | "2850"
    opening_book_fast_path: bool = False
    reeval_order: str = ""  # "" | "human" | "random" | "eval"
    midgame_breadth_bonus: str = ""
    prob_model: str = ""  # "" = default | checkpoint filename
    human_search_mode: str = ""  # "" = default (myopic_tree) | myopic_tree | recalibrated | legacy

    # Logging & Audio
    log_level: str = "PERF"
    verbose: bool = True
    sounds_enabled: bool = True

    # Calibration & debug settings
    calib_profile: str = "xephyr"
    calib_site: str = "lichess"
    calib_interval: str = "0.4"
    calib_fresh: bool = False
    calib_no_record: bool = False
    calib_no_visualise: bool = False
    calib_replay_path: str = ""
    offline_dir: str = ""
    offline_extract_all: bool = True
    offline_visualise: bool = False
    debug_interval: str = "2.0"
    debug_offline: bool = False

    def save(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG_PATH) -> "LauncherConfig":
        if not path.is_file():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return cls()
        valid_fields = cls.__dataclass_fields__
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


def resolve_python_executable(repo_root: Path = REPO_ROOT) -> str:
    """Prefer the project's venv Python if present, else current interpreter."""
    candidates = [
        repo_root / "venv" / "bin" / "python",
        repo_root / "venv" / "Scripts" / "python.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return sys.executable


def discover_profiles(calibrations_dir: Path = CALIBRATIONS_DIR) -> List[ProfileInfo]:
    """Return all calibration profiles found in auto_calibration/calibrations/."""
    profiles: List[ProfileInfo] = []
    if not calibrations_dir.is_dir():
        return profiles
    for path in sorted(calibrations_dir.glob("*.json")):
        site = "lichess"
        timestamp = ""
        board_size = 0
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            info = data.get("calibration_info", {})
            site = info.get("site") or "lichess"
            timestamp = info.get("timestamp") or ""
            board = data.get("coordinates", {}).get("board", {})
            board_size = int(board.get("width", 0) or 0)
        except Exception:
            pass
        profiles.append(
            ProfileInfo(
                name=path.stem,
                path=path,
                site=site,
                timestamp=timestamp,
                board_size=board_size,
            )
        )
    return profiles


def normalize_display(display: str) -> str:
    d = display.strip()
    if not d:
        return ":2"
    return d if d.startswith(":") else f":{d}"


def build_env_overrides(cfg: LauncherConfig) -> Dict[str, str]:
    """Return environment overrides (e.g. DISPLAY) for bot/calibration commands."""
    env: Dict[str, str] = {"PYTHONUNBUFFERED": "1"}
    if cfg.use_xephyr:
        env["DISPLAY"] = normalize_display(cfg.xephyr_display)
    return env


def build_xephyr_cmd(
    action: str,
    cfg: LauncherConfig,
    script_path: Path = XEPHYR_SCRIPT,
    url_override: str = "",
) -> List[str]:
    """Build command for scripts/utilities/xephyr_session.sh."""
    display = normalize_display(cfg.xephyr_display)
    cmd = ["bash", str(script_path), action, "--display", display]
    if action == "start":
        if cfg.xephyr_size.strip():
            cmd.extend(["--size", cfg.xephyr_size.strip()])
        if cfg.xephyr_browser.strip():
            cmd.extend(["--browser", cfg.xephyr_browser.strip()])
        target_url = url_override.strip() or cfg.xephyr_url.strip()
        if target_url:
            cmd.extend(["--url", target_url])
        if cfg.xephyr_profile_dir.strip():
            cmd.extend(["--profile-dir", cfg.xephyr_profile_dir.strip()])
        if cfg.xephyr_glamor == "yes":
            cmd.append("--glamor")
        elif cfg.xephyr_glamor == "no":
            cmd.append("--no-glamor")
        if cfg.xephyr_mute_audio:
            cmd.append("--mute")
    elif action == "open-url":
        if cfg.xephyr_size.strip():
            cmd.extend(["--size", cfg.xephyr_size.strip()])
        if cfg.xephyr_browser.strip():
            cmd.extend(["--browser", cfg.xephyr_browser.strip()])
        target_url = url_override.strip() or cfg.arena_tournament_url.strip() or cfg.xephyr_url.strip()
        if target_url:
            cmd.extend(["--url", target_url])
        if cfg.xephyr_profile_dir.strip():
            cmd.extend(["--profile-dir", cfg.xephyr_profile_dir.strip()])
        if cfg.xephyr_glamor == "yes":
            cmd.append("--glamor")
        elif cfg.xephyr_glamor == "no":
            cmd.append("--no-glamor")
        if cfg.xephyr_mute_audio:
            cmd.append("--mute")
    return cmd


def _parse_optional_int(raw: str, field_name: str) -> Optional[int]:
    s = str(raw).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an integer (got {s!r})") from exc


def _parse_optional_float(raw: str, field_name: str) -> Optional[float]:
    s = str(raw).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a number (got {s!r})") from exc


def build_play_cmd(python_exe: str, cfg: LauncherConfig) -> Tuple[List[str], Dict[str, str]]:
    """Build command and env overrides to run main.py."""
    cmd = [
        python_exe,
        "-u",
        "main.py",
        "-t",
        str(int(cfg.time_seconds)),
        "-i",
        str(int(cfg.increment_seconds)),
        "-g",
        str(int(cfg.games)),
    ]

    if cfg.arena:
        cmd.append("-a")
        if cfg.berserk and cfg.rule_berserk:
            raise ValueError(
                "Choose either always berserk or rule-based berserk, not both"
            )
        if cfg.berserk:
            cmd.append("-b")
        elif cfg.rule_berserk:
            cmd.append("--rule-berserk")
            gap = _parse_optional_int(
                cfg.rule_berserk_rating_gap, "Rule-based berserk rating gap"
            )
            if gap is not None:
                if gap < 0:
                    raise ValueError("Rule-based berserk rating gap must be >= 0")
                cmd.extend(["--rule-berserk-gap", str(gap)])
            factor = _parse_optional_float(
                cfg.rule_berserk_opp_factor,
                "Rule-based berserk opponent factor (%)",
            )
            if factor is not None:
                if not (0 < factor <= 100):
                    raise ValueError(
                        "Rule-based berserk opponent factor must be in (0, 100]"
                    )
                cmd.extend(["--rule-berserk-opp-factor", f"{factor:g}"])
        if cfg.arena_auto_join:
            cmd.append("--auto-join")
            arena_url = cfg.arena_tournament_url.strip()
            arena_name = cfg.arena_tournament_name.strip()
            if arena_url:
                cmd.extend(["--arena-url", arena_url])
            elif arena_name:
                cmd.extend(["--arena-name", arena_name])
        join_at = cfg.arena_join_at.strip()
        if join_at:
            from common.lichess_tournaments import seconds_until_local_hhmm
            seconds_until_local_hhmm(join_at)  # validate HH:MM format
            cmd.extend(["--join-at", join_at])
        max_g = _parse_optional_int(str(cfg.arena_max_games), "Arena max games")
        if max_g is not None and max_g > 0:
            cmd.extend(["--arena-max-games", str(max_g)])
    elif cfg.auto_start:
        cmd.append("--auto-start")

    rematch_prob = _parse_optional_float(
        str(cfg.rematch_probability), "Rematch probability"
    )
    if rematch_prob is not None:
        if not (0.0 <= rematch_prob <= 1.0):
            raise ValueError("Rematch probability must be between 0 and 1")
        if not cfg.arena:
            cmd.extend(["--rematch-probability", f"{rematch_prob:g}"])

    difficulty = _parse_optional_int(cfg.difficulty, "Difficulty")
    if difficulty is not None:
        cmd.extend(["-d", str(difficulty)])

    quickness = _parse_optional_float(cfg.quickness, "Quickness")
    if quickness is not None:
        cmd.extend(["-q", str(quickness)])

    mouse_q = _parse_optional_float(cfg.mouse_quickness, "Mouse quickness")
    if mouse_q is not None:
        cmd.extend(["-m", str(mouse_q)])

    target_rating = _parse_optional_int(cfg.target_rating, "Target rating")
    if target_rating is not None:
        cmd.extend(["--target-rating", str(target_rating)])

    if cfg.opening_book_fast_path:
        cmd.append("--opening-book-fast-path")

    if cfg.reeval_order.strip():
        cmd.extend(["--reeval-order", cfg.reeval_order.strip()])

    if cfg.prob_model.strip():
        cmd.extend(["--prob-model", cfg.prob_model.strip()])

    if cfg.human_search_mode.strip():
        cmd.extend(["--human-search-mode", cfg.human_search_mode.strip()])

    breadth = _parse_optional_int(cfg.midgame_breadth_bonus, "Midgame breadth bonus")
    if breadth is not None:
        cmd.extend(["--midgame-breadth-bonus", str(breadth)])

    if cfg.log_level.strip():
        cmd.extend(["--log-level", cfg.log_level.strip()])

    if cfg.verbose:
        cmd.append("--verbose")

    if cfg.calibration_profile.strip():
        cmd.extend(["--calibration-profile", cfg.calibration_profile.strip()])

    env = build_env_overrides(cfg)
    if not cfg.sounds_enabled:
        env["HCP_SOUNDS"] = "0"
    return cmd, env


def build_live_calibrator_cmd(python_exe: str, cfg: LauncherConfig) -> Tuple[List[str], Dict[str, str]]:
    """Build command and env overrides to run auto_calibration.live_calibrator."""
    profile = cfg.calib_profile.strip()
    if not profile:
        raise ValueError("Calibration profile name is required")
    cmd = [
        python_exe,
        "-u",
        "-m",
        "auto_calibration.live_calibrator",
        "--profile",
        profile,
        "--site",
        cfg.calib_site.strip() or "lichess",
    ]
    interval = _parse_optional_float(cfg.calib_interval, "Capture interval")
    if interval is not None:
        cmd.extend(["--interval", str(interval)])
    if cfg.calib_fresh:
        cmd.append("--fresh")
    if cfg.calib_no_record:
        cmd.append("--no-record")
    if cfg.calib_no_visualise:
        cmd.append("--no-visualise")
    if cfg.calib_replay_path.strip():
        cmd.extend(["--replay", cfg.calib_replay_path.strip()])
    env = {"PYTHONUNBUFFERED": "1"} if cfg.calib_replay_path.strip() else build_env_overrides(cfg)
    return cmd, env


def build_offline_fitter_cmd(python_exe: str, cfg: LauncherConfig) -> Tuple[List[str], Dict[str, str]]:
    """Build command and env overrides to run auto_calibration.offline_fitter."""
    profile = cfg.calib_profile.strip()
    if not profile:
        raise ValueError("Calibration profile name is required")
    screenshots_dir = cfg.offline_dir.strip() or str(OFFLINE_SCREENSHOTS_DIR / profile)
    cmd = [
        python_exe,
        "-u",
        "-m",
        "auto_calibration.offline_fitter",
        "--dir",
        screenshots_dir,
        "--site",
        cfg.calib_site.strip() or "lichess",
        "--profile",
        profile,
    ]
    if cfg.offline_extract_all:
        cmd.append("--extract-all")
    if cfg.offline_visualise:
        cmd.append("--visualise")
    return cmd, {"PYTHONUNBUFFERED": "1"}


def build_readback_test_cmd(python_exe: str, cfg: LauncherConfig) -> Tuple[List[str], Dict[str, str]]:
    """Build command and env overrides to run auto_calibration.calibration_readback_test."""
    profile = cfg.calib_profile.strip() or cfg.calibration_profile.strip()
    if not profile:
        raise ValueError("Calibration profile name is required")
    screenshots_dir = cfg.offline_dir.strip() or str(OFFLINE_SCREENSHOTS_DIR / profile)
    cmd = [
        python_exe,
        "-u",
        "-m",
        "auto_calibration.calibration_readback_test",
        "--screenshots",
        screenshots_dir,
        "--profile",
        profile,
    ]
    return cmd, {"PYTHONUNBUFFERED": "1"}


def build_debug_cmd(python_exe: str, cfg: LauncherConfig) -> Tuple[List[str], Dict[str, str]]:
    """Build command and env overrides to run main.py --debug."""
    cmd = [python_exe, "-u", "main.py", "--debug"]
    interval = _parse_optional_float(cfg.debug_interval, "Debug interval")
    if interval is not None:
        cmd.extend(["--debug-interval", str(interval)])
    profile = cfg.calib_profile.strip() or cfg.calibration_profile.strip()
    if profile:
        cmd.extend(["--calibration-profile", profile])
    if cfg.debug_offline:
        cmd.append("--offline")
        screenshots_dir = cfg.offline_dir.strip() or (
            str(OFFLINE_SCREENSHOTS_DIR / profile) if profile else str(OFFLINE_SCREENSHOTS_DIR)
        )
        cmd.extend(["--offline-dir", screenshots_dir])
    if cfg.verbose:
        cmd.append("--verbose")
    env = {"PYTHONUNBUFFERED": "1"} if cfg.debug_offline else build_env_overrides(cfg)
    return cmd, env


def format_command(cmd: List[str], env_overrides: Optional[Dict[str, str]] = None) -> str:
    """Format a command + env overrides as a copy-pasteable shell string."""
    parts: List[str] = []
    if env_overrides:
        for key, val in env_overrides.items():
            if key == "PYTHONUNBUFFERED":
                continue
            parts.append(f"{key}={shlex.quote(val)}")
    parts.extend(shlex.quote(arg) for arg in cmd)
    return " ".join(parts)


def discover_prob_models(weights_dir: Path = MODEL_WEIGHTS_DIR) -> List[str]:
    """Return the policy-net checkpoint filenames under models/model_weights/.

    Used by the launcher's Move Model selector; the engine accepts a bare
    filename from this list as --prob-model.
    """
    if not weights_dir.is_dir():
        return []
    return sorted(p.name for p in weights_dir.glob("policy_*.pt"))
