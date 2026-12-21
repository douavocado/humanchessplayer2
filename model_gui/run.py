#!/usr/bin/env python3
"""Launcher script for the Chess MoveScorer GUI (Model Explorer)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def check_dependencies() -> Tuple[bool, str]:
    """Check if all required dependencies are installed."""
    try:
        import PySide6  # noqa: F401
        import cairosvg  # noqa: F401
        import chess  # noqa: F401
        import joblib  # noqa: F401
        import torch  # noqa: F401

        return True, "All dependencies found"
    except ImportError as e:
        return False, str(e)


def install_dependencies() -> Tuple[bool, str]:
    """Attempt to install missing dependencies."""
    requirements_file = Path(__file__).resolve().parent / "requirements.txt"

    if not requirements_file.is_file():
        return False, "Requirements file not found"

    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(requirements_file)])
        return True, "Dependencies installed successfully"
    except subprocess.CalledProcessError as e:
        return False, f"Failed to install dependencies: {e}"


def check_model_weights() -> Tuple[bool, str]:
    """Check if model weights are available."""
    weights_dir = REPO_ROOT / "models" / "model_weights"
    weight_files = [
        "piece_selector_opening_weights.pth",
        "piece_to_opening_weights.pth",
        "piece_selector_midgame_weights.pth",
        "piece_to_midgame_weights.pth",
        "piece_selector_endgame_weights.pth",
        "piece_to_endgame_weights.pth",
        "piece_selector_defensive_tactics_weights.pth",
        "piece_to_defensive_tactics_weights.pth",
    ]

    missing = [name for name in weight_files if not (weights_dir / name).is_file()]
    if missing:
        return False, f"Missing model weights in {weights_dir}: {', '.join(missing)}"

    return True, "Model weights found"


def _report_error(title: str, message: str) -> None:
    print(f"Error ({title}): {message}", file=sys.stderr)
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv[:1])
        QMessageBox.critical(None, title, message)
    except Exception:
        pass


def main() -> int:
    """Main launcher function."""
    deps_ok, deps_msg = check_dependencies()
    if not deps_ok:
        print(f"Missing dependencies: {deps_msg}", file=sys.stderr)
        print("Attempting to install dependencies...", file=sys.stderr)

        install_ok, install_msg = install_dependencies()
        if not install_ok:
            _report_error("Missing Dependencies", f"Failed to install dependencies: {install_msg}")
            return 1
        print(install_msg)

    weights_ok, weights_msg = check_model_weights()
    if not weights_ok:
        _report_error(
            "Missing Model Weights",
            f"{weights_msg}\n\nPlease ensure model weights are in the correct location.",
        )
        return 1

    print(weights_msg)

    try:
        from model_gui.app import main as app_main

        return int(app_main(sys.argv[1:]))
    except Exception as e:
        _report_error("Launch Error", f"Failed to launch application: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
