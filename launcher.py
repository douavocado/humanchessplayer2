#!/usr/bin/env python3
"""Launch the HumanChessPlayer desktop Control Center GUI."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

from gui.app import main


if __name__ == "__main__":
    main()
