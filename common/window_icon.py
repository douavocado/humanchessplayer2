"""Helper for setting Tkinter window icons consistently across GUIs."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from typing import Union

REPO_ROOT = Path(__file__).resolve().parent.parent
ICONS_DIR = REPO_ROOT / "assets" / "icons"

# X11 _NET_WM_ICON has a finite request size; 128x128 RGBA (~64 KB) is crisp
# and stays well under the X11 max request limit.
_MAX_TK_ICON_PX = 128


def apply_window_icon(root: tk.Misc, icon: Union[str, Path]) -> bool:
    """Attach a PNG icon to a Tk root/toplevel window via ``iconphoto``.

    ``icon`` may be a filename inside ``assets/icons/`` (e.g. ``"controller.png"``)
    or an explicit ``Path``. Returns True if the icon was applied.
    """
    path = Path(icon)
    if not path.is_absolute():
        path = ICONS_DIR / path
    if not path.is_file():
        return False

    photo = None
    try:
        from PIL import Image, ImageTk

        with Image.open(path) as im:
            im = im.convert("RGBA")
            if max(im.size) > _MAX_TK_ICON_PX:
                im.thumbnail((_MAX_TK_ICON_PX, _MAX_TK_ICON_PX), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(im, master=root)
    except Exception:
        try:
            raw = tk.PhotoImage(file=str(path), master=root)
            max_dim = max(raw.width(), raw.height())
            if max_dim > _MAX_TK_ICON_PX:
                factor = max(1, (max_dim + _MAX_TK_ICON_PX - 1) // _MAX_TK_ICON_PX)
                photo = raw.subsample(factor, factor)
            else:
                photo = raw
        except Exception:
            return False

    try:
        root.iconphoto(True, photo)
        # Keep a strong reference so Python's GC does not discard the PhotoImage.
        setattr(root, "_window_icon_ref", photo)
        return True
    except Exception:
        return False
