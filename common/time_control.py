"""Time-control string helpers shared by the CLI and lobby UI."""
from __future__ import annotations

# Lichess writes 15/30/45-second base clocks with quarter-minute glyphs
# ("¼+0", "½+0", "¾+0").  Those are the only way to ask for an
# UltraBullet-style casual seek (15s) because quick pairing has no such
# button.
_QUARTER_MINUTE_GLYPHS = {15: "¼", 30: "½", 45: "¾"}


def format_time_control(seconds: int, increment: int) -> str:
    """Format ``(base seconds, increment seconds)`` as a Lichess TC string."""
    seconds = int(seconds)
    increment = int(increment)
    if seconds in _QUARTER_MINUTE_GLYPHS:
        base = _QUARTER_MINUTE_GLYPHS[seconds]
    elif seconds >= 60 and seconds % 60 == 0:
        base = str(seconds // 60)
    else:
        base = f"{seconds / 60:g}"
    return f"{base}+{increment}"
