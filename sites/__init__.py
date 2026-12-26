"""
Site registry.

A calibration profile names its site in `calibration_info.site`; this maps
that name onto the behaviour. Unknown names fall back to Lichess with a
warning rather than raising, so a typo in a profile degrades to the historic
behaviour instead of preventing the bot from starting.
"""

from .base import GameEndSignal, Site, SiteActions
from .chess_com import ChessComSite
from .lichess import LichessSite

__all__ = ["GameEndSignal", "Site", "SiteActions", "LichessSite", "ChessComSite",
           "get_site", "get_site_for_config", "site_url_for", "site_from_window_title"]

_SITE_CLASSES = {
    LichessSite.name: LichessSite,
    ChessComSite.name: ChessComSite,
    # tolerate the spellings a hand-edited profile is likely to use
    "chesscom": ChessComSite,
    "chess.com": ChessComSite,
}

_INSTANCES = {}


def get_site(name):
    """Return the (cached) Site instance for a registry name."""
    key = (name or LichessSite.name).strip().lower()
    site_cls = _SITE_CLASSES.get(key)
    if site_cls is None:
        print(f"⚠️  Unknown site '{name}', falling back to {LichessSite.name}")
        site_cls = LichessSite
    if site_cls not in _INSTANCES:
        _INSTANCES[site_cls] = site_cls()
    return _INSTANCES[site_cls]


def get_site_for_config(config=None):
    """Return the Site named by the active calibration profile."""
    if config is None:
        from auto_calibration.config import get_config
        config = get_config()
    return get_site(config.get_site())


def site_url_for(site_name):
    """Home/lobby URL for a site name (accepts the same aliases as get_site)."""
    return get_site(site_name).home_url


def site_from_window_title(title):
    """Infer which site a browser window title belongs to, or None.

    Browser window titles include the page title, which carries the site
    domain on both sites (e.g. "... - Chess.com - Google Chrome" or
    "lichess.org • Free Online Chess - Google Chrome").
    """
    low = (title or "").lower()
    if "chess.com" in low:
        return ChessComSite.name
    if "lichess.org" in low or "lichess" in low:
        return LichessSite.name
    return None
