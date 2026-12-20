"""Opt-in public Lichess tournament schedule fetcher (unauthenticated, stdlib only).

This module NEVER runs automatically; it is only invoked when the user
explicitly clicks "Fetch Tournaments" in the GUI. Uses only the public
unauthenticated ``GET https://lichess.org/api/tournament`` endpoint with
zero cookies, tokens, or account identifiers.
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional


LICHESS_TOURNAMENTS_API = "https://lichess.org/api/tournament"


@dataclass
class LichessTournament:
    tournament_id: str
    full_name: str
    status: str  # "started" | "created"
    clock_limit: int  # seconds
    clock_increment: int  # seconds
    minutes: int
    starts_at_ms: int
    finishes_at_ms: int
    rated: bool
    variant_key: str
    nb_players: int
    perf_name: str

    @property
    def url(self) -> str:
        return f"https://lichess.org/tournament/{self.tournament_id}"

    @property
    def time_control_str(self) -> str:
        if self.clock_limit % 60 == 0 and self.clock_limit >= 60:
            mins = self.clock_limit // 60
            return f"{mins}+{self.clock_increment}"
        if self.clock_limit == 30:
            return f"½+{self.clock_increment}"
        if self.clock_limit == 15:
            return f"¼+{self.clock_increment}"
        return f"{self.clock_limit}s+{self.clock_increment}"

    @property
    def start_local_hhmm(self) -> str:
        if self.starts_at_ms <= 0:
            return ""
        return datetime.fromtimestamp(self.starts_at_ms / 1000.0).strftime("%H:%M")

    def format_label(self, now_ts: Optional[float] = None) -> str:
        now = time.time() if now_ts is None else now_ts
        if self.status == "started":
            rem_min = max(0, int((self.finishes_at_ms / 1000.0 - now) // 60))
            tag = f"LIVE ({rem_min}m left)"
        else:
            wait_min = max(0, int((self.starts_at_ms / 1000.0 - now + 30) // 60))
            tag = f"{self.start_local_hhmm} (in {wait_min}m)"
        rated_tag = "Rated" if self.rated else "Casual"
        return (
            f"[{tag}] {self.full_name}  •  {self.time_control_str} "
            f"• {self.minutes}m • {rated_tag} • {self.nb_players}p"
        )


def parse_tournaments_payload(
    payload: Dict[str, Any],
    standard_only: bool = True,
    max_upcoming_hours: float = 6.0,
    now_ts: Optional[float] = None,
) -> List[LichessTournament]:
    """Parse Lichess ``/api/tournament`` JSON into a sorted list of joinable arenas."""
    now = time.time() if now_ts is None else now_ts
    cutoff_ms = int((now + max_upcoming_hours * 3600.0) * 1000.0)

    results: List[LichessTournament] = []
    seen_ids = set()

    for bucket, status in (("started", "started"), ("created", "created")):
        items = payload.get(bucket) or []
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            tid = str(item.get("id") or "").strip()
            if not tid or tid in seen_ids:
                continue

            variant = item.get("variant") or {}
            variant_key = str(variant.get("key") or "standard").lower()
            if standard_only and variant_key != "standard":
                continue

            # Skip private/password-protected or team-restricted arenas that can't be freely joined.
            if item.get("private") or item.get("hasMaxRating") or item.get("minRating"):
                pass  # Keep rating-bounded arenas visible, only skip private password arenas
            if item.get("private"):
                continue

            starts_at = int(item.get("startsAt") or 0)
            finishes_at = int(item.get("finishesAt") or 0)
            if status == "created" and starts_at > cutoff_ms:
                continue
            if status == "started" and finishes_at > 0 and finishes_at < int(now * 1000):
                continue

            clock = item.get("clock") or {}
            limit = int(clock.get("limit") or 0)
            inc = int(clock.get("increment") or 0)
            if limit <= 0:
                continue

            perf = item.get("perf") or {}
            t = LichessTournament(
                tournament_id=tid,
                full_name=str(item.get("fullName") or tid),
                status=status,
                clock_limit=limit,
                clock_increment=inc,
                minutes=int(item.get("minutes") or 0),
                starts_at_ms=starts_at,
                finishes_at_ms=finishes_at,
                rated=bool(item.get("rated", True)),
                variant_key=variant_key,
                nb_players=int(item.get("nbPlayers") or 0),
                perf_name=str(perf.get("name") or ""),
            )
            results.append(t)
            seen_ids.add(tid)

    # Sort: live arenas first (most players first), then upcoming by soonest start time.
    results.sort(
        key=lambda t: (
            0 if t.status == "started" else 1,
            -t.nb_players if t.status == "started" else t.starts_at_ms,
            t.full_name,
        )
    )
    return results


def fetch_public_tournaments(
    timeout: float = 8.0,
    standard_only: bool = True,
    max_upcoming_hours: float = 6.0,
) -> List[LichessTournament]:
    """Fetch public live & upcoming Lichess arenas via the unauthenticated API."""
    req = urllib.request.Request(
        LICHESS_TOURNAMENTS_API,
        headers={"Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        return []
    return parse_tournaments_payload(
        payload,
        standard_only=standard_only,
        max_upcoming_hours=max_upcoming_hours,
    )


def seconds_until_local_hhmm(
    hhmm: str,
    now: Optional[datetime] = None,
) -> float:
    """Return non-negative seconds until local ``HH:MM`` (24-hour).

    If ``HH:MM`` is earlier today by <= 6 hours, returns 0.0 (join immediately);
    if earlier by > 6 hours (e.g. it is 23:50 and target is 00:05), rolls over
    to tomorrow. Raises ``ValueError`` for invalid format.
    """
    raw = str(hhmm or "").strip()
    parts = raw.split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM time format, got {raw!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid HH:MM time: {raw!r}")

    cur = datetime.now() if now is None else now
    target = cur.replace(hour=hour, minute=minute, second=0, microsecond=0)
    delta = (target - cur).total_seconds()
    if delta < -6 * 3600:
        target = target + timedelta(days=1)
        delta = (target - cur).total_seconds()
    return max(0.0, delta)
