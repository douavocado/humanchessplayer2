"""Rule-based arena berserk decision.

In arena mode the bot can berserk only when it has a configured rating edge
over the opponent's *effective* rating:

    self_rating > effective_opp_rating + rating_gap

where ``effective_opp_rating`` is the opponent's displayed rating normally,
and ``opponent_rating * opp_factor_pct / 100`` if the opponent has already
berserked (their clock is halved, so they are weaker in practice).
"""
from __future__ import annotations

from typing import Optional

DEFAULT_RULE_BERSERK_RATING_GAP = 200
DEFAULT_RULE_BERSERK_OPP_FACTOR_PCT = 80.0


def opponent_effective_rating(
    opp_rating: Optional[int],
    opponent_berserked: bool,
    opp_factor_pct: float = DEFAULT_RULE_BERSERK_OPP_FACTOR_PCT,
) -> Optional[float]:
    if opp_rating is None:
        return None
    rating = float(opp_rating)
    if opponent_berserked:
        return rating * float(opp_factor_pct) / 100.0
    return rating


def should_rule_berserk(
    self_rating: Optional[int],
    opp_rating: Optional[int],
    opponent_berserked: bool,
    rating_gap: float = DEFAULT_RULE_BERSERK_RATING_GAP,
    opp_factor_pct: float = DEFAULT_RULE_BERSERK_OPP_FACTOR_PCT,
) -> bool:
    """True iff self_rating is strictly more than rating_gap above the
    opponent's effective rating. Missing ratings never qualify."""
    if self_rating is None or opp_rating is None:
        return False
    effective = opponent_effective_rating(opp_rating, opponent_berserked, opp_factor_pct)
    if effective is None:
        return False
    return float(self_rating) > effective + float(rating_gap)
