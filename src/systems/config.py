"""Configurable game-type (spelform) definitions for multi-race betting systems."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GameTypeConfig:
    """Rules and pricing for a multi-race trotting pool game."""

    name: str
    num_legs: int
    row_price_sek: float
    payout_tiers: tuple[int, ...]

    def max_rows_for_budget(self, max_stake_sek: float) -> int:
        """Return the maximum integer number of rows affordable within ``max_stake_sek``."""
        if not math.isfinite(max_stake_sek) or max_stake_sek <= 0:
            raise ValueError("max_stake_sek must be a finite positive number")
        if not math.isfinite(self.row_price_sek) or self.row_price_sek <= 0:
            raise ValueError("row_price_sek must be a finite positive number")
        # Add tiny epsilon to avoid floating-point truncation (e.g. 100.0 / 0.50).
        return int((max_stake_sek + 1e-9) // self.row_price_sek)

    def stake_for_rows(self, num_rows: int) -> float:
        """Return total stake in SEK for ``num_rows`` combinations."""
        if num_rows < 0:
            raise ValueError("num_rows must be non-negative")
        return round(num_rows * self.row_price_sek, 2)


GAME_TYPE_CONFIGS: dict[str, GameTypeConfig] = {
    "V75": GameTypeConfig(name="V75", num_legs=7, row_price_sek=0.50, payout_tiers=(7, 6, 5)),
    "V85": GameTypeConfig(name="V85", num_legs=8, row_price_sek=0.50, payout_tiers=(8, 7, 6, 5)),
    "V86": GameTypeConfig(name="V86", num_legs=8, row_price_sek=0.25, payout_tiers=(8, 7, 6)),
    "V64": GameTypeConfig(name="V64", num_legs=6, row_price_sek=1.00, payout_tiers=(6, 5, 4)),
    "V65": GameTypeConfig(name="V65", num_legs=6, row_price_sek=1.00, payout_tiers=(6, 5)),
    "GS75": GameTypeConfig(name="GS75", num_legs=7, row_price_sek=1.00, payout_tiers=(7, 6, 5)),
    "V5": GameTypeConfig(name="V5", num_legs=5, row_price_sek=1.00, payout_tiers=(5,)),
    "V4": GameTypeConfig(name="V4", num_legs=4, row_price_sek=2.00, payout_tiers=(4,)),
}


def get_game_type_config(game_type: str) -> GameTypeConfig:
    """Look up a built-in ``GameTypeConfig`` by name (case-insensitive)."""
    key = game_type.strip().upper()
    if key not in GAME_TYPE_CONFIGS:
        supported = ", ".join(sorted(GAME_TYPE_CONFIGS))
        raise ValueError(f"Unknown game type '{game_type}'. Supported: {supported}")
    return GAME_TYPE_CONFIGS[key]
