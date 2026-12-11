"""Domain data structures for multi-race betting systems."""

from __future__ import annotations

import math
from dataclasses import dataclass

import polars as pl

from src.systems.config import GameTypeConfig


@dataclass(frozen=True)
class HorseCandidate:
    """A single active horse in a leg with its predicted win probability."""

    start_number: int
    predicted_prob: float
    horse_name: str | None = None


@dataclass(frozen=True)
class LegDistribution:
    """Active horses in one leg, sorted by ``predicted_prob`` descending."""

    race_id: str
    leg_number: int
    candidates: tuple[HorseCandidate, ...]

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError(f"Leg {self.leg_number} ({self.race_id}) has no active candidates")

    def cumulative_prob(self, count: int) -> float:
        """Probability that the leg winner is among the top ``count`` horses."""
        if count < 1 or count > len(self.candidates):
            raise ValueError(f"count must be in [1, {len(self.candidates)}], got {count}")
        return min(1.0, sum(c.predicted_prob for c in self.candidates[:count]))


@dataclass(frozen=True)
class LegSelection:
    """Selected horses for one leg in a constructed betting system."""

    race_id: str
    leg_number: int
    selected: tuple[HorseCandidate, ...]

    @property
    def num_selected(self) -> int:
        return len(self.selected)

    @property
    def start_numbers(self) -> tuple[int, ...]:
        return tuple(c.start_number for c in self.selected)

    @property
    def leg_hit_prob(self) -> float:
        return min(1.0, sum(c.predicted_prob for c in self.selected))


@dataclass(frozen=True)
class BettingSystem:
    """A multi-race rectangular betting system (ram-system)."""

    game_config: GameTypeConfig
    legs: tuple[LegSelection, ...]
    game_id: str | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        """Number of selected horses per leg, e.g. ``(1, 3, 2, 1, 4, 2, 1)``."""
        return tuple(leg.num_selected for leg in self.legs)

    @property
    def num_rows(self) -> int:
        """Total combinations (rader) in the system."""
        return math.prod(self.shape)

    @property
    def stake_sek(self) -> float:
        """Total stake (insats) in SEK."""
        return self.game_config.stake_for_rows(self.num_rows)

    @property
    def expected_hit_prob(self) -> float:
        """Expected probability of getting all legs right (alla rätt)."""
        return math.prod(leg.leg_hit_prob for leg in self.legs)

    @property
    def num_bankers(self) -> int:
        """Count of single-horse legs (spikar)."""
        return sum(1 for leg in self.legs if leg.num_selected == 1)


def legs_from_predictions(predictions: pl.DataFrame) -> list[LegDistribution]:
    """Build ordered ``LegDistribution`` objects from a predictions DataFrame for one game.

    Expects columns ``race_id``, ``start_number``, ``predicted_prob``, and optionally
    ``leg_number``, ``scheduled_start_time``, ``race_number``, ``scratched``, and
    ``horse_name``. Races are ordered by ``leg_number`` when available, falling back to
    ``scheduled_start_time``, ``race_number``, or a numeric-aware ``race_id`` key so
    e.g. race 10 never sorts before race 5.
    """
    active = predictions
    if "scratched" in active.columns:
        active = active.filter(~pl.col("scratched").fill_null(False))
    active = active.filter(pl.col("predicted_prob").is_not_null())

    has_horse_name = "horse_name" in active.columns
    ordered_race_ids = _order_race_ids(active)
    legs: list[LegDistribution] = []

    for leg_idx, (race_id, stored_leg_num) in enumerate(ordered_race_ids, start=1):
        leg_df = active.filter(pl.col("race_id") == race_id).sort(
            by=["predicted_prob", "start_number"],
            descending=[True, False],
        )
        candidates = tuple(
            HorseCandidate(
                start_number=int(row["start_number"]),
                predicted_prob=float(row["predicted_prob"]),
                horse_name=str(row["horse_name"])
                if has_horse_name and row["horse_name"] is not None
                else None,
            )
            for row in leg_df.iter_rows(named=True)
        )
        if candidates:
            legs.append(
                LegDistribution(
                    race_id=str(race_id),
                    leg_number=stored_leg_num if stored_leg_num is not None else leg_idx,
                    candidates=candidates,
                )
            )
    return legs


def _order_race_ids(df: pl.DataFrame) -> list[tuple[str, int | None]]:
    """Return ``(race_id, leg_number)`` pairs in true game leg order."""
    meta_cols = ["race_id"]
    for col in ("leg_number", "scheduled_start_time", "race_number"):
        if col in df.columns:
            meta_cols.append(col)

    race_meta = df.select(meta_cols).unique(subset=["race_id"], keep="first")

    def sort_key(row: dict[str, object]) -> tuple[int, int, int, str, int, int, str, int, str]:
        race_id = str(row["race_id"])
        leg_num = row.get("leg_number")
        sched = row.get("scheduled_start_time")
        race_num = row.get("race_number")
        prefix, parsed_num = _parse_race_id_numeric_key(race_id)
        return (
            0 if isinstance(leg_num, int) else 1,
            leg_num if isinstance(leg_num, int) else 0,
            0 if isinstance(sched, str) and sched else 1,
            sched if isinstance(sched, str) else "",
            0 if isinstance(race_num, int) else 1,
            race_num if isinstance(race_num, int) else 0,
            prefix,
            parsed_num,
            race_id,
        )

    rows = sorted(race_meta.iter_rows(named=True), key=sort_key)
    result: list[tuple[str, int | None]] = []
    for row in rows:
        leg_num = row.get("leg_number")
        result.append((str(row["race_id"]), leg_num if isinstance(leg_num, int) else None))
    return result


def _parse_race_id_numeric_key(race_id: str) -> tuple[str, int]:
    """Split trailing numeric race number from ATG race IDs like ``2026-11-28_5_10``."""
    prefix, sep, tail = race_id.rpartition("_")
    if sep and tail.isdigit():
        return prefix, int(tail)
    return race_id, 0
