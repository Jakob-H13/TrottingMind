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
    bet_distribution_pct: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.predicted_prob) or not (0.0 <= self.predicted_prob <= 1.0):
            raise ValueError(
                f"predicted_prob must be finite and in [0, 1], got {self.predicted_prob}"
            )
        if self.bet_distribution_pct is not None and (
            not math.isfinite(self.bet_distribution_pct) or self.bet_distribution_pct < 0.0
        ):
            raise ValueError(
                "bet_distribution_pct must be finite and non-negative, "
                f"got {self.bet_distribution_pct}"
            )

    @property
    def bet_share(self) -> float | None:
        """Public marking share in ``[0, 1]`` derived from ``bet_distribution_pct``."""
        if self.bet_distribution_pct is None:
            return None
        return self.bet_distribution_pct / 100.0

    @property
    def value_ratio(self) -> float | None:
        """Ratio of model probability to public bet share (``> 1`` means overlay)."""
        share = self.bet_share
        if share is None or share <= 0.0:
            return None
        return self.predicted_prob / share


@dataclass(frozen=True)
class LegDistribution:
    """Active horses in one leg, sorted by ``predicted_prob`` descending."""

    race_id: str
    leg_number: int
    candidates: tuple[HorseCandidate, ...]

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError(f"Leg {self.leg_number} ({self.race_id}) has no active candidates")
        seen: set[int] = set()
        for c in self.candidates:
            if c.start_number in seen:
                raise ValueError(
                    f"Leg {self.leg_number} ({self.race_id}) has duplicate "
                    f"start_number {c.start_number}"
                )
            seen.add(c.start_number)
        if self.prob_sum > 1.0 + 1e-5:
            raise ValueError(
                f"Leg {self.leg_number} ({self.race_id}) probabilities sum to "
                f"{self.prob_sum:.6f}, exceeding 1.0"
            )

    @property
    def prob_sum(self) -> float:
        """Sum of predicted win probabilities across active candidates in this leg."""
        return sum(c.predicted_prob for c in self.candidates)

    def is_calibrated(self, *, tolerance: float = 0.05) -> bool:
        """Return whether candidate probabilities sum to approximately 1.0."""
        return abs(self.prob_sum - 1.0) <= tolerance

    def normalized(self) -> LegDistribution:
        """Return a copy whose candidate probabilities sum to 1.0."""
        total = self.prob_sum
        if total <= 0.0:
            uniform = 1.0 / len(self.candidates)
            scaled = tuple(
                HorseCandidate(
                    start_number=c.start_number,
                    predicted_prob=uniform,
                    horse_name=c.horse_name,
                    bet_distribution_pct=c.bet_distribution_pct,
                )
                for c in self.candidates
            )
        else:
            scaled = tuple(
                HorseCandidate(
                    start_number=c.start_number,
                    predicted_prob=min(1.0, c.predicted_prob / total),
                    horse_name=c.horse_name,
                    bet_distribution_pct=c.bet_distribution_pct,
                )
                for c in self.candidates
            )
        return LegDistribution(
            race_id=self.race_id,
            leg_number=self.leg_number,
            candidates=scaled,
        )

    def cumulative_prob(self, count: int) -> float:
        """Probability that the leg winner is among the top ``count`` horses."""
        if count < 1 or count > len(self.candidates):
            raise ValueError(f"count must be in [1, {len(self.candidates)}], got {count}")
        return min(1.0, sum(c.predicted_prob for c in self.candidates[:count]))

    def pick_reserves(
        self,
        selected: tuple[HorseCandidate, ...],
        num_reserves: int = 2,
    ) -> tuple[HorseCandidate, ...]:
        """Return up to ``num_reserves`` highest-ranked unselected horses as reserves."""
        if num_reserves <= 0:
            return ()
        selected_nums = {c.start_number for c in selected}
        remaining = [c for c in self.candidates if c.start_number not in selected_nums]
        remaining.sort(key=lambda c: (-c.predicted_prob, c.start_number))
        return tuple(remaining[:num_reserves])


@dataclass(frozen=True)
class LegSelection:
    """Selected horses for one leg in a constructed betting system."""

    race_id: str
    leg_number: int
    selected: tuple[HorseCandidate, ...]
    reserves: tuple[HorseCandidate, ...] = ()

    @property
    def num_selected(self) -> int:
        return len(self.selected)

    @property
    def start_numbers(self) -> tuple[int, ...]:
        return tuple(c.start_number for c in self.selected)

    @property
    def reserve_numbers(self) -> tuple[int, ...]:
        return tuple(c.start_number for c in self.reserves)

    @property
    def leg_hit_prob(self) -> float:
        return min(1.0, sum(c.predicted_prob for c in self.selected))

    @property
    def leg_bet_share(self) -> float | None:
        """Sum of public bet shares for selected horses, or ``None`` if unavailable."""
        shares = [c.bet_share for c in self.selected]
        if any(s is None for s in shares):
            return None
        return sum(s for s in shares if s is not None)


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

    @property
    def expected_value_index(self) -> float | None:
        """Ratio of system hit probability to public bet share (``> 1`` indicates overlay)."""
        ratio = 1.0
        for leg in self.legs:
            share = leg.leg_bet_share
            if share is None or share <= 0.0:
                return None
            ratio *= leg.leg_hit_prob / share
        return ratio

    def tier_hit_probabilities(self) -> dict[int, float]:
        """Return exact probability of hitting each payout tier (Poisson-binomial DP)."""
        num_legs = len(self.legs)
        dp = [0.0] * (num_legs + 1)
        dp[0] = 1.0
        for leg in self.legs:
            p = leg.leg_hit_prob
            q = 1.0 - p
            for k in range(num_legs, 0, -1):
                dp[k] = dp[k] * q + dp[k - 1] * p
            dp[0] *= q
        return {
            tier: dp[tier] if 0 <= tier <= num_legs else 0.0
            for tier in self.game_config.payout_tiers
        }

    def expected_tier_rows(self) -> dict[int, float]:
        """Return expected number of winning rows in each payout tier."""
        num_legs = len(self.legs)
        # Generating polynomial over legs: in leg i, a row hits with prob p_i (1 winning
        # choice) and misses with prob (1 - p_i) plus (n_i - 1) losing choices when the
        # leg hits -> total expected row-hit polynomial is prod((n_i - p_i) + p_i * x).
        poly = [0.0] * (num_legs + 1)
        poly[0] = 1.0
        for leg in self.legs:
            p = leg.leg_hit_prob
            miss_rows = leg.num_selected - p
            for k in range(num_legs, 0, -1):
                poly[k] = poly[k] * miss_rows + poly[k - 1] * p
            poly[0] *= miss_rows
        return {
            tier: poly[tier] if 0 <= tier <= num_legs else 0.0
            for tier in self.game_config.payout_tiers
        }


@dataclass(frozen=True)
class MultiCouponSystem:
    """Several rectangular coupons that never share a row, played together.

    Splitting the stake over disjoint coupons lets the system follow the most
    probable rows instead of paying for every combination of the selected horses.
    """

    game_config: GameTypeConfig
    coupons: tuple[BettingSystem, ...]
    game_id: str | None = None

    def __post_init__(self) -> None:
        if not self.coupons:
            raise ValueError("A multi-coupon system needs at least one coupon")

    @property
    def num_rows(self) -> int:
        return sum(coupon.num_rows for coupon in self.coupons)

    @property
    def stake_sek(self) -> float:
        return self.game_config.stake_for_rows(self.num_rows)

    @property
    def expected_hit_prob(self) -> float:
        """Probability of all legs right; coupons are disjoint, so their chances add up."""
        return min(1.0, sum(coupon.expected_hit_prob for coupon in self.coupons))

    @property
    def num_bankers(self) -> int:
        """Legs where every coupon plays the same single horse."""
        num_legs = len(self.coupons[0].legs)
        return sum(
            1
            for leg_idx in range(num_legs)
            if len({coupon.legs[leg_idx].start_numbers for coupon in self.coupons}) == 1
            and self.coupons[0].legs[leg_idx].num_selected == 1
        )

    @property
    def expected_value_index(self) -> float | None:
        """Ratio of total hit probability to total public bet share across disjoint coupons."""
        total_prob = 0.0
        total_share = 0.0
        for coupon in self.coupons:
            share = 1.0
            for leg in coupon.legs:
                leg_share = leg.leg_bet_share
                if leg_share is None:
                    return None
                share *= leg_share
            total_prob += coupon.expected_hit_prob
            total_share += share
        if total_share <= 0.0:
            return None
        return total_prob / total_share

    def expected_tier_rows(self) -> dict[int, float]:
        """Return expected number of winning rows per payout tier across all coupons."""
        totals = {tier: 0.0 for tier in self.game_config.payout_tiers}
        for coupon in self.coupons:
            for tier, exp_rows in coupon.expected_tier_rows().items():
                totals[tier] += exp_rows
        return totals


def attach_race_order_metadata(
    starts: pl.DataFrame,
    races: pl.DataFrame | None,
) -> pl.DataFrame:
    """Attach ``leg_number``, ``scheduled_start_time``, and ``race_number`` from ``races``.

    Preserves existing non-null ``leg_number`` values on ``starts`` while filling
    nulls from ``races`` when available, so downstream ``legs_from_predictions``
    can order multi-track games (e.g. V86) even on legacy data missing ``leg_number``.
    """
    if (
        races is None
        or races.height == 0
        or starts.height == 0
        or "race_id" not in starts.columns
        or "race_id" not in races.columns
    ):
        return starts

    has_starts_leg = "leg_number" in starts.columns
    has_races_leg = "leg_number" in races.columns

    join_cols: list[str] = [
        col
        for col in ("scheduled_start_time", "race_number")
        if col in races.columns and col not in starts.columns
    ]
    if has_races_leg and not has_starts_leg:
        join_cols.append("leg_number")

    select_cols = ["race_id", *join_cols]
    coalesce_leg = has_races_leg and has_starts_leg
    if coalesce_leg:
        select_cols.append("leg_number")

    if len(select_cols) == 1:
        return starts

    meta = races.select(select_cols).unique(subset=["race_id"], keep="first")
    if coalesce_leg:
        meta = meta.rename({"leg_number": "_race_leg_number"})

    enriched = starts.join(meta, on="race_id", how="left")
    if coalesce_leg:
        enriched = enriched.with_columns(
            pl.coalesce([pl.col("leg_number"), pl.col("_race_leg_number")]).alias("leg_number")
        ).drop("_race_leg_number")
    return enriched


def legs_from_predictions(
    predictions: pl.DataFrame,
    *,
    normalize_probs: bool = False,
) -> list[LegDistribution]:
    """Build ordered ``LegDistribution`` objects from a predictions DataFrame for one game.

    Expects columns ``race_id``, ``start_number``, ``predicted_prob``, and optionally
    ``leg_number``, ``scheduled_start_time``, ``race_number``, ``scratched``,
    ``horse_name``, and ``bet_distribution_pct``. Races are ordered by ``leg_number``
    when available, falling back to ``scheduled_start_time``, ``race_number``, or a
    numeric-aware ``race_id`` key so e.g. race 10 never sorts before race 5.
    """
    active = predictions
    if "scratched" in active.columns:
        active = active.filter(~pl.col("scratched").fill_null(False))
    active = active.filter(pl.col("predicted_prob").is_not_null())

    has_horse_name = "horse_name" in active.columns
    has_bet_dist = "bet_distribution_pct" in active.columns
    ordered_race_ids = _order_race_ids(active)
    legs: list[LegDistribution] = []

    for leg_idx, (race_id, stored_leg_num) in enumerate(ordered_race_ids, start=1):
        leg_df = active.filter(pl.col("race_id") == race_id).sort(
            by=["predicted_prob", "start_number"],
            descending=[True, False],
        )
        raw_rows = list(leg_df.iter_rows(named=True))
        if not raw_rows:
            continue

        raw_probs = [max(0.0, float(row["predicted_prob"])) for row in raw_rows]
        prob_total = sum(raw_probs)
        if normalize_probs or prob_total > 1.0 + 1e-5:
            if prob_total > 0.0:
                probs = [min(1.0, p / prob_total) for p in raw_probs]
            else:
                uniform = 1.0 / len(raw_probs)
                probs = [uniform for _ in raw_probs]
        else:
            probs = [min(1.0, p) for p in raw_probs]

        candidates = tuple(
            HorseCandidate(
                start_number=int(row["start_number"]),
                predicted_prob=prob,
                horse_name=str(row["horse_name"])
                if has_horse_name and row["horse_name"] is not None
                else None,
                bet_distribution_pct=_optional_non_negative_float(row.get("bet_distribution_pct"))
                if has_bet_dist
                else None,
            )
            for row, prob in zip(raw_rows, probs, strict=True)
        )
        legs.append(
            LegDistribution(
                race_id=str(race_id),
                leg_number=stored_leg_num if stored_leg_num is not None else leg_idx,
                candidates=candidates,
            )
        )
    return legs


def _optional_non_negative_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        if math.isfinite(f) and f >= 0.0:
            return f
    return None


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
