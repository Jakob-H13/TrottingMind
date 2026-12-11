"""Constraints, horse locks/exclusions, and objective weighting for system builders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from src.systems.config import GameTypeConfig
from src.systems.types import HorseCandidate, LegDistribution

ObjectiveMode = Literal["hit_prob", "ev", "tiered"]
OBJECTIVE_MODES: tuple[ObjectiveMode, ...] = ("hit_prob", "ev", "tiered")

DEFAULT_EV_WEIGHT = 0.5
_MIN_BET_SHARE = 0.005


@dataclass(frozen=True)
class SystemConstraints:
    """User- and domain-level constraints for multi-race system construction.

    ``locked_horses`` and ``excluded_horses`` map ``leg_number`` (1-based) to tuples
    of ``start_number`` values.
    """

    min_per_leg: int = 1
    max_per_leg: int | None = None
    min_bankers: int = 0
    max_bankers: int | None = None
    locked_horses: Mapping[int, tuple[int, ...]] = field(default_factory=dict)
    excluded_horses: Mapping[int, tuple[int, ...]] = field(default_factory=dict)
    num_reserves: int = 2

    def __post_init__(self) -> None:
        if self.min_per_leg < 1:
            raise ValueError("min_per_leg must be >= 1")
        if self.max_per_leg is not None and self.max_per_leg < self.min_per_leg:
            raise ValueError("max_per_leg must be >= min_per_leg")
        if self.min_bankers < 0:
            raise ValueError("min_bankers must be >= 0")
        if self.max_bankers is not None and self.max_bankers < self.min_bankers:
            raise ValueError("max_bankers must be >= min_bankers")
        if self.num_reserves < 0:
            raise ValueError("num_reserves must be >= 0")

        for leg_num, locked in self.locked_horses.items():
            excluded = set(self.excluded_horses.get(leg_num, ()))
            overlap = set(locked) & excluded
            if overlap:
                raise ValueError(
                    f"Leg {leg_num} has horses both locked and excluded: {sorted(overlap)}"
                )


@dataclass(frozen=True)
class PreparedLeg:
    """A leg preprocessed with exclusions, locks, bounds, and objective weights."""

    leg: LegDistribution
    min_count: int
    max_count: int
    num_locked: int
    weights: tuple[float, ...]

    def cumulative_weight(self, count: int) -> float:
        """Sum of objective weights for the top ``count`` ordered candidates."""
        if count < 1 or count > len(self.weights):
            raise ValueError(f"count must be in [1, {len(self.weights)}], got {count}")
        return sum(self.weights[:count])


def candidate_weight(
    candidate: HorseCandidate,
    *,
    objective: ObjectiveMode = "hit_prob",
    ev_weight: float = DEFAULT_EV_WEIGHT,
) -> float:
    """Return the per-horse factorizable objective weight.

    For ``objective="ev"``, scales probability by ``(p / max(bet_share, eps)) ** ev_weight``.
    When ``bet_distribution_pct`` is unavailable, the overlay factor defaults to 1.0 so
    weighting gracefully falls back to ``predicted_prob``.
    """
    if ev_weight < 0.0:
        raise ValueError("ev_weight must be >= 0")
    if objective != "ev" or ev_weight == 0.0:
        return candidate.predicted_prob
    share = candidate.bet_share
    if share is None:
        return candidate.predicted_prob
    denom = max(share, _MIN_BET_SHARE)
    overlay = candidate.predicted_prob / denom
    return candidate.predicted_prob * (overlay**ev_weight)


def default_tier_weights(game_config: GameTypeConfig) -> dict[int, float]:
    """Return default relative weights across a game's payout tiers."""
    sorted_tiers = sorted(game_config.payout_tiers, reverse=True)
    # Full hit dominates; lower tiers act as tie-breakers and reward broader coverage.
    decay = (1.0, 0.15, 0.03, 0.01)
    weights: dict[int, float] = {}
    for idx, tier in enumerate(sorted_tiers):
        weights[tier] = (
            decay[idx] if idx < len(decay) else decay[-1] / (3 ** (idx - len(decay) + 1))
        )
    return weights


def prepare_legs(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    constraints: SystemConstraints,
    objective: ObjectiveMode = "hit_prob",
    ev_weight: float = DEFAULT_EV_WEIGHT,
) -> list[PreparedLeg]:
    """Validate and prepare legs by applying exclusions, locks, bounds, and weights."""
    if len(legs) != game_config.num_legs:
        raise ValueError(
            f"Game type {game_config.name} requires {game_config.num_legs} legs, got {len(legs)}"
        )
    if constraints.min_bankers > game_config.num_legs:
        raise ValueError(
            f"min_bankers ({constraints.min_bankers}) exceeds number of legs "
            f"({game_config.num_legs})"
        )

    prepared: list[PreparedLeg] = []
    for leg in legs:
        excluded = set(constraints.excluded_horses.get(leg.leg_number, ()))
        locked_order = constraints.locked_horses.get(leg.leg_number, ())
        locked_set = set(locked_order)

        available = [c for c in leg.candidates if c.start_number not in excluded]
        if not available:
            raise ValueError(
                f"Leg {leg.leg_number} ({leg.race_id}) has no candidates left after exclusions"
            )

        available_nums = {c.start_number for c in available}
        missing_locked = [n for n in locked_order if n not in available_nums]
        if missing_locked:
            raise ValueError(
                f"Leg {leg.leg_number} ({leg.race_id}) locked horse(s) not found among "
                f"active candidates: {missing_locked}"
            )

        locked_candidates = sorted(
            (c for c in available if c.start_number in locked_set),
            key=lambda c: (
                -candidate_weight(c, objective=objective, ev_weight=ev_weight),
                -c.predicted_prob,
                c.start_number,
            ),
        )
        free_candidates = sorted(
            (c for c in available if c.start_number not in locked_set),
            key=lambda c: (
                -candidate_weight(c, objective=objective, ev_weight=ev_weight),
                -c.predicted_prob,
                c.start_number,
            ),
        )
        ordered = tuple([*locked_candidates, *free_candidates])
        ordered_leg = LegDistribution(
            race_id=leg.race_id,
            leg_number=leg.leg_number,
            candidates=ordered,
        )

        upper = (
            min(len(ordered), constraints.max_per_leg)
            if constraints.max_per_leg is not None
            else len(ordered)
        )
        if len(locked_candidates) > upper:
            raise ValueError(
                f"Leg {leg.leg_number} ({leg.race_id}) has {len(locked_candidates)} locked "
                f"horses, exceeding max_per_leg ({upper})"
            )
        lower = min(max(constraints.min_per_leg, len(locked_candidates)), upper)
        weights = tuple(
            candidate_weight(c, objective=objective, ev_weight=ev_weight) for c in ordered
        )
        prepared.append(
            PreparedLeg(
                leg=ordered_leg,
                min_count=lower,
                max_count=upper,
                num_locked=len(locked_candidates),
                weights=weights,
            )
        )

    # Verify banker count feasibility across all legs.
    possible_bankers = sum(1 for p in prepared if p.min_count <= 1 <= p.max_count)
    forced_bankers = sum(1 for p in prepared if p.max_count == 1)
    if possible_bankers < constraints.min_bankers:
        raise ValueError(
            f"Cannot satisfy min_bankers={constraints.min_bankers}: only {possible_bankers} "
            f"leg(s) can be played as a single horse."
        )
    if constraints.max_bankers is not None and forced_bankers > constraints.max_bankers:
        raise ValueError(
            f"Cannot satisfy max_bankers={constraints.max_bankers}: {forced_bankers} "
            f"leg(s) are forced to a single horse."
        )

    return prepared
