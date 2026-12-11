"""Single entry point for constructing a betting system with a chosen strategy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from src.systems.config import GameTypeConfig
from src.systems.constraints import (
    DEFAULT_EV_WEIGHT,
    ObjectiveMode,
    SystemConstraints,
)
from src.systems.multi_coupon import optimize_system_multi_coupon
from src.systems.optimizer import (
    optimize_system_exact,
    optimize_system_for_target_prob,
    optimize_system_greedy,
)
from src.systems.types import BettingSystem, LegDistribution, MultiCouponSystem

OptimizationStrategy = Literal["exact", "greedy", "multi_coupon"]
OPTIMIZATION_STRATEGIES: tuple[OptimizationStrategy, ...] = ("multi_coupon", "exact", "greedy")
DEFAULT_MAX_COUPONS = 10


def build_system(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    max_stake_sek: float,
    strategy: OptimizationStrategy = "exact",
    max_coupons: int = DEFAULT_MAX_COUPONS,
    min_per_leg: int = 1,
    max_per_leg: int | None = None,
    constraints: SystemConstraints | None = None,
    objective: ObjectiveMode = "hit_prob",
    ev_weight: float = DEFAULT_EV_WEIGHT,
    tier_weights: Mapping[int, float] | None = None,
    target_hit_prob: float | None = None,
    game_id: str | None = None,
) -> BettingSystem | MultiCouponSystem:
    """Construct a betting system within ``max_stake_sek`` using the chosen strategy.

    ``multi_coupon`` splits the stake over up to ``max_coupons`` disjoint coupons;
    ``exact`` and ``greedy`` build one rectangular coupon. When ``target_hit_prob`` is
    provided, minimizes stake to reach that probability (capped at ``max_stake_sek``).
    """
    if target_hit_prob is not None:
        return optimize_system_for_target_prob(
            legs,
            game_config,
            target_hit_prob=target_hit_prob,
            max_stake_sek=max_stake_sek,
            min_per_leg=min_per_leg,
            max_per_leg=max_per_leg,
            constraints=constraints,
            game_id=game_id,
        )
    if strategy == "multi_coupon":
        return optimize_system_multi_coupon(
            legs,
            game_config,
            max_stake_sek=max_stake_sek,
            max_coupons=max_coupons,
            min_per_leg=min_per_leg,
            max_per_leg=max_per_leg,
            constraints=constraints,
            objective=objective,
            ev_weight=ev_weight,
            game_id=game_id,
        )
    if strategy == "exact":
        return optimize_system_exact(
            legs,
            game_config,
            max_stake_sek=max_stake_sek,
            min_per_leg=min_per_leg,
            max_per_leg=max_per_leg,
            constraints=constraints,
            objective=objective,
            ev_weight=ev_weight,
            tier_weights=tier_weights,
            game_id=game_id,
        )
    if strategy == "greedy":
        return optimize_system_greedy(
            legs,
            game_config,
            max_stake_sek=max_stake_sek,
            min_per_leg=min_per_leg,
            max_per_leg=max_per_leg,
            constraints=constraints,
            objective=objective,
            ev_weight=ev_weight,
            game_id=game_id,
        )
    raise ValueError(f"Unsupported strategy: {strategy}")
