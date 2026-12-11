"""Single entry point for constructing a betting system with a chosen strategy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from src.systems.config import GameTypeConfig
from src.systems.multi_coupon import optimize_system_multi_coupon
from src.systems.optimizer import optimize_system_exact, optimize_system_greedy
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
    game_id: str | None = None,
) -> BettingSystem | MultiCouponSystem:
    """Construct the system maximizing ``P(alla rätt)`` within ``max_stake_sek``.

    ``multi_coupon`` splits the stake over up to ``max_coupons`` disjoint coupons;
    ``exact`` and ``greedy`` build one rectangular coupon and honour ``min_per_leg``.
    """
    if strategy == "multi_coupon":
        return optimize_system_multi_coupon(
            legs,
            game_config,
            max_stake_sek=max_stake_sek,
            max_coupons=max_coupons,
            max_per_leg=max_per_leg,
            game_id=game_id,
        )
    if strategy == "exact":
        return optimize_system_exact(
            legs,
            game_config,
            max_stake_sek=max_stake_sek,
            min_per_leg=min_per_leg,
            max_per_leg=max_per_leg,
            game_id=game_id,
        )
    if strategy == "greedy":
        return optimize_system_greedy(
            legs,
            game_config,
            max_stake_sek=max_stake_sek,
            min_per_leg=min_per_leg,
            max_per_leg=max_per_leg,
            game_id=game_id,
        )
    raise ValueError(f"Unsupported strategy: {strategy}")
