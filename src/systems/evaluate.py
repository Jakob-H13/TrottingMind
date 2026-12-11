"""Evaluation and backtesting for multi-race betting system builders."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from src.systems.builder import DEFAULT_MAX_COUPONS, OptimizationStrategy, build_system
from src.systems.config import GameTypeConfig
from src.systems.types import BettingSystem, MultiCouponSystem, legs_from_predictions


@dataclass(frozen=True)
class GameSystemOutcome:
    """Realized result of one betting system on a historical multi-race game."""

    game_id: str
    num_legs: int
    legs_correct: int
    is_full_hit: bool
    num_rows: int
    stake_sek: float
    expected_hit_prob: float
    num_bankers: int
    num_coupons: int = 1


@dataclass(frozen=True)
class SystemBacktestMetrics:
    """Aggregated evaluation metrics for a system builder across historical games."""

    game_type: str
    strategy: OptimizationStrategy
    max_stake_sek: float
    num_games: int
    full_ticket_hits: int
    full_ticket_hit_rate: float
    avg_expected_hit_prob: float
    avg_legs_correct: float
    avg_rows: float
    avg_stake_sek: float
    total_stake_sek: float
    hit_rate_per_100_sek: float
    outcomes: tuple[GameSystemOutcome, ...]
    tier_hits: dict[int, int]
    avg_coupons: float = 1.0


def evaluate_system_on_game(
    system: BettingSystem | MultiCouponSystem,
    winners_by_race_id: dict[str, set[int]],
) -> GameSystemOutcome:
    """Check how many legs (and whether all legs) were hit by ``system``.

    For a multi-coupon system the best single coupon counts, since payouts are
    decided per row.
    """
    coupons = system.coupons if isinstance(system, MultiCouponSystem) else (system,)
    legs_correct = max(
        sum(
            1
            for leg in coupon.legs
            if any(num in winners_by_race_id.get(leg.race_id, set()) for num in leg.start_numbers)
        )
        for coupon in coupons
    )

    num_legs = len(coupons[0].legs)
    return GameSystemOutcome(
        game_id=system.game_id or "",
        num_legs=num_legs,
        legs_correct=legs_correct,
        is_full_hit=(legs_correct == num_legs),
        num_rows=system.num_rows,
        stake_sek=system.stake_sek,
        expected_hit_prob=system.expected_hit_prob,
        num_bankers=system.num_bankers,
        num_coupons=len(coupons),
    )


def backtest_system_builder(
    predictions: pl.DataFrame,
    game_config: GameTypeConfig,
    *,
    max_stake_sek: float,
    strategy: OptimizationStrategy = "exact",
    min_per_leg: int = 1,
    max_per_leg: int | None = None,
    max_coupons: int = DEFAULT_MAX_COUPONS,
) -> SystemBacktestMetrics:
    """Construct and evaluate betting systems across all complete historical games.

    Filters ``predictions`` to rows matching ``game_config.name`` (via ``game_type``)
    and only evaluates games with all ``game_config.num_legs`` races present and a
    recorded winner in every leg.
    """
    if "game_id" not in predictions.columns or "game_type" not in predictions.columns:
        raise ValueError("predictions must contain 'game_id' and 'game_type' columns")

    pool_preds = predictions.filter(
        (pl.col("game_type") == game_config.name) & pl.col("game_id").is_not_null()
    )
    game_ids = sorted(pool_preds["game_id"].unique().to_list())

    outcomes: list[GameSystemOutcome] = []
    for game_id in game_ids:
        game_df = pool_preds.filter(pl.col("game_id") == game_id)
        legs = legs_from_predictions(game_df)
        if len(legs) != game_config.num_legs:
            continue

        winners_by_race = extract_winners_by_race(game_df)
        if any(not winners_by_race.get(leg.race_id) for leg in legs):
            continue

        system = build_system(
            legs,
            game_config,
            max_stake_sek=max_stake_sek,
            strategy=strategy,
            max_coupons=max_coupons,
            min_per_leg=min_per_leg,
            max_per_leg=max_per_leg,
            game_id=str(game_id),
        )

        outcomes.append(evaluate_system_on_game(system, winners_by_race))

    num_games = len(outcomes)
    empty_tiers = {tier: 0 for tier in game_config.payout_tiers}
    if num_games == 0:
        return SystemBacktestMetrics(
            game_type=game_config.name,
            strategy=strategy,
            max_stake_sek=max_stake_sek,
            num_games=0,
            full_ticket_hits=0,
            full_ticket_hit_rate=float("nan"),
            avg_expected_hit_prob=float("nan"),
            avg_legs_correct=float("nan"),
            avg_rows=float("nan"),
            avg_stake_sek=float("nan"),
            total_stake_sek=0.0,
            hit_rate_per_100_sek=float("nan"),
            outcomes=(),
            tier_hits=empty_tiers,
        )

    full_hits = sum(1 for o in outcomes if o.is_full_hit)
    tier_hits = {
        tier: sum(1 for o in outcomes if o.legs_correct == tier)
        for tier in game_config.payout_tiers
    }
    total_stake = round(sum(o.stake_sek for o in outcomes), 2)
    avg_stake = total_stake / num_games
    hit_rate = full_hits / num_games

    return SystemBacktestMetrics(
        game_type=game_config.name,
        strategy=strategy,
        max_stake_sek=max_stake_sek,
        num_games=num_games,
        full_ticket_hits=full_hits,
        full_ticket_hit_rate=hit_rate,
        avg_expected_hit_prob=sum(o.expected_hit_prob for o in outcomes) / num_games,
        avg_legs_correct=sum(o.legs_correct for o in outcomes) / num_games,
        avg_rows=sum(o.num_rows for o in outcomes) / num_games,
        avg_stake_sek=avg_stake,
        total_stake_sek=total_stake,
        hit_rate_per_100_sek=(hit_rate / avg_stake) * 100.0 if avg_stake > 0 else float("nan"),
        outcomes=tuple(outcomes),
        tier_hits=tier_hits,
        avg_coupons=sum(o.num_coupons for o in outcomes) / num_games,
    )


def extract_winners_by_race(game_df: pl.DataFrame) -> dict[str, set[int]]:
    """Return mapping of ``race_id -> winning start_number(s)`` for active winners."""
    if "is_winner" not in game_df.columns:
        return {}
    winners = game_df.filter(
        ~pl.col("scratched").fill_null(False) & pl.col("is_winner").fill_null(False)
    )
    result: dict[str, set[int]] = {}
    for row in winners.select(["race_id", "start_number"]).iter_rows(named=True):
        result.setdefault(str(row["race_id"]), set()).add(int(row["start_number"]))
    return result
