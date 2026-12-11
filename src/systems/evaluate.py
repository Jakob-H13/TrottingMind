"""Evaluation and backtesting for multi-race betting system builders."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import polars as pl

from src.systems.builder import DEFAULT_MAX_COUPONS, OptimizationStrategy, build_system
from src.systems.config import GameTypeConfig
from src.systems.constraints import DEFAULT_EV_WEIGHT, ObjectiveMode, SystemConstraints
from src.systems.types import BettingSystem, LegSelection, MultiCouponSystem, legs_from_predictions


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
    tier_row_hits: dict[int, int] = field(default_factory=dict)
    payout_sek: float | None = None
    net_profit_sek: float | None = None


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
    total_tier_row_hits: dict[int, int] = field(default_factory=dict)
    total_payout_sek: float | None = None
    net_profit_sek: float | None = None
    roi: float | None = None


def _effective_start_numbers(
    leg: LegSelection,
    scratched_in_race: set[int],
) -> tuple[int, ...]:
    """Replace late-scratched selections with active reserves in reserve priority order."""
    if not scratched_in_race:
        return leg.start_numbers

    active_reserves = [n for n in leg.reserve_numbers if n not in scratched_in_race]
    reserve_idx = 0
    effective: list[int] = []
    for num in leg.start_numbers:
        if num in scratched_in_race:
            if reserve_idx < len(active_reserves):
                effective.append(active_reserves[reserve_idx])
                reserve_idx += 1
            else:
                effective.append(num)
        else:
            effective.append(num)
    return tuple(effective)


def _coupon_tier_row_counts(
    coupon: BettingSystem,
    winners_by_race_id: Mapping[str, set[int]],
    late_scratches: Mapping[str, set[int]] | None,
) -> tuple[int, dict[int, int]]:
    """Compute best legs correct and exact winning row counts per payout tier for one coupon."""
    num_legs = len(coupon.legs)
    poly = [0] * (num_legs + 1)
    poly[0] = 1

    for leg in coupon.legs:
        scratched = late_scratches.get(leg.race_id, set()) if late_scratches else set()
        effective = _effective_start_numbers(leg, scratched)
        winners = winners_by_race_id.get(leg.race_id, set())
        win_slots = sum(1 for num in effective if num in winners)
        lose_slots = len(effective) - win_slots
        for k in range(num_legs, 0, -1):
            poly[k] = poly[k] * lose_slots + poly[k - 1] * win_slots
        poly[0] *= lose_slots

    best_legs = max((k for k, count in enumerate(poly) if count > 0), default=0)
    tier_rows = {
        tier: poly[tier] if 0 <= tier <= num_legs else 0 for tier in coupon.game_config.payout_tiers
    }
    return best_legs, tier_rows


def evaluate_system_on_game(
    system: BettingSystem | MultiCouponSystem,
    winners_by_race_id: Mapping[str, set[int]],
    *,
    payouts_by_tier: Mapping[int, float] | None = None,
    late_scratches: Mapping[str, set[int]] | None = None,
) -> GameSystemOutcome:
    """Evaluate a system against realized race winners, optional payouts, and late scratches.

    Counts exact winning rows in every payout tier across all disjoint coupons, substituting
    reserves when ``late_scratches`` removes a selected horse.
    """
    coupons = system.coupons if isinstance(system, MultiCouponSystem) else (system,)
    best_legs_correct = 0
    total_tier_rows = {tier: 0 for tier in system.game_config.payout_tiers}

    for coupon in coupons:
        coupon_best, coupon_tiers = _coupon_tier_row_counts(
            coupon, winners_by_race_id, late_scratches
        )
        if coupon_best > best_legs_correct:
            best_legs_correct = coupon_best
        for tier, count in coupon_tiers.items():
            total_tier_rows[tier] += count

    payout_sek: float | None = None
    net_profit_sek: float | None = None
    if payouts_by_tier is not None:
        payout_sek = round(
            sum(
                total_tier_rows.get(tier, 0) * float(payouts_by_tier.get(tier, 0.0))
                for tier in system.game_config.payout_tiers
            ),
            2,
        )
        net_profit_sek = round(payout_sek - system.stake_sek, 2)

    num_legs = len(coupons[0].legs)
    return GameSystemOutcome(
        game_id=system.game_id or "",
        num_legs=num_legs,
        legs_correct=best_legs_correct,
        is_full_hit=(best_legs_correct == num_legs),
        num_rows=system.num_rows,
        stake_sek=system.stake_sek,
        expected_hit_prob=system.expected_hit_prob,
        num_bankers=system.num_bankers,
        num_coupons=len(coupons),
        tier_row_hits=total_tier_rows,
        payout_sek=payout_sek,
        net_profit_sek=net_profit_sek,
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
    constraints: SystemConstraints | None = None,
    objective: ObjectiveMode = "hit_prob",
    ev_weight: float = DEFAULT_EV_WEIGHT,
    tier_weights: Mapping[int, float] | None = None,
    payouts_by_game: Mapping[str, Mapping[int, float]] | None = None,
    normalize_probs: bool = False,
) -> SystemBacktestMetrics:
    """Construct and evaluate betting systems across all complete historical games.

    Filters ``predictions`` to rows matching ``game_config.name`` (via ``game_type``)
    and only evaluates games with all ``game_config.num_legs`` races present and a
    recorded winner in every leg. When ``payouts_by_game`` is supplied, computes realized
    payouts, net profit, and ROI across games that have payout records.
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
        legs = legs_from_predictions(game_df, normalize_probs=normalize_probs)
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
            constraints=constraints,
            objective=objective,
            ev_weight=ev_weight,
            tier_weights=tier_weights,
            game_id=str(game_id),
        )

        game_payouts = payouts_by_game.get(str(game_id)) if payouts_by_game is not None else None
        outcomes.append(
            evaluate_system_on_game(system, winners_by_race, payouts_by_tier=game_payouts)
        )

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
            total_tier_row_hits=dict(empty_tiers),
        )

    full_hits = sum(1 for o in outcomes if o.is_full_hit)
    tier_hits = {
        tier: sum(1 for o in outcomes if o.legs_correct == tier)
        for tier in game_config.payout_tiers
    }
    total_tier_row_hits = {
        tier: sum(o.tier_row_hits.get(tier, 0) for o in outcomes)
        for tier in game_config.payout_tiers
    }
    total_stake = round(sum(o.stake_sek for o in outcomes), 2)
    avg_stake = total_stake / num_games
    hit_rate = full_hits / num_games

    payout_outcomes = [o for o in outcomes if o.payout_sek is not None]
    total_payout: float | None = None
    net_profit: float | None = None
    roi: float | None = None
    if payout_outcomes:
        payout_stake = sum(o.stake_sek for o in payout_outcomes)
        total_payout = round(
            sum(o.payout_sek for o in payout_outcomes if o.payout_sek is not None), 2
        )
        net_profit = round(total_payout - payout_stake, 2)
        roi = net_profit / payout_stake if payout_stake > 0 else None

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
        total_tier_row_hits=total_tier_row_hits,
        total_payout_sek=total_payout,
        net_profit_sek=net_profit,
        roi=roi,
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
