"""Optimizers for constructing multi-race betting systems."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from src.systems.config import GameTypeConfig
from src.systems.constraints import (
    DEFAULT_EV_WEIGHT,
    ObjectiveMode,
    PreparedLeg,
    SystemConstraints,
    default_tier_weights,
    prepare_legs,
)
from src.systems.types import BettingSystem, LegDistribution, LegSelection

_EPS = 1e-15


def optimize_system_exact(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    max_stake_sek: float,
    min_per_leg: int = 1,
    max_per_leg: int | None = None,
    constraints: SystemConstraints | None = None,
    objective: ObjectiveMode = "hit_prob",
    ev_weight: float = DEFAULT_EV_WEIGHT,
    tier_weights: Mapping[int, float] | None = None,
    game_id: str | None = None,
) -> BettingSystem:
    """Find the globally optimal rectangular system within budget.

    Uses Pareto-pruned dynamic programming over reachable row counts ``r <= max_rows``
    (and banker counts when ``min_bankers`` / ``max_bankers`` constraints are active).
    Supports ``objective="hit_prob"``, ``objective="ev"`` (public-share overlay), and
    ``objective="tiered"`` (weighted payout-tier probabilities).
    """
    eff_constraints = _resolve_constraints(constraints, min_per_leg, max_per_leg)
    prepared = prepare_legs(
        legs,
        game_config,
        constraints=eff_constraints,
        objective=objective,
        ev_weight=ev_weight,
    )
    max_rows = game_config.max_rows_for_budget(max_stake_sek)
    _check_minimum_budget(prepared, game_config, max_stake_sek=max_stake_sek, max_rows=max_rows)

    if objective == "tiered":
        weights = (
            dict(tier_weights) if tier_weights is not None else default_tier_weights(game_config)
        )
        best_counts = _dp_tiered(
            prepared,
            max_rows=max_rows,
            constraints=eff_constraints,
            tier_weights=weights,
        )
        return _build_system(
            prepared,
            best_counts,
            game_config,
            num_reserves=eff_constraints.num_reserves,
            game_id=game_id,
        )

    frontier = _dp_factorizable(
        prepared,
        max_rows=max_rows,
        constraints=eff_constraints,
    )
    # Best state on the frontier maximizes log-score (preferring fewer rows on ties).
    _, _, best_counts = max(frontier, key=lambda item: (item[1], -item[0]))
    return _build_system(
        prepared,
        best_counts,
        game_config,
        num_reserves=eff_constraints.num_reserves,
        game_id=game_id,
    )


def optimize_system_for_target_prob(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    target_hit_prob: float,
    max_stake_sek: float | None = None,
    min_per_leg: int = 1,
    max_per_leg: int | None = None,
    constraints: SystemConstraints | None = None,
    game_id: str | None = None,
) -> BettingSystem:
    """Find the lowest-stake system achieving at least ``target_hit_prob`` of ``alla rätt``.

    If ``max_stake_sek`` is provided and the target probability cannot be reached within
    that budget, returns the highest-probability system within ``max_stake_sek``.
    Raises ``ValueError`` if ``max_stake_sek`` cannot afford any valid system under the
    given constraints.
    """
    if not (0.0 < target_hit_prob <= 1.0):
        raise ValueError("target_hit_prob must be in (0, 1]")
    eff_constraints = _resolve_constraints(constraints, min_per_leg, max_per_leg)
    prepared = prepare_legs(
        legs,
        game_config,
        constraints=eff_constraints,
        objective="hit_prob",
    )

    max_rows = (
        game_config.max_rows_for_budget(max_stake_sek)
        if max_stake_sek is not None
        else math.prod(p.max_count for p in prepared)
    )
    if max_stake_sek is not None:
        _check_minimum_budget(prepared, game_config, max_stake_sek=max_stake_sek, max_rows=max_rows)

    target_log_p = math.log(target_hit_prob)
    frontier = _dp_factorizable(
        prepared,
        max_rows=max_rows,
        constraints=eff_constraints,
    )

    # Since frontier is sorted by rows ascending with strictly increasing log_prob,
    # the first entry meeting target_log_p has the minimum possible stake.
    for _, log_p, counts in frontier:
        if log_p >= target_log_p - 1e-12:
            return _build_system(
                prepared,
                counts,
                game_config,
                num_reserves=eff_constraints.num_reserves,
                game_id=game_id,
            )

    _, _, best_counts = frontier[-1]
    return _build_system(
        prepared,
        best_counts,
        game_config,
        num_reserves=eff_constraints.num_reserves,
        game_id=game_id,
    )


def optimize_system_greedy(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    max_stake_sek: float,
    min_per_leg: int = 1,
    max_per_leg: int | None = None,
    constraints: SystemConstraints | None = None,
    objective: ObjectiveMode = "hit_prob",
    ev_weight: float = DEFAULT_EV_WEIGHT,
    game_id: str | None = None,
) -> BettingSystem:
    """Fast greedy baseline maximizing marginal ``d(log score) / d(log rows)`` per added horse."""
    eff_constraints = _resolve_constraints(constraints, min_per_leg, max_per_leg)
    prepared = prepare_legs(
        legs,
        game_config,
        constraints=eff_constraints,
        objective=objective,
        ev_weight=ev_weight,
    )
    max_rows = game_config.max_rows_for_budget(max_stake_sek)

    counts = [p.min_count for p in prepared]
    current_rows = math.prod(counts)
    if current_rows > max_rows:
        min_stake = game_config.stake_for_rows(current_rows)
        raise ValueError(
            f"Budget {max_stake_sek:.2f} SEK allows at most {max_rows} rows, "
            f"but minimum valid system requires {current_rows} rows ({min_stake:.2f} SEK)."
        )

    while True:
        best_leg: int | None = None
        best_ratio = -1.0

        for idx, prep in enumerate(prepared):
            k = counts[idx]
            if k >= prep.max_count:
                continue
            # Respect min_bankers: do not break a banker if we would fall below min_bankers.
            if k == 1 and eff_constraints.min_bankers > 0:
                current_bankers = sum(1 for c in counts if c == 1)
                if current_bankers <= eff_constraints.min_bankers:
                    continue

            next_rows = (current_rows // k) * (k + 1)
            if next_rows > max_rows:
                continue

            cur_w = max(prep.cumulative_weight(k), _EPS)
            nxt_w = max(prep.cumulative_weight(k + 1), _EPS)
            delta_log_w = math.log(nxt_w) - math.log(cur_w)
            delta_log_rows = math.log(k + 1) - math.log(k)
            ratio = delta_log_w / delta_log_rows
            if ratio > best_ratio:
                best_ratio = ratio
                best_leg = idx

        if best_leg is None or best_ratio <= 0.0:
            break

        old_k = counts[best_leg]
        counts[best_leg] = old_k + 1
        current_rows = (current_rows // old_k) * (old_k + 1)

    if eff_constraints.max_bankers is not None:
        final_bankers = sum(1 for c in counts if c == 1)
        if final_bankers > eff_constraints.max_bankers:
            raise ValueError(
                f"Budget {max_stake_sek:.2f} SEK cannot satisfy "
                f"max_bankers={eff_constraints.max_bankers}."
            )

    return _build_system(
        prepared,
        tuple(counts),
        game_config,
        num_reserves=eff_constraints.num_reserves,
        game_id=game_id,
    )


def _resolve_constraints(
    constraints: SystemConstraints | None,
    min_per_leg: int,
    max_per_leg: int | None,
) -> SystemConstraints:
    if constraints is not None:
        return constraints
    return SystemConstraints(min_per_leg=min_per_leg, max_per_leg=max_per_leg)


def _check_minimum_budget(
    prepared: Sequence[PreparedLeg],
    game_config: GameTypeConfig,
    *,
    max_stake_sek: float,
    max_rows: int,
) -> None:
    min_rows = math.prod(p.min_count for p in prepared)
    if max_rows < min_rows:
        min_stake = game_config.stake_for_rows(min_rows)
        raise ValueError(
            f"Budget {max_stake_sek:.2f} SEK allows at most {max_rows} rows, "
            f"but minimum valid system requires {min_rows} rows ({min_stake:.2f} SEK)."
        )


def _dp_factorizable(
    prepared: Sequence[PreparedLeg],
    *,
    max_rows: int,
    constraints: SystemConstraints,
) -> list[tuple[int, float, tuple[int, ...]]]:
    """Run Pareto-pruned DP over rows (and banker count if constrained)."""
    track_bankers = constraints.min_bankers > 0 or constraints.max_bankers is not None
    num_legs = len(prepared)
    frontiers: dict[int, list[tuple[int, float, tuple[int, ...]]]] = {0: [(1, 0.0, ())]}

    for leg_idx, prep in enumerate(prepared):
        remaining_after = num_legs - leg_idx - 1
        leg_options = [
            (k, math.log(max(prep.cumulative_weight(k), _EPS)))
            for k in range(prep.min_count, prep.max_count + 1)
        ]

        next_by_bankers: dict[int, dict[int, tuple[float, tuple[int, ...]]]] = {}
        for bankers, frontier in frontiers.items():
            for prev_rows, prev_log_s, prev_counts in frontier:
                for k, leg_log_s in leg_options:
                    new_rows = prev_rows * k
                    if new_rows > max_rows:
                        break
                    new_bankers = bankers + (1 if track_bankers and k == 1 else 0)
                    if track_bankers:
                        if (
                            constraints.max_bankers is not None
                            and new_bankers > constraints.max_bankers
                        ):
                            continue
                        if new_bankers + remaining_after < constraints.min_bankers:
                            continue

                    bucket = next_by_bankers.setdefault(new_bankers, {})
                    new_log_s = prev_log_s + leg_log_s
                    existing = bucket.get(new_rows)
                    if existing is None or new_log_s > existing[0]:
                        bucket[new_rows] = (new_log_s, (*prev_counts, k))

        frontiers = {
            b: _prune_pareto_frontier(bucket) for b, bucket in next_by_bankers.items() if bucket
        }

    # Combine all valid banker buckets into one overall Pareto frontier.
    merged: dict[int, tuple[float, tuple[int, ...]]] = {}
    for bankers, frontier in frontiers.items():
        if track_bankers:
            if bankers < constraints.min_bankers:
                continue
            if constraints.max_bankers is not None and bankers > constraints.max_bankers:
                continue
        for rows, log_s, counts in frontier:
            existing = merged.get(rows)
            if existing is None or log_s > existing[0]:
                merged[rows] = (log_s, counts)

    combined = _prune_pareto_frontier(merged)
    if not combined:
        raise ValueError(
            f"No valid system exists within {max_rows} rows under the given constraints."
        )
    return combined


def _dp_tiered(
    prepared: Sequence[PreparedLeg],
    *,
    max_rows: int,
    constraints: SystemConstraints,
    tier_weights: Mapping[int, float],
) -> tuple[int, ...]:
    """Run DP maximizing weighted sum of payout-tier hit probabilities."""
    track_bankers = constraints.min_bankers > 0 or constraints.max_bankers is not None
    num_legs = len(prepared)

    # Precompute remaining-leg baseline hit probs (top-1) to score partial DP states.
    suffix_base: list[tuple[float, ...]] = [(1.0,)] * (num_legs + 1)
    for i in range(num_legs - 1, -1, -1):
        p_base = prepared[i].leg.cumulative_prob(prepared[i].min_count)
        suffix_base[i] = _convolve_bernoulli(suffix_base[i + 1], p_base)

    # State per banker bucket: rows -> (heuristic_score, dist_tuple, counts_tuple)
    states: dict[int, dict[int, tuple[float, tuple[float, ...], tuple[int, ...]]]] = {
        0: {1: (0.0, (1.0,), ())}
    }

    for leg_idx, prep in enumerate(prepared):
        remaining_after = num_legs - leg_idx - 1
        rem_dist = suffix_base[leg_idx + 1]
        leg_options = [
            (k, prep.leg.cumulative_prob(k)) for k in range(prep.min_count, prep.max_count + 1)
        ]

        next_states: dict[int, dict[int, tuple[float, tuple[float, ...], tuple[int, ...]]]] = {}
        for bankers, by_rows in states.items():
            for prev_rows, (_, prev_dist, prev_counts) in by_rows.items():
                for k, leg_p in leg_options:
                    new_rows = prev_rows * k
                    if new_rows > max_rows:
                        break
                    new_bankers = bankers + (1 if track_bankers and k == 1 else 0)
                    if track_bankers:
                        if (
                            constraints.max_bankers is not None
                            and new_bankers > constraints.max_bankers
                        ):
                            continue
                        if new_bankers + remaining_after < constraints.min_bankers:
                            continue

                    new_dist = _convolve_bernoulli(prev_dist, leg_p)
                    score = _score_partial_dist(new_dist, rem_dist, tier_weights)
                    bucket = next_states.setdefault(new_bankers, {})
                    existing = bucket.get(new_rows)
                    if existing is None or score > existing[0]:
                        bucket[new_rows] = (score, new_dist, (*prev_counts, k))

        # Prune dominated states per banker bucket on the optimistic/projected score.
        states = {}
        for b, bucket in next_states.items():
            pruned: dict[int, tuple[float, tuple[float, ...], tuple[int, ...]]] = {}
            best_score = -math.inf
            for rows in sorted(bucket):
                entry = bucket[rows]
                if entry[0] > best_score + 1e-12:
                    pruned[rows] = entry
                    best_score = entry[0]
            if pruned:
                states[b] = pruned

    best: tuple[float, int, tuple[int, ...]] | None = None
    for bankers, bucket in states.items():
        if track_bankers:
            if bankers < constraints.min_bankers:
                continue
            if constraints.max_bankers is not None and bankers > constraints.max_bankers:
                continue
        for rows, (_, final_dist, counts) in bucket.items():
            exact_score = sum(
                final_dist[tier] * w
                for tier, w in tier_weights.items()
                if 0 <= tier < len(final_dist)
            )
            candidate = (exact_score, -rows, counts)
            if best is None or candidate > best:
                best = candidate

    if best is None:
        raise ValueError(
            f"No valid system exists within {max_rows} rows under the given constraints."
        )
    return best[2]


def _convolve_bernoulli(dist: tuple[float, ...], p: float) -> tuple[float, ...]:
    q = 1.0 - p
    out = [0.0] * (len(dist) + 1)
    for k, prob in enumerate(dist):
        out[k] += prob * q
        out[k + 1] += prob * p
    return tuple(out)


def _score_partial_dist(
    prefix: tuple[float, ...],
    suffix: tuple[float, ...],
    tier_weights: Mapping[int, float],
) -> float:
    total = 0.0
    max_k = len(prefix) + len(suffix) - 2
    for tier, weight in tier_weights.items():
        if not (0 <= tier <= max_k):
            continue
        prob = 0.0
        lo = max(0, tier - (len(suffix) - 1))
        hi = min(len(prefix) - 1, tier)
        for k in range(lo, hi + 1):
            prob += prefix[k] * suffix[tier - k]
        total += prob * weight
    return total


def _prune_pareto_frontier(
    candidates_by_rows: dict[int, tuple[float, tuple[int, ...]]],
) -> list[tuple[int, float, tuple[int, ...]]]:
    frontier: list[tuple[int, float, tuple[int, ...]]] = []
    best_log_p = -math.inf
    for rows in sorted(candidates_by_rows):
        log_p, counts = candidates_by_rows[rows]
        if log_p > best_log_p + 1e-12:
            frontier.append((rows, log_p, counts))
            best_log_p = log_p
    return frontier


def _build_system(
    prepared: Sequence[PreparedLeg],
    counts: tuple[int, ...],
    game_config: GameTypeConfig,
    *,
    num_reserves: int,
    game_id: str | None,
) -> BettingSystem:
    selections = tuple(
        LegSelection(
            race_id=prep.leg.race_id,
            leg_number=prep.leg.leg_number,
            selected=prep.leg.candidates[:k],
            reserves=prep.leg.pick_reserves(prep.leg.candidates[:k], num_reserves=num_reserves),
        )
        for prep, k in zip(prepared, counts, strict=True)
    )
    return BettingSystem(game_config=game_config, legs=selections, game_id=game_id)
