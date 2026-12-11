"""Optimizers for constructing multi-race betting systems."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.systems.config import GameTypeConfig
from src.systems.types import BettingSystem, LegDistribution, LegSelection

_EPS = 1e-15


def optimize_system_exact(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    max_stake_sek: float,
    min_per_leg: int = 1,
    max_per_leg: int | None = None,
    game_id: str | None = None,
) -> BettingSystem:
    """Find the globally optimal rectangular system maximizing ``P(alla rätt)`` within budget.

    Uses Pareto-pruned dynamic programming over reachable row counts ``r <= max_rows``:
    any state ``(r2, log_p2)`` dominated by ``r1 <= r2`` with ``log_p1 >= log_p2`` is discarded,
    yielding exact optimality in milliseconds for typical pool budgets.
    """
    _validate_legs_and_bounds(legs, game_config, min_per_leg=min_per_leg, max_per_leg=max_per_leg)
    max_rows = game_config.max_rows_for_budget(max_stake_sek)
    min_rows = _minimum_possible_rows(legs, min_per_leg=min_per_leg)
    if max_rows < min_rows:
        min_stake = game_config.stake_for_rows(min_rows)
        raise ValueError(
            f"Budget {max_stake_sek:.2f} SEK allows at most {max_rows} rows, "
            f"but minimum valid system requires {min_rows} rows ({min_stake:.2f} SEK)."
        )

    # Pareto frontier: list of (rows, log_prob, counts_tuple) sorted by rows ascending
    # and strictly increasing log_prob.
    frontier: list[tuple[int, float, tuple[int, ...]]] = [(1, 0.0, ())]

    for leg in legs:
        upper = (
            min(len(leg.candidates), max_per_leg)
            if max_per_leg is not None
            else len(leg.candidates)
        )
        lower = min(min_per_leg, upper)
        leg_options = [
            (k, math.log(max(leg.cumulative_prob(k), _EPS))) for k in range(lower, upper + 1)
        ]

        candidates_by_rows: dict[int, tuple[float, tuple[int, ...]]] = {}
        for prev_rows, prev_log_p, prev_counts in frontier:
            for k, leg_log_p in leg_options:
                new_rows = prev_rows * k
                if new_rows > max_rows:
                    break
                new_log_p = prev_log_p + leg_log_p
                existing = candidates_by_rows.get(new_rows)
                if existing is None or new_log_p > existing[0]:
                    candidates_by_rows[new_rows] = (new_log_p, (*prev_counts, k))

        frontier = _prune_pareto_frontier(candidates_by_rows)

    # Best state on the frontier maximizes log_prob (preferring fewer rows on ties).
    _, _, best_counts = max(frontier, key=lambda item: (item[1], -item[0]))
    return _build_system(legs, best_counts, game_config, game_id=game_id)


def optimize_system_for_target_prob(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    target_hit_prob: float,
    max_stake_sek: float | None = None,
    min_per_leg: int = 1,
    max_per_leg: int | None = None,
    game_id: str | None = None,
) -> BettingSystem:
    """Find the lowest-stake system achieving at least ``target_hit_prob`` of ``alla rätt``.

    If ``max_stake_sek`` is provided and the target probability cannot be reached within
    that budget, returns the highest-probability system within ``max_stake_sek``.
    """
    if not (0.0 < target_hit_prob <= 1.0):
        raise ValueError("target_hit_prob must be in (0, 1]")
    _validate_legs_and_bounds(legs, game_config, min_per_leg=min_per_leg, max_per_leg=max_per_leg)

    max_rows = (
        game_config.max_rows_for_budget(max_stake_sek)
        if max_stake_sek is not None
        else math.prod(
            min(len(leg.candidates), max_per_leg)
            if max_per_leg is not None
            else len(leg.candidates)
            for leg in legs
        )
    )
    target_log_p = math.log(target_hit_prob)

    frontier: list[tuple[int, float, tuple[int, ...]]] = [(1, 0.0, ())]
    for leg in legs:
        upper = (
            min(len(leg.candidates), max_per_leg)
            if max_per_leg is not None
            else len(leg.candidates)
        )
        lower = min(min_per_leg, upper)
        leg_options = [
            (k, math.log(max(leg.cumulative_prob(k), _EPS))) for k in range(lower, upper + 1)
        ]

        candidates_by_rows: dict[int, tuple[float, tuple[int, ...]]] = {}
        for prev_rows, prev_log_p, prev_counts in frontier:
            for k, leg_log_p in leg_options:
                new_rows = prev_rows * k
                if new_rows > max_rows:
                    break
                new_log_p = prev_log_p + leg_log_p
                existing = candidates_by_rows.get(new_rows)
                if existing is None or new_log_p > existing[0]:
                    candidates_by_rows[new_rows] = (new_log_p, (*prev_counts, k))

        frontier = _prune_pareto_frontier(candidates_by_rows)

    # Since frontier is sorted by rows ascending with strictly increasing log_prob,
    # the first entry meeting target_log_p has the minimum possible stake.
    for _, log_p, counts in frontier:
        if log_p >= target_log_p - 1e-12:
            return _build_system(legs, counts, game_config, game_id=game_id)

    _, _, best_counts = frontier[-1]
    return _build_system(legs, best_counts, game_config, game_id=game_id)


def optimize_system_greedy(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    max_stake_sek: float,
    min_per_leg: int = 1,
    max_per_leg: int | None = None,
    game_id: str | None = None,
) -> BettingSystem:
    """Fast greedy baseline maximizing marginal ``d(log P) / d(log rows)`` per added horse."""
    _validate_legs_and_bounds(legs, game_config, min_per_leg=min_per_leg, max_per_leg=max_per_leg)
    max_rows = game_config.max_rows_for_budget(max_stake_sek)

    uppers = [
        min(len(leg.candidates), max_per_leg) if max_per_leg is not None else len(leg.candidates)
        for leg in legs
    ]
    counts = [min(min_per_leg, upper) for upper in uppers]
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

        for idx, leg in enumerate(legs):
            k = counts[idx]
            if k >= uppers[idx]:
                continue
            next_rows = (current_rows // k) * (k + 1)
            if next_rows > max_rows:
                continue

            cur_p = max(leg.cumulative_prob(k), _EPS)
            nxt_p = max(leg.cumulative_prob(k + 1), _EPS)
            delta_log_p = math.log(nxt_p) - math.log(cur_p)
            delta_log_rows = math.log(k + 1) - math.log(k)
            ratio = delta_log_p / delta_log_rows
            if ratio > best_ratio:
                best_ratio = ratio
                best_leg = idx

        if best_leg is None or best_ratio <= 0.0:
            break

        old_k = counts[best_leg]
        counts[best_leg] = old_k + 1
        current_rows = (current_rows // old_k) * (old_k + 1)

    return _build_system(legs, tuple(counts), game_config, game_id=game_id)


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


def _validate_legs_and_bounds(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    min_per_leg: int,
    max_per_leg: int | None,
) -> None:
    if len(legs) != game_config.num_legs:
        raise ValueError(
            f"Game type {game_config.name} requires {game_config.num_legs} legs, got {len(legs)}"
        )
    if min_per_leg < 1:
        raise ValueError("min_per_leg must be >= 1")
    if max_per_leg is not None and max_per_leg < min_per_leg:
        raise ValueError("max_per_leg must be >= min_per_leg")


def _minimum_possible_rows(legs: Sequence[LegDistribution], *, min_per_leg: int) -> int:
    return math.prod(min(min_per_leg, len(leg.candidates)) for leg in legs)


def _build_system(
    legs: Sequence[LegDistribution],
    counts: tuple[int, ...],
    game_config: GameTypeConfig,
    *,
    game_id: str | None,
) -> BettingSystem:
    selections = tuple(
        LegSelection(
            race_id=leg.race_id,
            leg_number=leg.leg_number,
            selected=leg.candidates[:k],
        )
        for leg, k in zip(legs, counts, strict=True)
    )
    return BettingSystem(game_config=game_config, legs=selections, game_id=game_id)
