"""Multi-coupon system construction: follow the most probable rows within a budget.

A single rectangular coupon pays for every combination of its selected horses, including
unlikely rows that pair several outsiders. The most probable rows for a given stake form
a staircase-shaped set instead, which a handful of disjoint rectangular coupons can
approximate closely.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.systems.config import GameTypeConfig
from src.systems.optimizer import optimize_system_exact
from src.systems.types import BettingSystem, LegDistribution, LegSelection, MultiCouponSystem

_PRICE_SEARCH_STEPS = 40
_MIN_ROW_PRICE = 1e-12

type _Bounds = tuple[int, ...]


@dataclass(frozen=True)
class _Coupon:
    """Rectangular block of candidate indices ``[lo, hi)`` per leg."""

    lo: _Bounds
    hi: _Bounds
    rows: int
    prob: float


class _Frontier:
    """Pareto-optimal ``(rows, probability)`` coupons anchored at a region's best corner."""

    def __init__(
        self,
        lo: _Bounds,
        rows: np.ndarray,
        prob: np.ndarray,
        history: list[tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.lo = lo
        self.rows = rows
        self.prob = prob
        self._history = history

    def coupon(self, state: int) -> _Coupon:
        counts: list[int] = []
        idx = state
        for parent, count in reversed(self._history):
            counts.append(int(count[idx]))
            idx = int(parent[idx])
        counts.reverse()
        hi = tuple(start + count for start, count in zip(self.lo, counts, strict=True))
        return _Coupon(lo=self.lo, hi=hi, rows=int(self.rows[state]), prob=float(self.prob[state]))

    def best_for_price(self, row_price: float) -> tuple[float, int]:
        """Return ``(net value, state)`` maximizing probability minus ``row_price`` per row."""
        values = self.prob - row_price * self.rows
        state = int(np.argmax(values))
        return float(values[state]), state

    def best_within(self, max_rows: int) -> int | None:
        """Return the highest-probability state using at most ``max_rows`` rows."""
        # Rows ascend with probability along the frontier, so the last fit is the best.
        fits = int(np.searchsorted(self.rows, max_rows, side="right"))
        return fits - 1 if fits > 0 else None


class _RegionSolver:
    """Builds and caches coupon frontiers for sub-regions of the candidate grid."""

    def __init__(self, legs: Sequence[LegDistribution], max_rows: int) -> None:
        self._max_rows = max_rows
        self._cumulative = [
            np.concatenate(([0.0], np.cumsum([c.predicted_prob for c in leg.candidates])))
            for leg in legs
        ]
        self._cache: dict[tuple[_Bounds, _Bounds], _Frontier | None] = {}

    def frontier(self, lo: _Bounds, hi: _Bounds) -> _Frontier | None:
        key = (lo, hi)
        if key not in self._cache:
            self._cache[key] = self._build(lo, hi)
        return self._cache[key]

    def _build(self, lo: _Bounds, hi: _Bounds) -> _Frontier | None:
        if any(start >= stop for start, stop in zip(lo, hi, strict=True)):
            return None

        rows = np.ones(1, dtype=np.int64)
        prob = np.ones(1, dtype=np.float64)
        history: list[tuple[np.ndarray, np.ndarray]] = []
        for cumulative, start, stop in zip(self._cumulative, lo, hi, strict=True):
            counts = np.arange(1, stop - start + 1, dtype=np.int64)
            leg_prob = cumulative[start + 1 : stop + 1] - cumulative[start]

            new_rows = np.multiply.outer(rows, counts).ravel()
            new_prob = np.multiply.outer(prob, leg_prob).ravel()
            parent = np.repeat(np.arange(rows.size), counts.size)
            count = np.tile(counts, rows.size)

            affordable = new_rows <= self._max_rows
            new_rows, new_prob = new_rows[affordable], new_prob[affordable]
            parent, count = parent[affordable], count[affordable]

            # Keep only states that beat every cheaper-or-equal state on probability.
            order = np.lexsort((-new_prob, new_rows))
            new_rows, new_prob = new_rows[order], new_prob[order]
            parent, count = parent[order], count[order]
            best_before = np.concatenate(([-np.inf], np.maximum.accumulate(new_prob)[:-1]))
            improves = new_prob > best_before

            rows, prob = new_rows[improves], new_prob[improves]
            history.append((parent[improves], count[improves]))

        if rows.size == 0 or float(prob[-1]) <= 0.0:
            return None
        return _Frontier(lo, rows, prob, history)


def _remaining_regions(region_hi: _Bounds, coupon: _Coupon) -> list[tuple[_Bounds, _Bounds]]:
    """Partition the region around ``coupon`` into disjoint sub-regions.

    Sub-region ``j`` keeps legs before ``j`` inside the coupon, moves leg ``j`` past it,
    and leaves later legs unrestricted, so no row is covered twice.
    """
    lo, hi = coupon.lo, coupon.hi
    return [
        ((*lo[:j], hi[j], *lo[j + 1 :]), (*hi[:j], region_hi[j], *region_hi[j + 1 :]))
        for j in range(len(lo))
    ]


@dataclass
class _Selection:
    coupons: list[_Coupon]
    # Region each coupon was cut from, parallel to ``coupons``.
    coupon_regions: list[tuple[_Bounds, _Bounds]]
    # Regions not yet covered by any coupon, as ``(lo, hi)`` bounds.
    open_regions: list[tuple[_Bounds, _Bounds]]

    @property
    def rows(self) -> int:
        return sum(c.rows for c in self.coupons)

    @property
    def prob(self) -> float:
        return sum(c.prob for c in self.coupons)


def _select_for_price(
    solver: _RegionSolver,
    root: tuple[_Bounds, _Bounds],
    row_price: float,
    max_coupons: int,
) -> _Selection:
    """Greedily take the coupons with the highest probability net of ``row_price`` per row."""
    heap: list[tuple[float, int, tuple[_Bounds, _Bounds], int]] = []
    exhausted: list[tuple[_Bounds, _Bounds]] = []
    tie_breaker = 0

    def offer(region: tuple[_Bounds, _Bounds]) -> None:
        nonlocal tie_breaker
        frontier = solver.frontier(*region)
        if frontier is None:
            return
        value, state = frontier.best_for_price(row_price)
        if value <= 0.0:
            exhausted.append(region)
            return
        tie_breaker += 1
        heapq.heappush(heap, (-value, tie_breaker, region, state))

    offer(root)
    coupons: list[_Coupon] = []
    coupon_regions: list[tuple[_Bounds, _Bounds]] = []
    while heap and len(coupons) < max_coupons:
        _, _, region, state = heapq.heappop(heap)
        frontier = solver.frontier(*region)
        assert frontier is not None
        coupon = frontier.coupon(state)
        coupons.append(coupon)
        coupon_regions.append(region)
        for sub_region in _remaining_regions(region[1], coupon):
            offer(sub_region)

    return _Selection(coupons, coupon_regions, [entry[2] for entry in heap] + exhausted)


def _spend_leftover(
    solver: _RegionSolver,
    selection: _Selection,
    max_rows: int,
    max_coupons: int,
) -> None:
    """Use rows the price search left unspent on the best coupons that still fit."""
    if len(selection.coupons) >= max_coupons:
        # No coupon slot is free, so grow the coupon added last instead. Nothing was
        # cut from the regions around it yet, which keeps the coupons disjoint.
        last = selection.coupons[-1]
        frontier = solver.frontier(*selection.coupon_regions[-1])
        assert frontier is not None
        state = frontier.best_within(max_rows - selection.rows + last.rows)
        if state is not None and float(frontier.prob[state]) > last.prob:
            selection.coupons[-1] = frontier.coupon(state)
        return

    while len(selection.coupons) < max_coupons:
        leftover = max_rows - selection.rows
        best: tuple[float, int, _Frontier, int] | None = None
        for region_idx, region in enumerate(selection.open_regions):
            frontier = solver.frontier(*region)
            state = frontier.best_within(leftover) if frontier is not None else None
            if frontier is None or state is None:
                continue
            prob = float(frontier.prob[state])
            if best is None or prob > best[0]:
                best = (prob, region_idx, frontier, state)
        if best is None:
            return
        _, region_idx, frontier, state = best
        region = selection.open_regions.pop(region_idx)
        coupon = frontier.coupon(state)
        selection.coupons.append(coupon)
        selection.coupon_regions.append(region)
        selection.open_regions.extend(_remaining_regions(region[1], coupon))


def optimize_system_multi_coupon(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    max_stake_sek: float,
    max_coupons: int = 10,
    max_per_leg: int | None = None,
    game_id: str | None = None,
) -> MultiCouponSystem:
    """Maximize ``P(alla rätt)`` within budget using up to ``max_coupons`` disjoint coupons.

    Each row is charged a common price; coupons are added while their probability
    exceeds what their rows cost, and the price is tuned until the budget is used. The
    result is never worse than the optimal single rectangular coupon.
    """
    if max_coupons < 1:
        raise ValueError("max_coupons must be >= 1")
    single = optimize_system_exact(
        legs, game_config, max_stake_sek=max_stake_sek, max_per_leg=max_per_leg, game_id=game_id
    )
    if max_coupons == 1:
        return MultiCouponSystem(game_config=game_config, coupons=(single,), game_id=game_id)

    max_rows = game_config.max_rows_for_budget(max_stake_sek)
    solver = _RegionSolver(legs, max_rows)
    root: tuple[_Bounds, _Bounds] = (
        tuple(0 for _ in legs),
        tuple(
            min(len(leg.candidates), max_per_leg)
            if max_per_leg is not None
            else len(leg.candidates)
            for leg in legs
        ),
    )

    best: _Selection | None = None
    low_price, high_price = _MIN_ROW_PRICE, 1.0
    for _ in range(_PRICE_SEARCH_STEPS):
        price = math.sqrt(low_price * high_price)
        selection = _select_for_price(solver, root, price, max_coupons)
        if selection.rows <= max_rows:
            if selection.coupons and (best is None or selection.prob > best.prob):
                best = selection
            high_price = price
        else:
            low_price = price

    if best is not None:
        _spend_leftover(solver, best, max_rows, max_coupons)
    if best is None or best.prob <= single.expected_hit_prob:
        return MultiCouponSystem(game_config=game_config, coupons=(single,), game_id=game_id)

    coupons = tuple(
        BettingSystem(
            game_config=game_config,
            legs=tuple(
                LegSelection(
                    race_id=leg.race_id,
                    leg_number=leg.leg_number,
                    selected=leg.candidates[start:stop],
                )
                for leg, start, stop in zip(legs, coupon.lo, coupon.hi, strict=True)
            ),
            game_id=game_id,
        )
        for coupon in sorted(best.coupons, key=lambda c: -c.prob)
    )
    return MultiCouponSystem(game_config=game_config, coupons=coupons, game_id=game_id)


def top_rows_hit_prob(legs: Sequence[LegDistribution], num_rows: int) -> float:
    """Return ``P(alla rätt)`` of the ``num_rows`` most probable rows.

    This is the ceiling for any system of that size, reachable only by playing every
    row as its own coupon.
    """
    if num_rows < 1:
        return 0.0
    log_probs = [[math.log(max(c.predicted_prob, 1e-300)) for c in leg.candidates] for leg in legs]
    start = tuple(0 for _ in legs)
    heap: list[tuple[float, _Bounds]] = [(-sum(lp[0] for lp in log_probs), start)]
    seen = {start}
    total = 0.0
    for _ in range(num_rows):
        if not heap:
            break
        neg_log_prob, row = heapq.heappop(heap)
        total += math.exp(-neg_log_prob)
        for leg_idx, leg_log_probs in enumerate(log_probs):
            nxt = row[leg_idx] + 1
            if nxt >= len(leg_log_probs):
                continue
            neighbour = (*row[:leg_idx], nxt, *row[leg_idx + 1 :])
            if neighbour not in seen:
                seen.add(neighbour)
                step = leg_log_probs[row[leg_idx]] - leg_log_probs[nxt]
                heapq.heappush(heap, (neg_log_prob + step, neighbour))
    return min(1.0, total)
