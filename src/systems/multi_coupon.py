"""Multi-coupon system construction: follow the most valuable rows within a budget.

A single rectangular coupon pays for every combination of its selected horses, including
unlikely rows that pair several outsiders. The highest-value rows for a given stake form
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
from src.systems.constraints import (
    DEFAULT_EV_WEIGHT,
    ObjectiveMode,
    PreparedLeg,
    SystemConstraints,
    prepare_legs,
)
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
    score: float


class _Frontier:
    """Pareto-optimal ``(rows, score)`` coupons anchored at a region's best corner."""

    def __init__(
        self,
        lo: _Bounds,
        rows: np.ndarray,
        score: np.ndarray,
        history: list[tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.lo = lo
        self.rows = rows
        self.score = score
        self._history = history

    def coupon(self, state: int) -> _Coupon:
        counts: list[int] = []
        idx = state
        for parent, count in reversed(self._history):
            counts.append(int(count[idx]))
            idx = int(parent[idx])
        counts.reverse()
        hi = tuple(start + count for start, count in zip(self.lo, counts, strict=True))
        return _Coupon(
            lo=self.lo,
            hi=hi,
            rows=int(self.rows[state]),
            score=float(self.score[state]),
        )

    def best_for_price(self, row_price: float) -> tuple[float, int]:
        """Return ``(net value, state)`` maximizing score minus ``row_price`` per row."""
        values = self.score - row_price * self.rows
        state = int(np.argmax(values))
        return float(values[state]), state

    def best_within(self, max_rows: int) -> int | None:
        """Return the highest-score state using at most ``max_rows`` rows."""
        # Rows ascend with score along the frontier, so the last fit is the best.
        fits = int(np.searchsorted(self.rows, max_rows, side="right"))
        return fits - 1 if fits > 0 else None


class _RegionSolver:
    """Builds and caches coupon frontiers for sub-regions of the candidate grid."""

    def __init__(
        self,
        prepared: Sequence[PreparedLeg],
        max_rows: int,
        *,
        min_per_leg: int,
    ) -> None:
        self._max_rows = max_rows
        self._min_per_leg = min_per_leg
        self._root_min_counts = tuple(p.min_count for p in prepared)
        self._cumulative = [
            np.concatenate(([0.0], np.cumsum(p.weights, dtype=np.float64))) for p in prepared
        ]
        self._cache: dict[tuple[_Bounds, _Bounds], _Frontier | None] = {}

    def frontier(self, lo: _Bounds, hi: _Bounds) -> _Frontier | None:
        key = (lo, hi)
        if key not in self._cache:
            self._cache[key] = self._build(lo, hi)
        return self._cache[key]

    def _build(self, lo: _Bounds, hi: _Bounds) -> _Frontier | None:
        rows = np.ones(1, dtype=np.int64)
        score = np.ones(1, dtype=np.float64)
        history: list[tuple[np.ndarray, np.ndarray]] = []
        for leg_idx, (cumulative, start, stop) in enumerate(
            zip(self._cumulative, lo, hi, strict=True)
        ):
            available = stop - start
            min_count = self._root_min_counts[leg_idx] if start == 0 else self._min_per_leg
            if available < min_count:
                return None

            counts = np.arange(min_count, available + 1, dtype=np.int64)
            leg_score = cumulative[start + min_count : stop + 1] - cumulative[start]

            new_rows = np.multiply.outer(rows, counts).ravel()
            new_score = np.multiply.outer(score, leg_score).ravel()
            parent = np.repeat(np.arange(rows.size), counts.size)
            count = np.tile(counts, rows.size)

            affordable = new_rows <= self._max_rows
            if not np.any(affordable):
                return None
            new_rows, new_score = new_rows[affordable], new_score[affordable]
            parent, count = parent[affordable], count[affordable]

            # Keep only states that beat every cheaper-or-equal state on score.
            order = np.lexsort((-new_score, new_rows))
            new_rows, new_score = new_rows[order], new_score[order]
            parent, count = parent[order], count[order]
            best_before = np.concatenate(([-np.inf], np.maximum.accumulate(new_score)[:-1]))
            improves = new_score > best_before

            rows, score = new_rows[improves], new_score[improves]
            history.append((parent[improves], count[improves]))

        if rows.size == 0 or float(score[-1]) <= 0.0:
            return None
        return _Frontier(lo, rows, score, history)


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
    # True when no child coupon has been cut from sub-regions around this coupon.
    is_leaf: list[bool]
    # Regions not yet covered by any coupon, as ``(region, parent_coupon_idx)``.
    open_regions: list[tuple[tuple[_Bounds, _Bounds], int | None]]

    @property
    def rows(self) -> int:
        return sum(c.rows for c in self.coupons)

    @property
    def score(self) -> float:
        return sum(c.score for c in self.coupons)


def _select_for_price(
    solver: _RegionSolver,
    root: tuple[_Bounds, _Bounds],
    row_price: float,
    max_coupons: int,
) -> _Selection:
    """Greedily take the coupons with the highest score net of ``row_price`` per row."""
    heap: list[tuple[float, int, tuple[_Bounds, _Bounds], int, int | None]] = []
    exhausted: list[tuple[tuple[_Bounds, _Bounds], int | None]] = []
    tie_breaker = 0

    def offer(region: tuple[_Bounds, _Bounds], parent_idx: int | None) -> None:
        nonlocal tie_breaker
        frontier = solver.frontier(*region)
        if frontier is None:
            return
        value, state = frontier.best_for_price(row_price)
        if value <= 0.0:
            exhausted.append((region, parent_idx))
            return
        tie_breaker += 1
        heapq.heappush(heap, (-value, tie_breaker, region, state, parent_idx))

    offer(root, None)
    coupons: list[_Coupon] = []
    coupon_regions: list[tuple[_Bounds, _Bounds]] = []
    is_leaf: list[bool] = []
    while heap and len(coupons) < max_coupons:
        _, _, region, state, parent_idx = heapq.heappop(heap)
        frontier = solver.frontier(*region)
        assert frontier is not None
        coupon = frontier.coupon(state)
        coupon_idx = len(coupons)
        coupons.append(coupon)
        coupon_regions.append(region)
        is_leaf.append(True)
        if parent_idx is not None:
            is_leaf[parent_idx] = False
        for sub_region in _remaining_regions(region[1], coupon):
            offer(sub_region, coupon_idx)

    open_regions = [(entry[2], entry[4]) for entry in heap] + exhausted
    return _Selection(coupons, coupon_regions, is_leaf, open_regions)


def _spend_leftover(
    solver: _RegionSolver,
    selection: _Selection,
    max_rows: int,
    max_coupons: int,
) -> None:
    """Use rows the price search left unspent on the best coupons or leaf expansions."""
    while len(selection.coupons) < max_coupons:
        leftover = max_rows - selection.rows
        if leftover <= 0:
            return
        best_new: tuple[float, int, _Frontier, int] | None = None
        for region_idx, (region, _) in enumerate(selection.open_regions):
            frontier = solver.frontier(*region)
            state = frontier.best_within(leftover) if frontier is not None else None
            if frontier is None or state is None:
                continue
            sc = float(frontier.score[state])
            if best_new is None or sc > best_new[0]:
                best_new = (sc, region_idx, frontier, state)
        if best_new is None:
            break
        _, region_idx, frontier, state = best_new
        region, parent_idx = selection.open_regions.pop(region_idx)
        coupon = frontier.coupon(state)
        coupon_idx = len(selection.coupons)
        selection.coupons.append(coupon)
        selection.coupon_regions.append(region)
        selection.is_leaf.append(True)
        if parent_idx is not None:
            selection.is_leaf[parent_idx] = False
        for sub_region in _remaining_regions(region[1], coupon):
            selection.open_regions.append((sub_region, coupon_idx))

    # No coupon slot left (or no open region fits): greedily grow whichever leaf coupon
    # yields the largest score gain within remaining rows. Growing a leaf coupon cannot
    # overlap any other coupon because no child was cut from its surrounding sub-regions.
    while True:
        leftover = max_rows - selection.rows
        if leftover <= 0:
            return
        best_growth: tuple[float, int, _Coupon] | None = None
        for idx, leaf in enumerate(selection.is_leaf):
            if not leaf:
                continue
            current = selection.coupons[idx]
            frontier = solver.frontier(*selection.coupon_regions[idx])
            if frontier is None:
                continue
            state = frontier.best_within(leftover + current.rows)
            if state is None:
                continue
            gain = float(frontier.score[state]) - current.score
            if gain > 1e-12 and (best_growth is None or gain > best_growth[0]):
                best_growth = (gain, idx, frontier.coupon(state))
        if best_growth is None:
            return
        _, idx, grown = best_growth
        selection.coupons[idx] = grown


def _candidate_leg_orderings(prepared: Sequence[PreparedLeg]) -> list[tuple[int, ...]]:
    """Return deduplicated leg index orderings to reduce partition order sensitivity."""
    n = len(prepared)
    identity = tuple(range(n))
    # Sort legs by top-1 share ascending (most open first) and descending (favorites first).
    top1_scores = [p.weights[0] / max(sum(p.weights), 1e-15) for p in prepared]
    open_first = tuple(sorted(range(n), key=lambda i: (top1_scores[i], i)))
    fav_first = tuple(sorted(range(n), key=lambda i: (-top1_scores[i], i)))

    orderings: list[tuple[int, ...]] = []
    for order in (identity, open_first, fav_first):
        if order not in orderings:
            orderings.append(order)
    return orderings


def _optimize_in_order(
    prepared: Sequence[PreparedLeg],
    *,
    max_rows: int,
    max_coupons: int,
    min_per_leg: int,
) -> _Selection | None:
    solver = _RegionSolver(prepared, max_rows, min_per_leg=min_per_leg)
    root: tuple[_Bounds, _Bounds] = (
        tuple(0 for _ in prepared),
        tuple(p.max_count for p in prepared),
    )

    root_frontier = solver.frontier(*root)
    if root_frontier is None:
        return None
    max_possible_score = float(root_frontier.score[-1])

    best: _Selection | None = None
    low_price = _MIN_ROW_PRICE
    high_price = max(1.0, max_possible_score)
    for _ in range(_PRICE_SEARCH_STEPS):
        if high_price <= low_price * 1.005:
            break
        price = math.sqrt(low_price * high_price)
        selection = _select_for_price(solver, root, price, max_coupons)
        if selection.rows <= max_rows:
            if selection.coupons and (best is None or selection.score > best.score):
                best = selection
            if selection.rows == max_rows:
                break
            high_price = price
        else:
            low_price = price

    if best is not None:
        _spend_leftover(solver, best, max_rows, max_coupons)
    return best


def _coupon_score(coupon: BettingSystem, prepared: Sequence[PreparedLeg]) -> float:
    total = 1.0
    for leg_sel, prep in zip(coupon.legs, prepared, strict=True):
        weight_by_num = {
            c.start_number: w for c, w in zip(prep.leg.candidates, prep.weights, strict=True)
        }
        total *= sum(weight_by_num[c.start_number] for c in leg_sel.selected)
    return total


def optimize_system_multi_coupon(
    legs: Sequence[LegDistribution],
    game_config: GameTypeConfig,
    *,
    max_stake_sek: float,
    max_coupons: int = 10,
    min_per_leg: int = 1,
    max_per_leg: int | None = None,
    constraints: SystemConstraints | None = None,
    objective: ObjectiveMode = "hit_prob",
    ev_weight: float = DEFAULT_EV_WEIGHT,
    game_id: str | None = None,
) -> MultiCouponSystem:
    """Maximize objective value within budget using up to ``max_coupons`` disjoint coupons.

    Each row is charged a common price; coupons are added while their value exceeds what
    their rows cost, and the price is tuned until the budget is used. Evaluates multiple
    leg orderings to avoid arbitrary partition bias, expands leaf coupons to use leftover
    budget, and is guaranteed never to underperform the optimal single rectangular coupon.
    """
    if max_coupons < 1:
        raise ValueError("max_coupons must be >= 1")
    eff_constraints = (
        constraints
        if constraints is not None
        else SystemConstraints(min_per_leg=min_per_leg, max_per_leg=max_per_leg)
    )
    single = optimize_system_exact(
        legs,
        game_config,
        max_stake_sek=max_stake_sek,
        constraints=eff_constraints,
        objective=objective,
        ev_weight=ev_weight,
        game_id=game_id,
    )
    if max_coupons == 1 or objective == "tiered":
        return MultiCouponSystem(game_config=game_config, coupons=(single,), game_id=game_id)

    prepared = prepare_legs(
        legs,
        game_config,
        constraints=eff_constraints,
        objective=objective,
        ev_weight=ev_weight,
    )
    total_grid_rows = math.prod(p.max_count for p in prepared)
    max_rows = min(game_config.max_rows_for_budget(max_stake_sek), total_grid_rows)
    if max_rows <= 1 or max_rows >= total_grid_rows:
        return MultiCouponSystem(game_config=game_config, coupons=(single,), game_id=game_id)
    single_score = _coupon_score(single, prepared)

    best_coupons: list[_Coupon] | None = None
    best_score = single_score
    best_rows = single.num_rows

    for order in _candidate_leg_orderings(prepared):
        ordered_prep = [prepared[i] for i in order]
        selection = _optimize_in_order(
            ordered_prep,
            max_rows=max_rows,
            max_coupons=max_coupons,
            min_per_leg=eff_constraints.min_per_leg,
        )
        if selection is None or not selection.coupons:
            continue

        # Map coupon bounds back to the original leg order.
        inv = [0] * len(order)
        for pos, orig_idx in enumerate(order):
            inv[orig_idx] = pos

        unpermuted = [
            _Coupon(
                lo=tuple(c.lo[inv[i]] for i in range(len(order))),
                hi=tuple(c.hi[inv[i]] for i in range(len(order))),
                rows=c.rows,
                score=c.score,
            )
            for c in selection.coupons
        ]
        cand_score = min(1.0, selection.score) if objective == "hit_prob" else selection.score
        if cand_score > best_score + 1e-12 or (
            abs(cand_score - best_score) <= 1e-12 and selection.rows < best_rows
        ):
            best_coupons = unpermuted
            best_score = cand_score
            best_rows = selection.rows

    if best_coupons is None:
        return MultiCouponSystem(game_config=game_config, coupons=(single,), game_id=game_id)

    coupons = tuple(
        BettingSystem(
            game_config=game_config,
            legs=tuple(
                LegSelection(
                    race_id=prep.leg.race_id,
                    leg_number=prep.leg.leg_number,
                    selected=prep.leg.candidates[start:stop],
                    reserves=prep.leg.pick_reserves(
                        prep.leg.candidates[start:stop],
                        num_reserves=eff_constraints.num_reserves,
                    ),
                )
                for prep, start, stop in zip(prepared, coupon.lo, coupon.hi, strict=True)
            ),
            game_id=game_id,
        )
        for coupon in sorted(best_coupons, key=lambda c: -c.score)
    )
    result = MultiCouponSystem(game_config=game_config, coupons=coupons, game_id=game_id)

    # Verify banker constraints if specified; fall back to exact single coupon otherwise.
    if result.num_bankers < eff_constraints.min_bankers or (
        eff_constraints.max_bankers is not None and result.num_bankers > eff_constraints.max_bankers
    ):
        return MultiCouponSystem(game_config=game_config, coupons=(single,), game_id=game_id)

    return result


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
