"""Tests for multi-race betting system configuration, optimizers, and evaluation."""

from __future__ import annotations

import itertools
import math

import polars as pl
import pytest

from src.systems import (
    BettingSystem,
    GameTypeConfig,
    HorseCandidate,
    LegDistribution,
    MultiCouponSystem,
    SystemConstraints,
    attach_race_order_metadata,
    backtest_system_builder,
    build_system,
    evaluate_system_on_game,
    get_game_type_config,
    legs_from_predictions,
    optimize_system_exact,
    optimize_system_for_target_prob,
    optimize_system_greedy,
    optimize_system_multi_coupon,
    top_rows_hit_prob,
)


def _make_leg(race_id: str, leg_number: int, probs: list[float]) -> LegDistribution:
    candidates = tuple(
        HorseCandidate(start_number=idx + 1, predicted_prob=p) for idx, p in enumerate(probs)
    )
    return LegDistribution(race_id=race_id, leg_number=leg_number, candidates=candidates)


def test_game_type_config_row_pricing_and_lookup() -> None:
    v85 = get_game_type_config("v85")
    assert v85.num_legs == 8
    assert v85.max_rows_for_budget(100.0) == 200
    assert v85.stake_for_rows(200) == 100.0

    with pytest.raises(ValueError, match="Unknown game type"):
        get_game_type_config("UNKNOWN")


def test_exact_optimizer_picks_banker_on_heavy_favorite_and_spreads_open_legs() -> None:
    cfg = GameTypeConfig(name="TEST4", num_legs=4, row_price_sek=1.0, payout_tiers=(4,))
    legs = [
        _make_leg("r1", 1, [0.85, 0.08, 0.04, 0.03]),  # heavy favorite -> banker (1)
        _make_leg("r2", 2, [0.30, 0.28, 0.24, 0.18]),  # open race -> spread
        _make_leg("r3", 3, [0.35, 0.30, 0.20, 0.15]),  # open race -> spread
        _make_leg("r4", 4, [0.80, 0.10, 0.06, 0.04]),  # heavy favorite -> banker (1)
    ]

    system = optimize_system_exact(legs, cfg, max_stake_sek=12.0)

    assert system.stake_sek <= 12.0
    assert system.num_rows <= 12
    assert system.legs[0].num_selected == 1
    assert system.legs[3].num_selected == 1
    assert system.legs[1].num_selected >= 3
    assert system.legs[2].num_selected >= 3
    assert system.num_bankers == 2


def test_exact_optimizer_never_underperforms_greedy_under_same_budget() -> None:
    cfg = GameTypeConfig(name="TEST4", num_legs=4, row_price_sek=0.50, payout_tiers=(4,))
    legs = [
        _make_leg("r1", 1, [0.45, 0.25, 0.15, 0.10, 0.05]),
        _make_leg("r2", 2, [0.30, 0.25, 0.20, 0.15, 0.10]),
        _make_leg("r3", 3, [0.55, 0.20, 0.15, 0.06, 0.04]),
        _make_leg("r4", 4, [0.28, 0.26, 0.22, 0.14, 0.10]),
    ]

    exact = optimize_system_exact(legs, cfg, max_stake_sek=15.0)
    greedy = optimize_system_greedy(legs, cfg, max_stake_sek=15.0)

    assert exact.stake_sek <= 15.0
    assert greedy.stake_sek <= 15.0
    assert exact.expected_hit_prob >= greedy.expected_hit_prob - 1e-12


def test_target_prob_optimizer_minimizes_stake() -> None:
    cfg = GameTypeConfig(name="TEST2", num_legs=2, row_price_sek=1.0, payout_tiers=(2,))
    legs = [
        _make_leg("r1", 1, [0.60, 0.25, 0.15]),
        _make_leg("r2", 2, [0.50, 0.30, 0.20]),
    ]

    # Target 0.65:
    # (1, 1) -> 0.30 (1 row), (2, 1) -> 0.425 (2 rows), (1, 2) -> 0.48 (2 rows),
    # (2, 2) -> 0.85 * 0.80 = 0.68 (4 rows) — minimum rows achieving >= 0.65 is 4.
    system = optimize_system_for_target_prob(legs, cfg, target_hit_prob=0.65)
    assert system.expected_hit_prob >= 0.65
    assert system.num_rows == 4
    assert system.stake_sek == 4.0


def test_backtest_system_builder_evaluates_full_hits_and_skips_incomplete_games() -> None:
    cfg = GameTypeConfig(name="V4", num_legs=2, row_price_sek=2.0, payout_tiers=(2,))

    rows = [
        # Complete game 1: favorite wins leg 1, 2nd choice wins leg 2
        {
            "game_id": "V4_g1",
            "game_type": "V4",
            "race_id": "g1_r1",
            "start_number": 1,
            "scratched": False,
            "predicted_prob": 0.75,
            "is_winner": True,
        },
        {
            "game_id": "V4_g1",
            "game_type": "V4",
            "race_id": "g1_r1",
            "start_number": 2,
            "scratched": False,
            "predicted_prob": 0.25,
            "is_winner": False,
        },
        {
            "game_id": "V4_g1",
            "game_type": "V4",
            "race_id": "g1_r2",
            "start_number": 1,
            "scratched": False,
            "predicted_prob": 0.55,
            "is_winner": False,
        },
        {
            "game_id": "V4_g1",
            "game_type": "V4",
            "race_id": "g1_r2",
            "start_number": 2,
            "scratched": False,
            "predicted_prob": 0.45,
            "is_winner": True,
        },
        # Complete game 2: outsider (rank 3) wins leg 2 -> missed under 4 SEK (2 rows) budget
        {
            "game_id": "V4_g2",
            "game_type": "V4",
            "race_id": "g2_r1",
            "start_number": 1,
            "scratched": False,
            "predicted_prob": 0.80,
            "is_winner": True,
        },
        {
            "game_id": "V4_g2",
            "game_type": "V4",
            "race_id": "g2_r1",
            "start_number": 2,
            "scratched": False,
            "predicted_prob": 0.20,
            "is_winner": False,
        },
        {
            "game_id": "V4_g2",
            "game_type": "V4",
            "race_id": "g2_r2",
            "start_number": 1,
            "scratched": False,
            "predicted_prob": 0.50,
            "is_winner": False,
        },
        {
            "game_id": "V4_g2",
            "game_type": "V4",
            "race_id": "g2_r2",
            "start_number": 2,
            "scratched": False,
            "predicted_prob": 0.40,
            "is_winner": False,
        },
        {
            "game_id": "V4_g2",
            "game_type": "V4",
            "race_id": "g2_r2",
            "start_number": 3,
            "scratched": False,
            "predicted_prob": 0.10,
            "is_winner": True,
        },
        # Incomplete game 3: only 1 leg -> must be skipped
        {
            "game_id": "V4_g3",
            "game_type": "V4",
            "race_id": "g3_r1",
            "start_number": 1,
            "scratched": False,
            "predicted_prob": 1.0,
            "is_winner": True,
        },
    ]

    metrics = backtest_system_builder(pl.DataFrame(rows), cfg, max_stake_sek=4.0, strategy="exact")

    assert metrics.num_games == 2
    assert metrics.full_ticket_hits == 1
    assert metrics.full_ticket_hit_rate == pytest.approx(0.5)
    assert metrics.avg_legs_correct == pytest.approx(1.5)
    assert metrics.avg_stake_sek == pytest.approx(4.0)
    assert metrics.total_stake_sek == pytest.approx(8.0)
    assert metrics.tier_hits == {2: 1}


def test_legs_from_predictions_orders_numerically_and_respects_leg_number() -> None:
    # Without leg_number: races 5..11 must NOT sort _10/_11 before _5.
    rows = [
        {
            "race_id": f"2026-11-28_5_{num}",
            "start_number": 1,
            "scratched": False,
            "predicted_prob": 1.0,
        }
        for num in (10, 11, 5, 6, 7, 8, 9)
    ]
    legs = legs_from_predictions(pl.DataFrame(rows))
    assert [leg.race_id for leg in legs] == [f"2026-11-28_5_{num}" for num in range(5, 12)]
    assert [leg.leg_number for leg in legs] == [1, 2, 3, 4, 5, 6, 7]

    # With explicit leg_number (e.g. multi-track V86 alternating between tracks):
    v86_rows = [
        {"race_id": "2026-11-25_5_8", "leg_number": 2, "start_number": 1, "predicted_prob": 1.0},
        {"race_id": "2026-11-25_6_7", "leg_number": 1, "start_number": 1, "predicted_prob": 1.0},
        {"race_id": "2026-11-25_6_8", "leg_number": 3, "start_number": 1, "predicted_prob": 1.0},
    ]
    v86_legs = legs_from_predictions(pl.DataFrame(v86_rows))
    assert [leg.race_id for leg in v86_legs] == [
        "2026-11-25_6_7",
        "2026-11-25_5_8",
        "2026-11-25_6_8",
    ]
    assert [leg.leg_number for leg in v86_legs] == [1, 2, 3]


def test_attach_race_order_metadata_orders_multitrack_v86_without_leg_number() -> None:
    starts = pl.DataFrame(
        {
            "race_id": ["2026-12-09_5_7", "2026-12-09_7_6", "2026-12-09_5_8", "2026-12-09_7_7"],
            "leg_number": pl.Series([None, None, None, None], dtype=pl.Int64()),
            "start_number": [1, 1, 1, 1],
            "predicted_prob": [0.5, 0.5, 0.5, 0.5],
        }
    )
    races = pl.DataFrame(
        {
            "race_id": ["2026-12-09_5_7", "2026-12-09_7_6", "2026-12-09_5_8", "2026-12-09_7_7"],
            "leg_number": pl.Series([None, None, None, None], dtype=pl.Int64()),
            "race_number": [7, 6, 8, 7],
            "scheduled_start_time": [
                "2026-12-09T20:41:00",
                "2026-12-09T20:30:00",
                "2026-12-09T21:03:00",
                "2026-12-09T20:52:00",
            ],
        }
    )

    enriched = attach_race_order_metadata(starts, races)
    legs = legs_from_predictions(enriched)
    assert [leg.race_id for leg in legs] == [
        "2026-12-09_7_6",
        "2026-12-09_5_7",
        "2026-12-09_7_7",
        "2026-12-09_5_8",
    ]
    assert [leg.leg_number for leg in legs] == [1, 2, 3, 4]


def _open_legs() -> list[LegDistribution]:
    return [
        _make_leg("r1", 1, [0.45, 0.25, 0.15, 0.10, 0.05]),
        _make_leg("r2", 2, [0.30, 0.25, 0.20, 0.15, 0.10]),
        _make_leg("r3", 3, [0.55, 0.20, 0.15, 0.06, 0.04]),
        _make_leg("r4", 4, [0.28, 0.26, 0.22, 0.14, 0.10]),
    ]


def _rows_of(system: MultiCouponSystem) -> list[tuple[int, ...]]:
    coupons = system.coupons
    return [
        row
        for coupon in coupons
        for row in itertools.product(*(leg.start_numbers for leg in coupon.legs))
    ]


@pytest.mark.parametrize("max_coupons", [2, 5, 40])
def test_multi_coupon_system_is_disjoint_within_budget_and_beats_single_coupon(
    max_coupons: int,
) -> None:
    cfg = GameTypeConfig(name="TEST4", num_legs=4, row_price_sek=1.0, payout_tiers=(4,))
    legs = _open_legs()
    single = optimize_system_exact(legs, cfg, max_stake_sek=30.0)
    multi = optimize_system_multi_coupon(legs, cfg, max_stake_sek=30.0, max_coupons=max_coupons)

    rows = _rows_of(multi)
    assert len(rows) == len(set(rows)) == multi.num_rows
    assert multi.num_rows <= 30
    assert len(multi.coupons) <= max_coupons
    assert multi.expected_hit_prob > single.expected_hit_prob
    assert multi.expected_hit_prob <= top_rows_hit_prob(legs, 30) + 1e-12

    # The claimed probability must equal the summed probability of the actual rows.
    prob_by_leg = [{c.start_number: c.predicted_prob for c in leg.candidates} for leg in legs]
    row_prob = sum(
        math.prod(probs[number] for probs, number in zip(prob_by_leg, row, strict=True))
        for row in rows
    )
    assert multi.expected_hit_prob == pytest.approx(row_prob)


def test_multi_coupon_reaches_top_rows_ceiling_when_coupons_are_unlimited() -> None:
    cfg = GameTypeConfig(name="TEST4", num_legs=4, row_price_sek=1.0, payout_tiers=(4,))
    legs = _open_legs()
    multi = optimize_system_multi_coupon(legs, cfg, max_stake_sek=12.0, max_coupons=12)
    assert multi.expected_hit_prob == pytest.approx(top_rows_hit_prob(legs, 12))


def test_multi_coupon_with_one_coupon_is_the_exact_rectangular_system() -> None:
    cfg = GameTypeConfig(name="TEST4", num_legs=4, row_price_sek=1.0, payout_tiers=(4,))
    legs = _open_legs()
    single = optimize_system_exact(legs, cfg, max_stake_sek=30.0)
    multi = optimize_system_multi_coupon(legs, cfg, max_stake_sek=30.0, max_coupons=1)
    assert multi.coupons == (single,)


def test_multi_coupon_outcome_counts_best_coupon_and_full_hits() -> None:
    cfg = GameTypeConfig(name="TEST4", num_legs=4, row_price_sek=1.0, payout_tiers=(4,))
    legs = _open_legs()
    multi = optimize_system_multi_coupon(legs, cfg, max_stake_sek=30.0, max_coupons=5)
    rows = set(_rows_of(multi))

    covered = next(iter(rows))
    hit = evaluate_system_on_game(
        multi, {leg.race_id: {n} for leg, n in zip(legs, covered, strict=True)}
    )
    assert hit.is_full_hit
    assert hit.num_coupons == len(multi.coupons)

    missed_row = next(row for row in itertools.product(range(1, 6), repeat=4) if row not in rows)
    miss = evaluate_system_on_game(
        multi, {leg.race_id: {n} for leg, n in zip(legs, missed_row, strict=True)}
    )
    assert not miss.is_full_hit
    assert miss.legs_correct < 4


def test_probability_validation_and_normalization() -> None:
    with pytest.raises(ValueError, match="predicted_prob"):
        HorseCandidate(start_number=1, predicted_prob=-0.1)
    with pytest.raises(ValueError, match="predicted_prob"):
        HorseCandidate(start_number=1, predicted_prob=1.2)
    with pytest.raises(ValueError, match="bet_distribution_pct"):
        HorseCandidate(start_number=1, predicted_prob=0.5, bet_distribution_pct=-1.0)

    with pytest.raises(ValueError, match="duplicate start_number"):
        LegDistribution(
            race_id="r1",
            leg_number=1,
            candidates=(
                HorseCandidate(start_number=1, predicted_prob=0.4),
                HorseCandidate(start_number=1, predicted_prob=0.4),
            ),
        )
    with pytest.raises(ValueError, match=r"exceeding 1\.0"):
        LegDistribution(
            race_id="r1",
            leg_number=1,
            candidates=(
                HorseCandidate(start_number=1, predicted_prob=0.7),
                HorseCandidate(start_number=2, predicted_prob=0.5),
            ),
        )

    under = _make_leg("r1", 1, [0.40, 0.20])
    assert not under.is_calibrated()
    norm = under.normalized()
    assert norm.is_calibrated()
    assert norm.prob_sum == pytest.approx(1.0)
    assert norm.candidates[0].predicted_prob == pytest.approx(2.0 / 3.0)


def test_target_prob_raises_value_error_when_budget_below_minimum_and_works_via_build_system() -> (
    None
):
    cfg = GameTypeConfig(name="TEST2", num_legs=2, row_price_sek=1.0, payout_tiers=(2,))
    legs = [
        _make_leg("r1", 1, [0.60, 0.25, 0.15]),
        _make_leg("r2", 2, [0.50, 0.30, 0.20]),
    ]

    with pytest.raises(ValueError, match="minimum valid system"):
        optimize_system_for_target_prob(
            legs, cfg, target_hit_prob=0.5, max_stake_sek=2.0, min_per_leg=2
        )

    via_builder = build_system(legs, cfg, max_stake_sek=10.0, target_hit_prob=0.65)
    assert via_builder.expected_hit_prob >= 0.65
    assert via_builder.num_rows == 4


def test_constraints_locks_exclusions_bankers_and_multi_coupon_min_per_leg() -> None:
    cfg = GameTypeConfig(name="TEST3", num_legs=3, row_price_sek=1.0, payout_tiers=(3, 2))
    legs = [
        _make_leg("r1", 1, [0.75, 0.15, 0.06, 0.04]),
        _make_leg("r2", 2, [0.70, 0.15, 0.10, 0.05]),
        _make_leg("r3", 3, [0.40, 0.30, 0.20, 0.10]),
    ]

    constraints = SystemConstraints(
        locked_horses={1: (4,)},  # force outsider #4 in leg 1
        excluded_horses={2: (1,)},  # exclude favorite #1 in leg 2
        min_bankers=1,
        max_bankers=1,
        num_reserves=2,
    )
    sys = build_system(legs, cfg, max_stake_sek=12.0, strategy="exact", constraints=constraints)
    assert isinstance(sys, type(optimize_system_exact(legs, cfg, max_stake_sek=12.0)))
    assert 4 in sys.legs[0].start_numbers
    assert 1 not in sys.legs[1].start_numbers
    assert 1 not in sys.legs[1].reserve_numbers
    assert sys.num_bankers == 1
    for leg in sys.legs:
        assert not (set(leg.start_numbers) & set(leg.reserve_numbers))

    # Multi-coupon must honour min_per_leg when passed through build_system.
    mc = build_system(legs, cfg, max_stake_sek=24.0, strategy="multi_coupon", min_per_leg=2)
    assert isinstance(mc, MultiCouponSystem)
    for coupon in mc.coupons:
        assert all(leg.num_selected >= 2 for leg in coupon.legs)


def test_ev_objective_prefers_underbet_overlay_over_overbet_favorite() -> None:
    cfg = GameTypeConfig(name="TEST2", num_legs=2, row_price_sek=1.0, payout_tiers=(2,))
    # Horse 1 is heavily overbet (60% bet share vs 40% prob); horse 2 is an overlay (15% vs 35%).
    leg1 = LegDistribution(
        race_id="r1",
        leg_number=1,
        candidates=(
            HorseCandidate(start_number=1, predicted_prob=0.40, bet_distribution_pct=60.0),
            HorseCandidate(start_number=2, predicted_prob=0.35, bet_distribution_pct=15.0),
            HorseCandidate(start_number=3, predicted_prob=0.25, bet_distribution_pct=25.0),
        ),
    )
    leg2 = LegDistribution(
        race_id="r2",
        leg_number=2,
        candidates=(
            HorseCandidate(start_number=1, predicted_prob=0.50, bet_distribution_pct=50.0),
            HorseCandidate(start_number=2, predicted_prob=0.50, bet_distribution_pct=50.0),
        ),
    )

    hit_sys = build_system(
        [leg1, leg2], cfg, max_stake_sek=1.0, strategy="exact", objective="hit_prob"
    )
    ev_sys = build_system(
        [leg1, leg2], cfg, max_stake_sek=1.0, strategy="exact", objective="ev", ev_weight=1.0
    )
    assert isinstance(hit_sys, BettingSystem)
    assert isinstance(ev_sys, BettingSystem)
    assert hit_sys.legs[0].start_numbers == (1,)
    assert ev_sys.legs[0].start_numbers == (2,)
    assert ev_sys.expected_value_index is not None
    assert hit_sys.expected_value_index is not None
    assert ev_sys.expected_value_index > hit_sys.expected_value_index


def test_tiered_objective_and_tier_hit_probabilities_match_bruteforce() -> None:
    cfg = GameTypeConfig(name="TEST3", num_legs=3, row_price_sek=1.0, payout_tiers=(3, 2))
    legs = [
        _make_leg("r1", 1, [0.55, 0.25, 0.20]),
        _make_leg("r2", 2, [0.45, 0.35, 0.20]),
        _make_leg("r3", 3, [0.40, 0.35, 0.25]),
    ]
    weights = {3: 1.0, 2: 0.5}
    tiered = optimize_system_exact(
        legs, cfg, max_stake_sek=6.0, objective="tiered", tier_weights=weights
    )

    # Verify tier_hit_probabilities against brute-force enumeration of win/loss per leg.
    probs = [leg.leg_hit_prob for leg in tiered.legs]
    bf_tiers = {3: 0.0, 2: 0.0}
    for hits in itertools.product((0, 1), repeat=3):
        p = math.prod(probs[i] if hits[i] else (1.0 - probs[i]) for i in range(3))
        if sum(hits) in bf_tiers:
            bf_tiers[sum(hits)] += p
    calc_tiers = tiered.tier_hit_probabilities()
    assert calc_tiers[3] == pytest.approx(bf_tiers[3])
    assert calc_tiers[2] == pytest.approx(bf_tiers[2])

    # Verify tiered optimizer achieves the global maximum weighted tier score within 6 rows.
    best_bf = -1.0
    for shape in itertools.product((1, 2, 3), repeat=3):
        if math.prod(shape) > 6:
            continue
        p_leg = [legs[i].cumulative_prob(shape[i]) for i in range(3)]
        p3 = p_leg[0] * p_leg[1] * p_leg[2]
        p2 = (
            p_leg[0] * p_leg[1] * (1 - p_leg[2])
            + p_leg[0] * (1 - p_leg[1]) * p_leg[2]
            + (1 - p_leg[0]) * p_leg[1] * p_leg[2]
        )
        best_bf = max(best_bf, weights[3] * p3 + weights[2] * p2)
    actual_score = weights[3] * calc_tiers[3] + weights[2] * calc_tiers[2]
    assert actual_score == pytest.approx(best_bf)


def test_multi_coupon_order_invariance_and_exact_tier_rows_and_roi_and_reserves() -> None:
    cfg = GameTypeConfig(name="TEST4", num_legs=4, row_price_sek=1.0, payout_tiers=(4, 3, 2))
    legs = _open_legs()
    reversed_legs = [
        LegDistribution(race_id=leg.race_id, leg_number=idx + 1, candidates=leg.candidates)
        for idx, leg in enumerate(reversed(legs))
    ]
    mc_orig = optimize_system_multi_coupon(legs, cfg, max_stake_sek=25.0, max_coupons=4)
    mc_rev = optimize_system_multi_coupon(reversed_legs, cfg, max_stake_sek=25.0, max_coupons=4)
    # Multi-order evaluation should yield matching hit probability regardless of leg order.
    assert mc_orig.expected_hit_prob == pytest.approx(mc_rev.expected_hit_prob, abs=1e-6)

    # Exact tier row counts on MultiCouponSystem must match brute-force row counting.
    winners = {"r1": {1}, "r2": {2}, "r3": {1}, "r4": {3}}
    payouts = {4: 1000.0, 3: 50.0, 2: 5.0}
    outcome = evaluate_system_on_game(mc_orig, winners, payouts_by_tier=payouts)

    bf_rows = {4: 0, 3: 0, 2: 0}
    for row in _rows_of(mc_orig):
        hits = sum(1 for leg, num in zip(legs, row, strict=True) if num in winners[leg.race_id])
        if hits in bf_rows:
            bf_rows[hits] += 1
    assert outcome.tier_row_hits == bf_rows
    expected_payout = sum(bf_rows[t] * payouts[t] for t in (4, 3, 2))
    assert outcome.payout_sek == pytest.approx(expected_payout)
    assert outcome.net_profit_sek == pytest.approx(expected_payout - mc_orig.stake_sek)

    # Late scratch substitution: if a banker is scratched, reserve #1 steps in.
    banker_sys = optimize_system_exact(legs, cfg, max_stake_sek=1.0)
    assert banker_sys.legs[0].start_numbers == (1,)
    assert banker_sys.legs[0].reserve_numbers == (2, 3)
    scratch_outcome = evaluate_system_on_game(
        banker_sys,
        {"r1": {2}, "r2": {1}, "r3": {1}, "r4": {1}},
        late_scratches={"r1": {1}},
    )
    assert scratch_outcome.is_full_hit
    assert scratch_outcome.tier_row_hits[4] == 1


def test_backtest_computes_roi_when_payouts_provided() -> None:
    cfg = GameTypeConfig(name="V4", num_legs=2, row_price_sek=2.0, payout_tiers=(2,))
    rows = [
        {
            "game_id": "V4_g1",
            "game_type": "V4",
            "race_id": "g1_r1",
            "start_number": 1,
            "scratched": False,
            "predicted_prob": 0.80,
            "bet_distribution_pct": 70.0,
            "is_winner": True,
        },
        {
            "game_id": "V4_g1",
            "game_type": "V4",
            "race_id": "g1_r1",
            "start_number": 2,
            "scratched": False,
            "predicted_prob": 0.20,
            "bet_distribution_pct": 30.0,
            "is_winner": False,
        },
        {
            "game_id": "V4_g1",
            "game_type": "V4",
            "race_id": "g1_r2",
            "start_number": 1,
            "scratched": False,
            "predicted_prob": 0.60,
            "bet_distribution_pct": 60.0,
            "is_winner": True,
        },
        {
            "game_id": "V4_g1",
            "game_type": "V4",
            "race_id": "g1_r2",
            "start_number": 2,
            "scratched": False,
            "predicted_prob": 0.40,
            "bet_distribution_pct": 40.0,
            "is_winner": False,
        },
    ]
    metrics = backtest_system_builder(
        pl.DataFrame(rows),
        cfg,
        max_stake_sek=4.0,
        strategy="exact",
        payouts_by_game={"V4_g1": {2: 10.0}},
    )
    assert metrics.total_tier_row_hits == {2: 1}
    assert metrics.total_payout_sek == pytest.approx(10.0)
    assert metrics.net_profit_sek == pytest.approx(6.0)
    assert metrics.roi == pytest.approx(1.5)


def test_max_rows_for_budget_rejects_non_finite_stakes() -> None:
    cfg = get_game_type_config("V4")
    with pytest.raises(ValueError, match="finite positive"):
        cfg.max_rows_for_budget(float("nan"))
    with pytest.raises(ValueError, match="finite positive"):
        cfg.max_rows_for_budget(float("inf"))


def test_multi_coupon_handles_min_row_and_full_grid_stakes() -> None:
    cfg = GameTypeConfig(name="MINI", num_legs=2, row_price_sek=2.0, payout_tiers=(2,))
    legs = [
        _make_leg("r1", 1, [0.7, 0.3]),
        _make_leg("r2", 2, [0.6, 0.4]),
    ]
    # Single-row budget (2 SEK -> 1 row)
    min_sys = build_system(legs, cfg, max_stake_sek=2.0, strategy="multi_coupon")
    assert min_sys.num_rows == 1
    assert min_sys.stake_sek == pytest.approx(2.0)

    # Full-grid budget (50 SEK >> 4 rows * 2 SEK = 8 SEK)
    full_sys = build_system(legs, cfg, max_stake_sek=50.0, strategy="multi_coupon")
    assert full_sys.num_rows == 4
    assert full_sys.expected_hit_prob == pytest.approx(1.0)
