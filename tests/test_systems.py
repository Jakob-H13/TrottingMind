"""Tests for multi-race betting system configuration, optimizers, and evaluation."""

from __future__ import annotations

import polars as pl
import pytest

from src.systems import (
    GameTypeConfig,
    HorseCandidate,
    LegDistribution,
    attach_race_order_metadata,
    backtest_system_builder,
    get_game_type_config,
    legs_from_predictions,
    optimize_system_exact,
    optimize_system_for_target_prob,
    optimize_system_greedy,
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
