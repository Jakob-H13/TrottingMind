"""Tests for distance- and handicap-converted TimeHandicapModel."""

from __future__ import annotations

import polars as pl
import pytest

from src.data.schemas import RaceData
from src.data.storage import flatten_race_to_frames
from src.features import build_features
from src.features.pipeline import distance_to_2140_offset, handicap_penalty_per_20m
from src.models import TimeHandicapModel, TimeModelConfig, create_ranking_model


def test_distance_and_handicap_conversion_rules() -> None:
    assert distance_to_2140_offset(1640.0) == pytest.approx(1.5)
    assert distance_to_2140_offset(2140.0) == pytest.approx(0.0)
    assert distance_to_2140_offset(2640.0) == pytest.approx(-1.0)
    assert distance_to_2140_offset(3140.0) == pytest.approx(-1.5)

    assert handicap_penalty_per_20m(1640.0) == pytest.approx(0.9)
    assert handicap_penalty_per_20m(2140.0) == pytest.approx(0.7)
    assert handicap_penalty_per_20m(2640.0) == pytest.approx(0.6)
    assert handicap_penalty_per_20m(3140.0) == pytest.approx(0.5)


def test_time_handicap_model_applies_conversions_and_deductions() -> None:
    # Day 1 gives two horses identical raw km-times, but Horse 1 ran 2640m (faster when
    # converted to 2140m!) and switches to barefoot all-around + new trainer on Day 2.
    raw = pl.DataFrame(
        [
            {
                "race_id": "2026-05-01_5_1",
                "race_date": "2026-05-01",
                "start_number": 1,
                "post_position": 2,
                "distance": 2640,
                "start_method": "auto",
                "scratched": False,
                "horse_id": 1,
                "horse_name": "Stayer",
                "horse_sex": "gelding",
                "horse_money_sek": 400_000,
                "horse_life_wins": 8,
                "horse_start_points": 1200,
                "horse_record_seconds": 73.0,
                "front_shoe": True,
                "back_shoe": True,
                "driver_id": 10,
                "trainer_id": 100,
                "bet_distribution_pct": 30.0,
                "win_odds": 3.0,
                "place": 1,
                "finish_order": 1,
                "km_time_seconds": 74.0,
                "galloped": False,
                "is_winner": True,
            },
            {
                "race_id": "2026-05-01_5_2",
                "race_date": "2026-05-01",
                "start_number": 1,
                "post_position": 2,
                "distance": 1640,
                "start_method": "auto",
                "scratched": False,
                "horse_id": 2,
                "horse_name": "Sprinter",
                "horse_sex": "gelding",
                "horse_money_sek": 400_000,
                "horse_life_wins": 3,
                "horse_start_points": 400,
                "horse_record_seconds": 73.0,
                "front_shoe": True,
                "back_shoe": True,
                "driver_id": 11,
                "trainer_id": 200,
                "bet_distribution_pct": 30.0,
                "win_odds": 3.0,
                "place": 4,
                "finish_order": 4,
                "km_time_seconds": 74.0,
                "galloped": False,
                "is_winner": False,
            },
            # Day 2: they meet over 2140m auto
            {
                "race_id": "2026-05-15_5_1",
                "race_date": "2026-05-15",
                "start_number": 1,
                "post_position": 4,
                "distance": 2140,
                "start_method": "auto",
                "scratched": False,
                "horse_id": 1,
                "horse_name": "Stayer",
                "horse_sex": "gelding",
                "horse_money_sek": 500_000,
                "horse_life_wins": 9,
                "horse_start_points": 1500,
                "horse_record_seconds": 73.0,
                "front_shoe": False,
                "back_shoe": False,
                "driver_id": 10,
                "trainer_id": 101,  # new trainer
                "bet_distribution_pct": 20.0,
                "win_odds": 5.0,
                "place": None,
                "finish_order": None,
                "km_time_seconds": None,
                "galloped": None,
                "is_winner": None,
            },
            {
                "race_id": "2026-05-15_5_1",
                "race_date": "2026-05-15",
                "start_number": 2,
                "post_position": 10,
                "distance": 2140,
                "start_method": "auto",
                "scratched": False,
                "horse_id": 2,
                "horse_name": "Sprinter",
                "horse_sex": "gelding",
                "horse_money_sek": 400_000,
                "horse_life_wins": 3,
                "horse_start_points": 400,
                "horse_record_seconds": 73.0,
                "front_shoe": True,
                "back_shoe": True,
                "driver_id": 11,
                "trainer_id": 200,
                "bet_distribution_pct": 50.0,
                "win_odds": 2.0,
                "place": None,
                "finish_order": None,
                "km_time_seconds": None,
                "galloped": None,
                "is_winner": None,
            },
            {
                "race_id": "2026-05-15_5_1",
                "race_date": "2026-05-15",
                "start_number": 3,
                "post_position": 3,
                "distance": 2140,
                "start_method": "auto",
                "scratched": True,
                "horse_id": 3,
                "horse_name": "Scratched",
                "horse_sex": "mare",
                "horse_money_sek": 100_000,
                "horse_life_wins": 1,
                "horse_start_points": 100,
                "horse_record_seconds": 75.0,
                "front_shoe": True,
                "back_shoe": True,
                "driver_id": 12,
                "trainer_id": 300,
                "bet_distribution_pct": 0.0,
                "win_odds": None,
                "place": None,
                "finish_order": None,
                "km_time_seconds": None,
                "galloped": None,
                "is_winner": None,
            },
        ]
    )

    featured = build_features(raw)
    day2 = featured.filter(pl.col("race_date") == "2026-05-15").sort("start_number")
    assert day2["feat_first_barefoot_all"].to_list() == [1.0, 0.0, 0.0]
    assert day2["feat_trainer_changed"].to_list() == [1.0, 0.0, 0.0]
    assert day2["feat_won_last_race"].to_list() == [1.0, 0.0, 0.0]
    # 74.0 at 2640m -> 73.0 at 2140m; 74.0 at 1640m -> 75.5 at 2140m
    assert day2["feat_conv_km_time"][0] == pytest.approx(73.0)
    assert day2["feat_conv_km_time"][1] == pytest.approx(75.5)

    model = TimeHandicapModel(config=TimeModelConfig())
    preds = model.fit(featured.filter(pl.col("race_date") == "2026-05-01")).predict_proba(day2)
    rows = preds.sort("start_number").to_dicts()

    assert rows[0]["predicted_rank"] == 1
    assert rows[0]["adjusted_km_time"] < rows[1]["adjusted_km_time"]
    assert rows[0]["predicted_prob"] > rows[1]["predicted_prob"]
    assert rows[2]["predicted_prob"] == pytest.approx(0.0)
    assert rows[2]["predicted_rank"] is None
    assert sum(r["predicted_prob"] for r in rows) == pytest.approx(1.0)


def test_time_handicap_registered_and_extracts_start_points() -> None:
    model = create_ranking_model("time_handicap")
    assert isinstance(model, TimeHandicapModel)

    race = RaceData.model_validate(
        {
            "id": "2026-05-01_5_1",
            "date": "2026-05-01",
            "number": 1,
            "distance": 2140,
            "startMethod": "auto",
            "starts": [
                {
                    "number": 1,
                    "distance": 2140,
                    "horse": {
                        "id": 1,
                        "name": "Alpha",
                        "statistics": {"life": {"starts": 10, "startPoints": 1450}},
                    },
                }
            ],
        }
    )
    _, starts = flatten_race_to_frames(race)
    assert starts["horse_start_points"].to_list() == [1450]
