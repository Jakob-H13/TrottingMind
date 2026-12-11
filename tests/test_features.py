"""Tests for leakage-free feature engineering and configurable lookback windows."""

from __future__ import annotations

import polars as pl
import pytest

from src.features import (
    FEATURE_COLUMNS,
    FeatureConfig,
    RatingConfig,
    build_features,
    feature_columns,
)
from src.features.pipeline import ODDS_FEATURES


def _sample_multi_day_starts() -> pl.DataFrame:
    return pl.DataFrame(
        [
            # Day 1 (2025-10-01): horse 100 wins
            {
                "race_id": "2025-10-01_14_1",
                "race_date": "2025-10-01",
                "start_number": 1,
                "post_position": 1,
                "distance": 2140,
                "scratched": False,
                "horse_id": 100,
                "horse_age": 4,
                "horse_money_sek": 200000,
                "horse_record_seconds": 73.0,
                "front_shoe": False,
                "front_shoe_changed": True,
                "back_shoe": True,
                "back_shoe_changed": False,
                "sulky_type_code": "AM",
                "sulky_type_changed": False,
                "driver_id": 10,
                "trainer_id": 20,
                "win_odds": 2.5,
                "bet_distribution_pct": 45.0,
                "place": 1,
                "km_time_seconds": 72.5,
                "galloped": False,
                "is_winner": True,
            },
            {
                "race_id": "2025-10-01_14_1",
                "race_date": "2025-10-01",
                "start_number": 2,
                "post_position": 2,
                "distance": 2160,
                "scratched": False,
                "horse_id": 200,
                "horse_age": 5,
                "horse_money_sek": 400000,
                "horse_record_seconds": 74.0,
                "front_shoe": True,
                "front_shoe_changed": False,
                "back_shoe": True,
                "back_shoe_changed": False,
                "sulky_type_code": "VA",
                "sulky_type_changed": False,
                "driver_id": 11,
                "trainer_id": 21,
                "win_odds": 4.0,
                "bet_distribution_pct": 25.0,
                "place": 2,
                "km_time_seconds": 73.1,
                "galloped": False,
                "is_winner": False,
            },
            # Day 2 (2025-10-20): horse 100 runs again (loses, gallops)
            {
                "race_id": "2025-10-20_14_1",
                "race_date": "2025-10-20",
                "start_number": 1,
                "post_position": 3,
                "distance": 2140,
                "scratched": False,
                "horse_id": 100,
                "horse_age": 4,
                "horse_money_sek": 300000,
                "horse_record_seconds": 72.5,
                "front_shoe": False,
                "front_shoe_changed": False,
                "back_shoe": False,
                "back_shoe_changed": True,
                "sulky_type_code": "AM",
                "sulky_type_changed": False,
                "driver_id": 10,
                "trainer_id": 20,
                "win_odds": 3.0,
                "bet_distribution_pct": 35.0,
                "place": 0,
                "km_time_seconds": None,
                "galloped": True,
                "is_winner": False,
            },
            # Day 3 (2025-11-15): horse 100 runs a third time
            {
                "race_id": "2025-11-15_14_1",
                "race_date": "2025-11-15",
                "start_number": 1,
                "post_position": 2,
                "distance": 2140,
                "scratched": False,
                "horse_id": 100,
                "horse_age": 4,
                "horse_money_sek": 300000,
                "horse_record_seconds": 72.5,
                "front_shoe": False,
                "front_shoe_changed": False,
                "back_shoe": False,
                "back_shoe_changed": False,
                "sulky_type_code": "AM",
                "sulky_type_changed": False,
                "driver_id": 10,
                "trainer_id": 20,
                "win_odds": 2.2,
                "bet_distribution_pct": 50.0,
                "place": 1,
                "km_time_seconds": 72.0,
                "galloped": False,
                "is_winner": True,
            },
        ]
    )


def test_build_features_has_zero_future_or_same_day_leakage() -> None:
    base = _sample_multi_day_starts()
    feats_base = build_features(base)

    # Flip outcomes on Day 2 and Day 3: Day 1 and Day 2 pre-race features for Day 1/Day 2
    # must remain identical (Day 2's own flipped result cannot leak into Day 2's features!).
    mutated = base.with_columns(
        pl.when(pl.col("race_date") >= "2025-10-20")
        .then(~pl.col("is_winner"))
        .otherwise(pl.col("is_winner"))
        .alias("is_winner"),
        pl.when(pl.col("race_date") >= "2025-10-20")
        .then(pl.lit(1))
        .otherwise(pl.col("place"))
        .alias("place"),
        pl.when(pl.col("race_date") >= "2025-10-20")
        .then(pl.lit(False))
        .otherwise(pl.col("galloped"))
        .alias("galloped"),
    )
    feats_mutated = build_features(mutated)

    for day in ("2025-10-01", "2025-10-20"):
        a = feats_base.filter(pl.col("race_date") == day).select(list(FEATURE_COLUMNS))
        b = feats_mutated.filter(pl.col("race_date") == day).select(list(FEATURE_COLUMNS))
        assert a.equals(b), f"Feature leakage detected on {day}"


def test_configurable_lookback_windows_change_historical_features() -> None:
    df = _sample_multi_day_starts()

    # 30-day lookback on 2025-11-15: only 2025-10-20 (26 days ago) is in window (1 start).
    short_window = build_features(df, config=FeatureConfig(horse_lookback_days=30))
    # 60-day lookback on 2025-11-15: both 2025-10-01 and 2025-10-20 are in window (2 starts).
    long_window = build_features(df, config=FeatureConfig(horse_lookback_days=60))

    short_row = short_window.filter(pl.col("race_date") == "2025-11-15").to_dicts()[0]
    long_row = long_window.filter(pl.col("race_date") == "2025-11-15").to_dicts()[0]

    assert short_row["feat_horse_prior_starts"] == pytest.approx(1.0)
    assert long_row["feat_horse_prior_starts"] == pytest.approx(2.0)
    assert long_row["feat_horse_win_rate"] > short_row["feat_horse_win_rate"]
    assert short_row["feat_days_since_last_race"] == pytest.approx(26.0)


def test_prerace_equipment_and_distance_handicap_features() -> None:
    df = _sample_multi_day_starts()
    feats = build_features(df)
    day1 = feats.filter(pl.col("race_date") == "2025-10-01").sort("start_number").to_dicts()

    assert day1[0]["feat_distance_handicap"] == pytest.approx(0.0)
    assert day1[1]["feat_distance_handicap"] == pytest.approx(20.0)
    assert day1[0]["feat_barefoot_front"] == pytest.approx(1.0)
    assert day1[0]["feat_shoe_changed"] == pytest.approx(1.0)
    assert day1[0]["feat_american_sulky"] == pytest.approx(1.0)
    assert day1[1]["feat_american_sulky"] == pytest.approx(0.0)


def test_build_features_falls_back_to_final_odds_when_win_odds_null() -> None:
    df = _sample_multi_day_starts().filter(pl.col("race_date") == "2025-10-01")
    with_win = build_features(df)
    with_final_only = build_features(
        df.with_columns(
            pl.col("win_odds").alias("final_odds"),
            pl.lit(None, dtype=pl.Float64()).alias("win_odds"),
        )
    )
    assert with_final_only["feat_log_implied_prob"].to_list() == pytest.approx(
        with_win["feat_log_implied_prob"].to_list()
    )


def test_history_follows_horse_by_name_when_id_is_missing() -> None:
    base = _sample_multi_day_starts().with_columns(pl.lit("Alpha").alias("horse_name"))
    # Foreign race cards omit IDs; the horse must keep its history through its name.
    without_id = base.with_columns(
        pl.when(pl.col("race_date") == "2025-11-15")
        .then(None)
        .otherwise(pl.col("horse_id"))
        .alias("horse_id"),
        pl.when(pl.col("race_date") == "2025-11-15")
        .then(pl.lit("ALPHA "))
        .otherwise(pl.col("horse_name"))
        .alias("horse_name"),
    )

    cols = ["feat_horse_prior_starts", "feat_horse_win_rate", "feat_days_since_last_race"]
    expected = build_features(base).filter(pl.col("race_date") == "2025-11-15").select(cols)
    actual = build_features(without_id).filter(pl.col("race_date") == "2025-11-15").select(cols)
    assert actual.equals(expected)
    assert actual["feat_horse_prior_starts"].to_list() == [2.0]


def test_unknown_values_stay_null_and_relative_features_center_on_race() -> None:
    feats = build_features(_sample_multi_day_starts())
    day1 = feats.filter(pl.col("race_date") == "2025-10-01").sort("start_number")

    # No ATG statistics and no earlier starts: unknown, not a made-up default.
    assert day1["feat_life_win_rate"].to_list() == [None, None]
    assert day1["feat_days_since_last_race"].to_list() == [None, None]
    assert day1["feat_log_horse_money_rel"].sum() == pytest.approx(0.0)
    assert day1["feat_log_horse_money_rel"][0] < 0.0 < day1["feat_log_horse_money_rel"][1]


def test_bet_distribution_floor_keeps_zero_percent_horses_alive() -> None:
    df = (
        _sample_multi_day_starts()
        .filter(pl.col("race_date") == "2025-10-01")
        .with_columns(
            pl.when(pl.col("start_number") == 2)
            .then(0.0)
            .otherwise(pl.col("bet_distribution_pct"))
            .alias("bet_distribution_pct")
        )
    )
    log_probs = build_features(df).sort("start_number")["feat_log_bet_dist_prob"]
    assert log_probs.is_finite().all()
    assert log_probs.exp().sum() == pytest.approx(1.0)


def test_pre_deadline_feature_set_excludes_win_odds_inside_pool_races() -> None:
    pre_deadline = feature_columns("bet_distribution")
    assert not set(ODDS_FEATURES) & set(pre_deadline)

    df = _sample_multi_day_starts()
    doubled_odds = df.with_columns(
        pl.when(pl.col("start_number") == 1)
        .then(pl.col("win_odds") * 4.0)
        .otherwise(pl.col("win_odds"))
        .alias("win_odds")
    )
    # Every race here has a bet distribution, so same-race win odds must not matter.
    same_race = [
        c for c in pre_deadline if c in ("feat_log_bet_dist_prob", "feat_log_odds_prob_no_pool")
    ] + ["feat_log_crowd_fav_ratio"]
    day1 = pl.col("race_date") == "2025-10-01"
    assert (
        build_features(df)
        .filter(day1)
        .select(same_race)
        .equals(build_features(doubled_odds).filter(day1).select(same_race))
    )


def test_domain_context_track_post_and_gallop_country_filtering() -> None:
    base = _sample_multi_day_starts()
    races = pl.DataFrame(
        [
            {
                "race_id": "2025-10-01_14_1",
                "track_id": 14,
                "track_country": "SE",
                "track_condition": "dead",
                "race_name": "Kallblodslopp - Ston",
                "start_method": "auto",
            },
            {
                "race_id": "2025-10-20_14_1",
                "track_id": 14,
                "track_country": "FR",
                "track_condition": "light",
                "race_name": "Prix de Vincennes",
                "start_method": "auto",
            },
            {
                "race_id": "2025-11-15_14_1",
                "track_id": 14,
                "track_country": "SE",
                "track_condition": "light",
                "race_name": "V85-1",
                "start_method": "auto",
            },
        ]
    )
    # Horse 100 gallops in SE (day 1), then races in FR (day 2, where gallops are unreported).
    df = base.with_columns(
        pl.when((pl.col("race_date") == "2025-10-01") & (pl.col("horse_id") == 100))
        .then(True)
        .otherwise(False)
        .alias("galloped")
    )
    feats = build_features(df, races)

    day1 = feats.filter(pl.col("race_date") == "2025-10-01").sort("start_number")
    assert day1["feat_is_coldblood"].to_list() == [1.0, 1.0]
    assert day1["feat_is_mare_race"].to_list() == [1.0, 1.0]
    assert day1["feat_track_heavy_or_dead"].to_list() == [1.0, 1.0]
    assert day1["feat_is_se"].to_list() == [1.0, 1.0]
    assert day1["feat_is_fr"].to_list() == [0.0, 0.0]

    # Day 2 (FR) must not dilute horse 100's gallop rate on Day 3 (SE).
    day2_h100 = feats.filter((pl.col("race_date") == "2025-10-20") & (pl.col("horse_id") == 100))
    day3_h100 = feats.filter((pl.col("race_date") == "2025-11-15") & (pl.col("horse_id") == 100))
    assert day3_h100["feat_horse_gallop_rate"][0] == pytest.approx(
        day2_h100["feat_horse_gallop_rate"][0]
    )
    # Track-post win rate updates strictly after prior days (post 2 lost on day 1).
    assert day3_h100["feat_track_post_win_rate"][0] < day1["feat_track_post_win_rate"][0]


def test_elo_rating_is_zero_mean_without_inflation() -> None:
    # Four horses finish in alternating orders across two days; mean Elo must stay ~0.
    rows = []
    for day, order in [("2025-10-01", [1, 2, 3, 4]), ("2025-10-10", [4, 3, 2, 1])]:
        for idx, hid in enumerate(order, start=1):
            rows.append(
                {
                    "race_id": f"{day}_14_1",
                    "race_date": day,
                    "start_number": idx,
                    "post_position": idx,
                    "distance": 2140,
                    "scratched": False,
                    "horse_id": hid,
                    "driver_id": hid,
                    "trainer_id": hid,
                    "place": idx,
                    "finish_order": idx,
                    "km_time_seconds": 73.0 + idx * 0.2,
                    "galloped": False,
                    "is_winner": idx == 1,
                }
            )
    # Add Day 3 to inspect post-Day-2 ratings.
    for idx, hid in enumerate([1, 2, 3, 4], start=1):
        rows.append(
            {
                "race_id": "2025-10-20_14_1",
                "race_date": "2025-10-20",
                "start_number": idx,
                "post_position": idx,
                "distance": 2140,
                "scratched": False,
                "horse_id": hid,
                "driver_id": hid,
                "trainer_id": hid,
                "place": None,
                "finish_order": None,
                "km_time_seconds": None,
                "galloped": None,
                "is_winner": None,
            }
        )
    feats = build_features(pl.DataFrame(rows))
    day2_mean = feats.filter(pl.col("race_date") == "2025-10-10")["feat_horse_elo_rating"].mean()
    day3_mean = feats.filter(pl.col("race_date") == "2025-10-20")["feat_horse_elo_rating"].mean()
    assert day2_mean == pytest.approx(0.0, abs=1e-6)
    assert day3_mean == pytest.approx(0.0, abs=1e-2)


def test_coldblood_and_warmblood_use_separate_track_baselines() -> None:
    rows = [
        # Day 1: coldblood race at track 14 with slow km times (~89s)
        {
            "race_id": "2025-10-01_14_1",
            "race_date": "2025-10-01",
            "start_number": 1,
            "post_position": 1,
            "distance": 2140,
            "scratched": False,
            "horse_id": 1,
            "place": 1,
            "finish_order": 1,
            "km_time_seconds": 89.0,
            "galloped": False,
            "is_winner": True,
        },
        {
            "race_id": "2025-10-01_14_1",
            "race_date": "2025-10-01",
            "start_number": 2,
            "post_position": 2,
            "distance": 2140,
            "scratched": False,
            "horse_id": 2,
            "place": 2,
            "finish_order": 2,
            "km_time_seconds": 90.0,
            "galloped": False,
            "is_winner": False,
        },
        # Day 2: warmblood race at the same track 14 (~74s)
        {
            "race_id": "2025-10-10_14_1",
            "race_date": "2025-10-10",
            "start_number": 1,
            "post_position": 1,
            "distance": 2140,
            "scratched": False,
            "horse_id": 10,
            "place": 1,
            "finish_order": 1,
            "km_time_seconds": 74.0,
            "galloped": False,
            "is_winner": True,
        },
        {
            "race_id": "2025-10-10_14_1",
            "race_date": "2025-10-10",
            "start_number": 2,
            "post_position": 2,
            "distance": 2140,
            "scratched": False,
            "horse_id": 11,
            "place": 2,
            "finish_order": 2,
            "km_time_seconds": 75.0,
            "galloped": False,
            "is_winner": False,
        },
        # Day 3: horse 10 runs again — check its time rating was not shifted by the coldblood race.
        {
            "race_id": "2025-10-20_14_1",
            "race_date": "2025-10-20",
            "start_number": 1,
            "post_position": 1,
            "distance": 2140,
            "scratched": False,
            "horse_id": 10,
            "place": None,
            "finish_order": None,
            "km_time_seconds": None,
            "galloped": None,
            "is_winner": None,
        },
    ]
    races = pl.DataFrame(
        [
            {
                "race_id": "2025-10-01_14_1",
                "track_id": 14,
                "track_condition": "light",
                "race_name": "Kallblodslopp",
                "start_method": "auto",
            },
            {
                "race_id": "2025-10-10_14_1",
                "track_id": 14,
                "track_condition": "light",
                "race_name": "Varmblodslopp",
                "start_method": "auto",
            },
            {
                "race_id": "2025-10-20_14_1",
                "track_id": 14,
                "track_condition": "light",
                "race_name": "Varmblodslopp",
                "start_method": "auto",
            },
        ]
    )
    with_coldblood = build_features(pl.DataFrame(rows), races)
    without_coldblood = build_features(
        pl.DataFrame(rows[2:]), races.filter(pl.col("race_id") != "2025-10-01_14_1")
    )
    r_with = with_coldblood.filter(pl.col("race_date") == "2025-10-20")["feat_horse_time_rating"][0]
    r_without = without_coldblood.filter(pl.col("race_date") == "2025-10-20")[
        "feat_horse_time_rating"
    ][0]
    assert r_with == pytest.approx(r_without)


def test_conv_km_time_excludes_gallops_and_unreported_equipment_stays_null() -> None:
    df = _sample_multi_day_starts().with_columns(
        # Give Day 2 (where horse 100 galloped) a slow distorted km_time.
        pl.when((pl.col("race_date") == "2025-10-20") & (pl.col("horse_id") == 100))
        .then(85.0)
        .otherwise(pl.col("km_time_seconds"))
        .alias("km_time_seconds"),
        pl.when(pl.col("race_date") == "2025-11-15")
        .then(False)
        .otherwise(True)
        .alias("shoes_reported"),
        pl.when(pl.col("race_date") == "2025-11-15")
        .then(False)
        .otherwise(True)
        .alias("sulky_reported"),
    )
    feats = build_features(df)
    day3 = feats.filter(pl.col("race_date") == "2025-11-15").to_dicts()[0]

    # Day 2's 85.0s galloped run must be ignored; conv_km_time equals Day 1's 72.5s (volte -> -0.6).
    assert day3["feat_conv_km_time"] == pytest.approx(72.5 - 0.6)
    assert day3["feat_galloped_last_race"] == pytest.approx(1.0)
    assert day3["feat_barefoot_front"] is None
    assert day3["feat_barefoot_back"] is None
    assert day3["feat_shoe_changed"] is None
    assert day3["feat_american_sulky"] is None
    assert day3["feat_sulky_changed"] is None


def test_new_domain_features_and_configurable_rating_config() -> None:
    base = _sample_multi_day_starts().with_columns(
        pl.lit("A-tränare: träna, köra").alias("driver_license"),
        pl.lit(14).alias("trainer_home_track_id"),
        pl.when(pl.col("race_date") == "2025-10-20")
        .then(True)
        .otherwise(False)
        .alias("disqualified"),
        pl.lit("V75").alias("game_type"),
    )
    races = pl.DataFrame(
        [
            {
                "race_id": "2025-10-01_14_1",
                "track_id": 14,
                "track_country": "SE",
                "start_method": "volte",
                "first_prize_sek": 50_000,
                "max_money_sek": 400_000,
            },
            {
                "race_id": "2025-10-20_14_1",
                "track_id": 14,
                "track_country": "SE",
                "start_method": "volte",
                "first_prize_sek": 100_000,
                "max_money_sek": 400_000,
            },
            {
                "race_id": "2025-11-15_14_1",
                "track_id": 14,
                "track_country": "SE",
                "start_method": "volte",
                "first_prize_sek": 200_000,
                "max_money_sek": 400_000,
            },
        ]
    )
    feats = build_features(base, races)
    day3 = feats.filter(pl.col("race_date") == "2025-11-15").to_dicts()[0]

    assert day3["feat_is_major_pool"] == pytest.approx(1.0)
    assert day3["feat_trainer_home_track"] == pytest.approx(1.0)
    assert day3["feat_driver_is_pro"] == pytest.approx(1.0)
    assert day3["feat_money_to_prop_limit"] == pytest.approx(300_000 / 400_000)
    assert day3["feat_class_change_log_prize"] > 0.0
    assert day3["feat_driver_horse_starts"] == pytest.approx(2.0)
    assert day3["feat_horse_dq_rate"] > FeatureConfig().default_dq_prior

    # Passing a custom RatingConfig must change the computed ratings.
    custom = build_features(base, races, rating_config=RatingConfig(horse_elo_init_rd=2.5))
    assert custom.filter(pl.col("race_date") == "2025-10-01")["feat_horse_elo_rd"][
        0
    ] == pytest.approx(2.5)
