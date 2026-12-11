"""Tests for baseline ranking models, evaluation metrics, and chronological backtesting."""

from __future__ import annotations

import math
from datetime import date

import polars as pl
import pytest

from src.models import (
    BetDistributionBaseline,
    MarketOddsBaseline,
    SplitConfig,
    UniformBaseline,
    chronological_split,
    compare_models,
    evaluate_predictions,
    run_backtest,
)


def _make_starts_frame() -> pl.DataFrame:
    """Create a small multi-day dataset with clear favorites, outsiders, and a scratching."""
    rows = [
        # Day 1 (train): race_1
        {
            "race_id": "2025-11-01_14_1",
            "game_type": "V85",
            "race_date": "2025-11-01",
            "start_number": 1,
            "scratched": False,
            "win_odds": 2.0,
            "bet_distribution_pct": 50.0,
            "is_winner": True,
        },
        {
            "race_id": "2025-11-01_14_1",
            "game_type": "V85",
            "race_date": "2025-11-01",
            "start_number": 2,
            "scratched": False,
            "win_odds": 4.0,
            "bet_distribution_pct": 30.0,
            "is_winner": False,
        },
        # Day 10 (train): race_2
        {
            "race_id": "2025-11-10_14_1",
            "game_type": "V85",
            "race_date": "2025-11-10",
            "start_number": 1,
            "scratched": False,
            "win_odds": 2.5,
            "bet_distribution_pct": 40.0,
            "is_winner": True,
        },
        {
            "race_id": "2025-11-10_14_1",
            "game_type": "V85",
            "race_date": "2025-11-10",
            "start_number": 2,
            "scratched": False,
            "win_odds": 5.0,
            "bet_distribution_pct": 20.0,
            "is_winner": False,
        },
        # Day 15 (validation): race_3 — favorite wins, horse 4 scratched
        {
            "race_id": "2025-11-15_14_1",
            "game_type": "V85",
            "race_date": "2025-11-15",
            "start_number": 1,
            "scratched": False,
            "win_odds": 2.0,
            "bet_distribution_pct": 50.0,
            "is_winner": True,
        },
        {
            "race_id": "2025-11-15_14_1",
            "game_type": "V85",
            "race_date": "2025-11-15",
            "start_number": 2,
            "scratched": False,
            "win_odds": 4.0,
            "bet_distribution_pct": 30.0,
            "is_winner": False,
        },
        {
            "race_id": "2025-11-15_14_1",
            "game_type": "V85",
            "race_date": "2025-11-15",
            "start_number": 3,
            "scratched": False,
            "win_odds": 10.0,
            "bet_distribution_pct": 20.0,
            "is_winner": False,
        },
        {
            "race_id": "2025-11-15_14_1",
            "game_type": "V85",
            "race_date": "2025-11-15",
            "start_number": 4,
            "scratched": True,
            "win_odds": None,
            "bet_distribution_pct": 5.0,
            "is_winner": False,
        },
        # Day 16 (validation): race_4 — non-pool race (no bet_distribution_pct), 2nd choice wins
        {
            "race_id": "2025-11-16_14_2",
            "game_type": None,
            "race_date": "2025-11-16",
            "start_number": 1,
            "scratched": False,
            "win_odds": 2.0,
            "bet_distribution_pct": None,
            "is_winner": False,
        },
        {
            "race_id": "2025-11-16_14_2",
            "game_type": None,
            "race_date": "2025-11-16",
            "start_number": 2,
            "scratched": False,
            "win_odds": 4.0,
            "bet_distribution_pct": None,
            "is_winner": True,
        },
        {
            "race_id": "2025-11-16_14_2",
            "game_type": None,
            "race_date": "2025-11-16",
            "start_number": 3,
            "scratched": False,
            "win_odds": 10.0,
            "bet_distribution_pct": None,
            "is_winner": False,
        },
        # Day 20 (test): race_5
        {
            "race_id": "2025-11-20_14_1",
            "game_type": "V86",
            "race_date": "2025-11-20",
            "start_number": 1,
            "scratched": False,
            "win_odds": 3.0,
            "bet_distribution_pct": 45.0,
            "is_winner": True,
        },
        {
            "race_id": "2025-11-20_14_1",
            "game_type": "V86",
            "race_date": "2025-11-20",
            "start_number": 2,
            "scratched": False,
            "win_odds": 6.0,
            "bet_distribution_pct": 25.0,
            "is_winner": False,
        },
    ]
    return pl.DataFrame(rows)


def test_market_odds_baseline_normalizes_and_excludes_scratched() -> None:
    df = _make_starts_frame().filter(pl.col("race_id") == "2025-11-15_14_1")
    preds = MarketOddsBaseline().fit(df).predict_proba(df)

    active = preds.filter(~pl.col("scratched"))
    scratched = preds.filter(pl.col("scratched"))

    assert active["predicted_prob"].sum() == pytest.approx(1.0)
    assert scratched["predicted_prob"].to_list() == [0.0]
    assert scratched["predicted_rank"].to_list() == [None]

    # Implied weights: 0.5, 0.25, 0.1 -> sum 0.85
    probs = dict(
        zip(active["start_number"].to_list(), active["predicted_prob"].to_list(), strict=True)
    )
    ranks = dict(
        zip(active["start_number"].to_list(), active["predicted_rank"].to_list(), strict=True)
    )
    assert probs[1] == pytest.approx(0.5 / 0.85)
    assert probs[2] == pytest.approx(0.25 / 0.85)
    assert probs[3] == pytest.approx(0.1 / 0.85)
    assert ranks == {1: 1, 2: 2, 3: 3}


def test_bet_distribution_falls_back_to_odds_for_non_pool_races() -> None:
    df = _make_starts_frame().filter(pl.col("race_id") == "2025-11-16_14_2")
    preds = BetDistributionBaseline().fit(df).predict_proba(df)

    # Should match MarketOddsBaseline because bet_distribution_pct is null in this race.
    odds_preds = MarketOddsBaseline().fit(df).predict_proba(df)
    assert preds["predicted_prob"].to_list() == pytest.approx(
        odds_preds["predicted_prob"].to_list()
    )


def test_evaluate_predictions_computes_exact_ranking_and_prob_metrics() -> None:
    df = _make_starts_frame().filter(pl.col("race_date").is_in(["2025-11-15", "2025-11-16"]))
    preds = MarketOddsBaseline().fit(df).predict_proba(df)
    metrics = evaluate_predictions(preds, model_name="market_odds", top_k=(1, 2, 3))

    assert metrics.num_races == 2
    assert metrics.num_starts == 6  # excludes the scratched horse
    assert metrics.mean_winner_rank == pytest.approx(1.5)  # ranks 1 and 2
    assert metrics.median_winner_rank == pytest.approx(1.5)
    assert metrics.top_k_hit_rates == {1: 0.5, 2: 1.0, 3: 1.0}

    expected_log_loss = -(math.log(0.5 / 0.85) + math.log(0.25 / 0.85)) / 2.0
    assert metrics.race_log_loss == pytest.approx(expected_log_loss)
    assert 0.0 <= metrics.brier_score <= 1.0
    assert 0.0 <= metrics.expected_calibration_error <= 1.0


def test_chronological_split_enforces_strict_dates_and_lookback() -> None:
    df = _make_starts_frame()
    split = chronological_split(
        df,
        SplitConfig(
            train_end_date=date(2025, 11, 10),
            val_end_date=date(2025, 11, 16),
            lookback_days=7,
        ),
    )

    # 2025-11-01 is outside the 7-day lookback window (2025-11-03 < date <= 2025-11-10).
    assert split.train["race_date"].unique().to_list() == ["2025-11-10"]
    assert sorted(split.validation["race_date"].unique().to_list()) == ["2025-11-15", "2025-11-16"]
    assert split.test["race_date"].unique().to_list() == ["2025-11-20"]


def test_run_backtest_rejects_temporal_leakage() -> None:
    df = _make_starts_frame()
    with pytest.raises(ValueError, match="Temporal leakage"):
        run_backtest(MarketOddsBaseline(), train_starts=df, eval_starts=df)


def test_compare_models_ranks_market_odds_better_than_uniform() -> None:
    df = _make_starts_frame()
    split = chronological_split(
        df,
        SplitConfig(train_end_date=date(2025, 11, 10), val_end_date=date(2025, 11, 16)),
    )
    results = compare_models(
        [MarketOddsBaseline(), BetDistributionBaseline(), UniformBaseline()],
        split.train,
        split.validation,
    )
    by_name = {res.model_name: res for res in results}

    assert (
        by_name["market_odds"].overall_metrics.race_log_loss
        < by_name["uniform"].overall_metrics.race_log_loss
    )
    assert "V85" in by_name["market_odds"].metrics_by_game_type
    assert by_name["market_odds"].metrics_by_game_type["V85"].num_races == 1


def test_market_odds_baseline_falls_back_to_final_odds() -> None:
    df = _make_starts_frame().filter(pl.col("race_id") == "2025-11-16_14_2")
    expected = MarketOddsBaseline().fit(df).predict_proba(df)
    final_only = df.with_columns(
        pl.col("win_odds").alias("final_odds"),
        pl.lit(None, dtype=pl.Float64()).alias("win_odds"),
    )
    actual = MarketOddsBaseline().fit(final_only).predict_proba(final_only)
    assert actual["predicted_prob"].to_list() == pytest.approx(expected["predicted_prob"].to_list())
