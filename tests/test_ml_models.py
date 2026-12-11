"""Tests for ConditionalLogitModel and LightGBMRankingModel."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.features import build_features
from src.models import (
    ConditionalLogitModel,
    LightGBMRankingModel,
    SplitConfig,
    UniformBaseline,
    chronological_split,
    compare_models,
)


def _synthetic_races_dataset(num_races: int = 40, seed: int = 7) -> pl.DataFrame:
    """Generate deterministic trotting races where true win probability tracks strength."""
    rng = np.random.default_rng(seed)
    start_day = date(2025, 9, 1)
    rows: list[dict[str, object]] = []

    for r_idx in range(num_races):
        race_day = (start_day + timedelta(days=r_idx)).isoformat()
        race_id = f"{race_day}_14_1"
        n_horses = 6
        strengths = rng.normal(0.0, 1.2, size=n_horses)
        exp_s = np.exp(strengths - np.max(strengths))
        true_probs = exp_s / np.sum(exp_s)
        winner_idx = int(rng.choice(n_horses, p=true_probs))

        for h_idx in range(n_horses):
            noisy_prob = float(np.clip(true_probs[h_idx] * rng.uniform(0.9, 1.1), 0.02, 0.95))
            odds = round(1.0 / noisy_prob, 2)
            rows.append(
                {
                    "race_id": race_id,
                    "game_type": "V85",
                    "race_date": race_day,
                    "start_number": h_idx + 1,
                    "post_position": h_idx + 1,
                    "distance": 2140,
                    "scratched": False,
                    "horse_id": 1000 + (r_idx * 3 + h_idx) % 25,
                    "horse_age": 4 + (h_idx % 4),
                    "horse_money_sek": int(100_000 * np.exp(strengths[h_idx] + 1.5)),
                    "horse_record_seconds": round(73.5 - strengths[h_idx] * 0.6, 1),
                    "front_shoe": h_idx % 2 == 0,
                    "front_shoe_changed": False,
                    "back_shoe": True,
                    "back_shoe_changed": False,
                    "sulky_type_code": "AM" if strengths[h_idx] > 0 else "VA",
                    "sulky_type_changed": False,
                    "driver_id": 10 + (h_idx % 5),
                    "trainer_id": 50 + (h_idx % 5),
                    "win_odds": odds,
                    "bet_distribution_pct": round(noisy_prob * 100.0, 2),
                    "place": 1 if h_idx == winner_idx else 0,
                    "km_time_seconds": round(73.0 - strengths[h_idx] * 0.4, 1),
                    "galloped": False,
                    "is_winner": h_idx == winner_idx,
                }
            )

    return build_features(pl.DataFrame(rows))


def test_conditional_logit_and_lightgbm_outperform_uniform_and_are_deterministic() -> None:
    df = _synthetic_races_dataset(num_races=120, seed=123)
    split = chronological_split(
        df,
        SplitConfig(train_end_date=date(2025, 11, 29), val_end_date=date(2025, 12, 31)),
    )

    models = [
        ConditionalLogitModel(l2_reg=0.5),
        LightGBMRankingModel(random_state=42, n_estimators=60, min_child_samples=15),
        UniformBaseline(),
    ]
    results = compare_models(models, split.train, split.validation)
    by_name = {res.model_name: res for res in results}

    # Both learned models should beat uniform on race log-loss.
    uniform_ll = by_name["uniform"].overall_metrics.race_log_loss
    assert by_name["conditional_logit"].overall_metrics.race_log_loss < uniform_ll
    assert by_name["lightgbm"].overall_metrics.race_log_loss < uniform_ll

    # Probabilities must sum to 1.0 in every race.
    for name in ("conditional_logit", "lightgbm"):
        sums = (
            by_name[name]
            .predictions.group_by("race_id")
            .agg(pl.col("predicted_prob").sum().alias("p_sum"))["p_sum"]
            .to_list()
        )
        assert all(s == pytest.approx(1.0) for s in sums)

    # Reproducibility check for LightGBM with same random_state.
    lgb_repeat = LightGBMRankingModel(random_state=42, n_estimators=60, min_child_samples=15)
    preds_repeat = lgb_repeat.fit(split.train).predict_proba(split.validation)
    assert preds_repeat["predicted_prob"].to_list() == pytest.approx(
        by_name["lightgbm"].predictions["predicted_prob"].to_list()
    )

    # Temperature calibration and early stopping should produce valid positive parameters.
    cl_model = ConditionalLogitModel(l2_reg=0.5, calibrate=True).fit(split.train)
    assert 0.1 <= cl_model.temperature_ <= 10.0
    assert 0 <= lgb_repeat.best_iteration_ <= 60
    assert 0.1 <= lgb_repeat.temperature_ <= 10.0


def test_pre_deadline_models_ignore_win_odds_of_the_race_being_predicted() -> None:
    df = _synthetic_races_dataset(num_races=120, seed=123)
    last_day = str(df["race_date"].max())
    is_upcoming = pl.col("race_date") == last_day
    train = df.filter(~is_upcoming)
    upcoming = df.filter(is_upcoming)

    # A thin early win pool: distort only the odds of the race being predicted.
    raw = df.select([c for c in df.columns if not c.startswith("feat_")])
    distorted = build_features(
        raw.with_columns(
            pl.when(is_upcoming)
            .then(pl.col("win_odds") * (1.0 + pl.col("start_number")))
            .otherwise(pl.col("win_odds"))
            .alias("win_odds")
        )
    ).filter(is_upcoming)

    for model in (
        ConditionalLogitModel(market="bet_distribution", l2_reg=0.5),
        LightGBMRankingModel(market="bet_distribution", n_estimators=40, min_child_samples=15),
    ):
        fitted = model.fit(train)
        clean = fitted.predict_proba(upcoming)["predicted_prob"].to_list()
        assert fitted.predict_proba(distorted)["predicted_prob"].to_list() == pytest.approx(clean)

    closing = ConditionalLogitModel(market="all", l2_reg=0.5).fit(train)
    assert closing.predict_proba(distorted)["predicted_prob"].to_list() != pytest.approx(
        closing.predict_proba(upcoming)["predicted_prob"].to_list()
    )


def test_missing_feature_values_are_treated_as_race_average() -> None:
    df = _synthetic_races_dataset(num_races=60, seed=5)
    model = ConditionalLogitModel(
        feature_cols=("feat_log_bet_dist_prob", "feat_log_horse_money"), l2_reg=0.1
    ).fit(df)

    race = df.filter(pl.col("race_id") == df["race_id"][0])
    blanked = race.with_columns(
        pl.when(pl.col("start_number") == 1)
        .then(None)
        .otherwise(pl.col("feat_log_horse_money"))
        .alias("feat_log_horse_money")
    )
    others_mean = blanked["feat_log_horse_money"].mean()
    averaged = race.with_columns(
        pl.when(pl.col("start_number") == 1)
        .then(pl.lit(others_mean))
        .otherwise(pl.col("feat_log_horse_money"))
        .alias("feat_log_horse_money")
    )
    assert model.predict_proba(blanked)["predicted_prob"].to_list() == pytest.approx(
        model.predict_proba(averaged)["predicted_prob"].to_list()
    )
