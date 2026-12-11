"""Tests for FundamentalRankingModel, BenterRankingModel, submodels, and calibration."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.features import RATING_FEATURES, build_features
from src.models import (
    BenterRankingModel,
    FundamentalRankingModel,
    SegmentedTemperatureCalibrator,
    SplitConfig,
    UniformBaseline,
    chronological_split,
    compare_models,
)
from src.models.race_softmax import RaceSegments


def _synthetic_races_dataset(num_races: int = 120, seed: int = 7) -> pl.DataFrame:
    """Generate deterministic trotting races where true win probability tracks strength."""
    rng = np.random.default_rng(seed)
    start_day = date(2025, 9, 1)
    rows: list[dict[str, object]] = []

    for r_idx in range(num_races):
        race_day = (start_day + timedelta(days=r_idx)).isoformat()
        race_id = f"{race_day}_14_1"
        n_horses = 6 if r_idx % 2 == 0 else 10
        start_method = "auto" if r_idx % 2 == 0 else "volte"
        strengths = rng.normal(0.0, 1.2, size=n_horses)
        exp_s = np.exp(strengths - np.max(strengths))
        true_probs = exp_s / np.sum(exp_s)
        winner_idx = int(rng.choice(n_horses, p=true_probs))

        for h_idx in range(n_horses):
            noisy_prob = float(np.clip(true_probs[h_idx] * rng.uniform(0.85, 1.15), 0.02, 0.95))
            odds = round(1.0 / noisy_prob, 2)
            galloped = bool(
                h_idx != winner_idx and rng.random() < (0.25 if strengths[h_idx] < 0 else 0.05)
            )
            rows.append(
                {
                    "race_id": race_id,
                    "game_type": "V85",
                    "race_date": race_day,
                    "start_method": start_method,
                    "track_id": 14,
                    "track_condition": "light",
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
                    "place": 1
                    if h_idx == winner_idx
                    else (2 if not galloped and h_idx == 0 else 0),
                    "km_time_seconds": None
                    if galloped
                    else round(73.0 - strengths[h_idx] * 0.4, 1),
                    "galloped": galloped,
                    "is_winner": h_idx == winner_idx,
                }
            )

    return build_features(pl.DataFrame(rows))


def test_fundamental_and_benter_outperform_uniform_and_are_deterministic() -> None:
    df = _synthetic_races_dataset(num_races=140, seed=123)
    for col in RATING_FEATURES:
        assert col in df.columns

    split = chronological_split(
        df,
        SplitConfig(train_end_date=date(2025, 12, 15), val_end_date=date(2026, 2, 1)),
    )

    models = [
        FundamentalRankingModel(random_state=42, n_estimators=60, min_child_samples=15),
        BenterRankingModel(
            market="bet_distribution",
            random_state=42,
            n_estimators=60,
            min_child_samples=15,
            n_oof_folds=3,
        ),
        UniformBaseline(),
    ]
    results = compare_models(models, split.train, split.validation)
    by_name = {res.model_name: res for res in results}

    uniform_ll = by_name["uniform"].overall_metrics.race_log_loss
    assert by_name["fundamental"].overall_metrics.race_log_loss < uniform_ll
    assert by_name["benter"].overall_metrics.race_log_loss < uniform_ll

    # Probabilities must sum to 1.0 in every race.
    for name in ("fundamental", "benter"):
        sums = (
            by_name[name]
            .predictions.group_by("race_id")
            .agg(pl.col("predicted_prob").sum().alias("p_sum"))["p_sum"]
            .to_list()
        )
        assert all(s == pytest.approx(1.0) for s in sums)

    # Reproducibility check for BenterRankingModel with the same random_state.
    benter_repeat = BenterRankingModel(
        market="bet_distribution",
        random_state=42,
        n_estimators=60,
        min_child_samples=15,
        n_oof_folds=3,
    )
    preds_repeat = benter_repeat.fit(split.train).predict_proba(split.validation)
    assert preds_repeat["predicted_prob"].to_list() == pytest.approx(
        by_name["benter"].predictions["predicted_prob"].to_list()
    )
    assert 0.2 <= benter_repeat.temperature_ <= 5.0


def test_pre_deadline_models_ignore_win_odds_of_the_race_being_predicted() -> None:
    df = _synthetic_races_dataset(num_races=120, seed=123)
    last_day = str(df["race_date"].max())
    is_upcoming = pl.col("race_date") == last_day
    train = df.filter(~is_upcoming)
    upcoming = df.filter(is_upcoming)

    # Distort only the win odds of the upcoming race (simulating a thin early win pool).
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
        FundamentalRankingModel(n_estimators=40, min_child_samples=15),
        BenterRankingModel(
            market="bet_distribution", n_estimators=40, min_child_samples=15, n_oof_folds=2
        ),
    ):
        fitted = model.fit(train)
        clean = fitted.predict_proba(upcoming)["predicted_prob"].to_list()
        assert fitted.predict_proba(distorted)["predicted_prob"].to_list() == pytest.approx(clean)

    closing = BenterRankingModel(
        market="all", n_estimators=40, min_child_samples=15, n_oof_folds=2
    ).fit(train)
    assert closing.predict_proba(distorted)["predicted_prob"].to_list() != pytest.approx(
        closing.predict_proba(upcoming)["predicted_prob"].to_list()
    )


def test_segmented_temperature_calibrator_improves_overconfident_logits() -> None:
    df = _synthetic_races_dataset(num_races=80, seed=99)
    ordered = df.sort(["race_date", "race_id", "start_number"])
    segments = RaceSegments.from_sorted_race_ids(ordered["race_id"])
    targets = segments.winner_targets(ordered["is_winner"].to_numpy())
    # Artificially overconfident logits (scaled by 3.0).
    raw_logits = ordered["feat_log_bet_dist_prob"].fill_null(0.0).to_numpy() * 3.0

    cal = SegmentedTemperatureCalibrator(shrinkage_races=30.0).fit(ordered, raw_logits, targets)
    assert cal.global_temperature_ > 1.5
    calibrated = cal.apply(ordered, raw_logits)
    assert segments.mean_log_loss(calibrated, targets) < segments.mean_log_loss(raw_logits, targets)


def test_gallop_submodel_excludes_unreported_countries_and_top3_submodel_outputs_oof() -> None:
    from src.models.submodels import AuxiliarySubmodelSuite, GallopRiskSubmodel

    df = _synthetic_races_dataset(num_races=90, seed=55)
    # Mark half the races as FR with unreported (all-False) gallops, half as SE with real gallops.
    race_ids = df["race_id"].unique().sort().to_list()
    fr_races = set(race_ids[::2])
    mixed = df.with_columns(
        pl.when(pl.col("race_id").is_in(fr_races))
        .then(pl.lit("FR"))
        .otherwise(pl.lit("SE"))
        .alias("track_country"),
        pl.when(pl.col("race_id").is_in(fr_races))
        .then(pl.lit(False))
        .otherwise(pl.col("galloped"))
        .alias("galloped"),
    )

    se_only = mixed.filter(pl.col("track_country") == "SE")
    g_mixed = GallopRiskSubmodel(random_state=42, n_estimators=20, min_child_samples=10).fit(mixed)
    g_se = GallopRiskSubmodel(random_state=42, n_estimators=20, min_child_samples=10).fit(se_only)
    # Unreported FR rows must be excluded so base rate matches SE-only training.
    assert g_mixed._base_rate == pytest.approx(g_se._base_rate)

    suite = AuxiliarySubmodelSuite(n_oof_folds=3, random_state=42)
    enriched = suite.fit_transform_oof(mixed)
    assert "sub_top3_prob" in enriched.columns
    assert "sub_top3_prob_rel" in enriched.columns
    valid_top3 = enriched["sub_top3_prob"].drop_nulls().drop_nans().to_numpy()
    assert valid_top3.size > 0
    assert float(np.min(valid_top3)) > 0.0
    assert float(np.max(valid_top3)) < 1.0
