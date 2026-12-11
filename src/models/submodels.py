"""Auxiliary outcome submodels producing leakage-free out-of-fold features.

Each submodel predicts its own distinct ground-truth trotting outcome from strictly
non-market features:
- **GallopRiskSubmodel**: probability that a starter gallops (``galloped == True``),
  trained strictly on countries where ATG reports gallop outcomes (SE/NO).
- **ExpectedSpeedSubmodel**: expected race-relative kilometer time among clean
  (non-galloping) finishers, capturing pure speed / gate-to-wire pace capability.
- **Top3ProbSubmodel**: probability that a starter finishes in the top 3
  (``place in {1, 2, 3}``), providing a lower-variance class/consistency signal.

During training of the downstream fundamental model, ``AuxiliarySubmodelSuite``
generates strictly chronological expanding-window out-of-fold (OOF) predictions so
the fundamental model never trains on overfitted in-sample submodel outputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from src.features.pipeline import feature_columns
from src.models.race_softmax import chronological_holdout, raw_matrix

SUBMODEL_FEATURES: tuple[str, ...] = (
    "sub_gallop_prob",
    "sub_gallop_prob_rel",
    "sub_expected_rel_km",
    "sub_expected_rel_km_rel",
    "sub_top3_prob",
    "sub_top3_prob_rel",
)

_MIN_KM_TIME_SECONDS = 55.0
_MAX_KM_TIME_SECONDS = 200.0
_MIN_TRAIN_ROWS = 40
_MIN_VAL_RACES = 25
_MIN_COUNTRY_GALLOP_RATE = 0.02


class GallopRiskSubmodel:
    """Regularized LightGBM binary classifier estimating per-starter gallop risk."""

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] | None = None,
        random_state: int = 42,
        n_estimators: int = 80,
        learning_rate: float = 0.06,
        num_leaves: int = 8,
        min_child_samples: int = 80,
        reg_lambda: float = 10.0,
        feature_fraction: float = 0.7,
        early_stopping_rounds: int | None = None,
    ) -> None:
        self._requested_features = tuple(feature_cols) if feature_cols is not None else None
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.feature_fraction = feature_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.feature_cols_: tuple[str, ...] = ()
        self._booster: lgb.Booster | None = None
        self._base_rate: float = 0.12

    def fit(self, train_starts: pl.DataFrame) -> GallopRiskSubmodel:
        """Fit binary gallop-risk model on completed non-scratched training starts."""
        self.feature_cols_ = _resolve_non_market_features(train_starts, self._requested_features)
        self._booster = None
        self._base_rate = 0.12
        if not self.feature_cols_ or "galloped" not in train_starts.columns:
            return self

        valid = _gallop_reporting_starts(train_starts)
        if valid.height < _MIN_TRAIN_ROWS:
            return self

        y = valid["galloped"].fill_null(False).cast(pl.Float64).to_numpy()
        rate = float(np.mean(y))
        self._base_rate = float(np.clip(rate, 0.01, 0.99))
        if rate <= 0.0 or rate >= 1.0:
            return self

        num_rounds = self.n_estimators
        if self.early_stopping_rounds is not None:
            split = chronological_holdout(valid, 0.2, min_races=_MIN_VAL_RACES)
            if split is not None:
                inner_train, inner_val = split
                y_tr = inner_train["galloped"].fill_null(False).cast(pl.Float64).to_numpy()
                y_va = inner_val["galloped"].fill_null(False).cast(pl.Float64).to_numpy()
                if 0.0 < float(np.mean(y_tr)) < 1.0 and 0.0 < float(np.mean(y_va)) < 1.0:
                    tr_ds = lgb.Dataset(
                        raw_matrix(inner_train, self.feature_cols_),
                        label=y_tr,
                        feature_name=list(self.feature_cols_),
                    )
                    va_ds = lgb.Dataset(
                        raw_matrix(inner_val, self.feature_cols_),
                        label=y_va,
                        reference=tr_ds,
                    )
                    tuned = lgb.train(
                        self._params(inner_train.height),
                        tr_ds,
                        num_boost_round=self.n_estimators,
                        valid_sets=[va_ds],
                        callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                    )
                    num_rounds = max(1, int(tuned.best_iteration or self.n_estimators))

        full_ds = lgb.Dataset(
            raw_matrix(valid, self.feature_cols_),
            label=y,
            feature_name=list(self.feature_cols_),
        )
        self._booster = lgb.train(
            self._params(valid.height),
            full_ds,
            num_boost_round=num_rounds,
        )
        return self

    def predict(self, starts: pl.DataFrame) -> np.ndarray:
        """Predict gallop probabilities in ``(0, 1)`` for each row in ``starts``."""
        if starts.height == 0:
            return np.empty(0, dtype=np.float64)
        if self._booster is None or not self.feature_cols_:
            return np.full(starts.height, self._base_rate, dtype=np.float64)
        preds = np.asarray(
            self._booster.predict(raw_matrix(starts, self.feature_cols_)),
            dtype=np.float64,
        )
        return np.clip(preds, 1e-4, 1.0 - 1e-4)

    def _params(self, num_rows: int) -> dict[str, Any]:
        return {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": min(self.min_child_samples, max(5, num_rows // 6)),
            "lambda_l2": self.reg_lambda,
            "feature_fraction": self.feature_fraction,
            "seed": self.random_state,
            "feature_fraction_seed": self.random_state,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }


class ExpectedSpeedSubmodel:
    """Regularized LightGBM regressor estimating race-relative clean km-time."""

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] | None = None,
        random_state: int = 42,
        n_estimators: int = 80,
        learning_rate: float = 0.06,
        num_leaves: int = 8,
        min_child_samples: int = 80,
        reg_lambda: float = 10.0,
        feature_fraction: float = 0.7,
        early_stopping_rounds: int | None = None,
    ) -> None:
        self._requested_features = tuple(feature_cols) if feature_cols is not None else None
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.feature_fraction = feature_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.feature_cols_: tuple[str, ...] = ()
        self._booster: lgb.Booster | None = None

    def fit(self, train_starts: pl.DataFrame) -> ExpectedSpeedSubmodel:
        """Fit speed regressor on clean (non-galloping) finishers with valid km-times."""
        self.feature_cols_ = _resolve_non_market_features(train_starts, self._requested_features)
        self._booster = None
        if not self.feature_cols_ or "km_time_seconds" not in train_starts.columns:
            return self

        clean = _clean_speed_targets(train_starts)
        if clean.height < _MIN_TRAIN_ROWS:
            return self

        y = clean["_target_rel_km"].to_numpy().astype(np.float64)
        if float(np.std(y)) < 1e-6:
            return self

        num_rounds = self.n_estimators
        if self.early_stopping_rounds is not None:
            split = chronological_holdout(clean, 0.2, min_races=_MIN_VAL_RACES)
            if split is not None:
                inner_train, inner_val = split
                tr_ds = lgb.Dataset(
                    raw_matrix(inner_train, self.feature_cols_),
                    label=inner_train["_target_rel_km"].to_numpy().astype(np.float64),
                    feature_name=list(self.feature_cols_),
                )
                va_ds = lgb.Dataset(
                    raw_matrix(inner_val, self.feature_cols_),
                    label=inner_val["_target_rel_km"].to_numpy().astype(np.float64),
                    reference=tr_ds,
                )
                tuned = lgb.train(
                    self._params(inner_train.height),
                    tr_ds,
                    num_boost_round=self.n_estimators,
                    valid_sets=[va_ds],
                    callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                )
                num_rounds = max(1, int(tuned.best_iteration or self.n_estimators))

        full_ds = lgb.Dataset(
            raw_matrix(clean, self.feature_cols_),
            label=y,
            feature_name=list(self.feature_cols_),
        )
        self._booster = lgb.train(
            self._params(clean.height),
            full_ds,
            num_boost_round=num_rounds,
        )
        return self

    def predict(self, starts: pl.DataFrame) -> np.ndarray:
        """Predict expected race-relative km-time (seconds; negative = faster)."""
        if starts.height == 0:
            return np.empty(0, dtype=np.float64)
        if self._booster is None or not self.feature_cols_:
            return np.zeros(starts.height, dtype=np.float64)
        return np.asarray(
            self._booster.predict(raw_matrix(starts, self.feature_cols_)),
            dtype=np.float64,
        )

    def _params(self, num_rows: int) -> dict[str, Any]:
        return {
            "objective": "regression",
            "metric": "l2",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": min(self.min_child_samples, max(5, num_rows // 6)),
            "lambda_l2": self.reg_lambda,
            "feature_fraction": self.feature_fraction,
            "seed": self.random_state,
            "feature_fraction_seed": self.random_state,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }


class Top3ProbSubmodel:
    """Regularized LightGBM binary classifier estimating per-starter top-3 finish probability."""

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] | None = None,
        random_state: int = 42,
        n_estimators: int = 80,
        learning_rate: float = 0.06,
        num_leaves: int = 8,
        min_child_samples: int = 80,
        reg_lambda: float = 10.0,
        feature_fraction: float = 0.7,
        early_stopping_rounds: int | None = None,
    ) -> None:
        self._requested_features = tuple(feature_cols) if feature_cols is not None else None
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.feature_fraction = feature_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.feature_cols_: tuple[str, ...] = ()
        self._booster: lgb.Booster | None = None
        self._base_rate: float = 0.25

    def fit(self, train_starts: pl.DataFrame) -> Top3ProbSubmodel:
        """Fit binary top-3 model on completed non-scratched training starts."""
        self.feature_cols_ = _resolve_non_market_features(train_starts, self._requested_features)
        self._booster = None
        self._base_rate = 0.25
        if not self.feature_cols_ or "place" not in train_starts.columns:
            return self

        valid = train_starts.filter(
            ~pl.col("scratched").fill_null(False) & pl.col("is_winner").is_not_null()
        )
        if valid.height < _MIN_TRAIN_ROWS:
            return self

        y = _top3_targets(valid)
        rate = float(np.mean(y))
        self._base_rate = float(np.clip(rate, 0.01, 0.99))
        if rate <= 0.0 or rate >= 1.0:
            return self

        num_rounds = self.n_estimators
        if self.early_stopping_rounds is not None:
            split = chronological_holdout(valid, 0.2, min_races=_MIN_VAL_RACES)
            if split is not None:
                inner_train, inner_val = split
                y_tr = _top3_targets(inner_train)
                y_va = _top3_targets(inner_val)
                if 0.0 < float(np.mean(y_tr)) < 1.0 and 0.0 < float(np.mean(y_va)) < 1.0:
                    tr_ds = lgb.Dataset(
                        raw_matrix(inner_train, self.feature_cols_),
                        label=y_tr,
                        feature_name=list(self.feature_cols_),
                    )
                    va_ds = lgb.Dataset(
                        raw_matrix(inner_val, self.feature_cols_),
                        label=y_va,
                        reference=tr_ds,
                    )
                    tuned = lgb.train(
                        self._params(inner_train.height),
                        tr_ds,
                        num_boost_round=self.n_estimators,
                        valid_sets=[va_ds],
                        callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                    )
                    num_rounds = max(1, int(tuned.best_iteration or self.n_estimators))

        full_ds = lgb.Dataset(
            raw_matrix(valid, self.feature_cols_),
            label=y,
            feature_name=list(self.feature_cols_),
        )
        self._booster = lgb.train(
            self._params(valid.height),
            full_ds,
            num_boost_round=num_rounds,
        )
        return self

    def predict(self, starts: pl.DataFrame) -> np.ndarray:
        """Predict top-3 probabilities in ``(0, 1)`` for each row in ``starts``."""
        if starts.height == 0:
            return np.empty(0, dtype=np.float64)
        if self._booster is None or not self.feature_cols_:
            return np.full(starts.height, self._base_rate, dtype=np.float64)
        preds = np.asarray(
            self._booster.predict(raw_matrix(starts, self.feature_cols_)),
            dtype=np.float64,
        )
        return np.clip(preds, 1e-4, 1.0 - 1e-4)

    def _params(self, num_rows: int) -> dict[str, Any]:
        return {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": min(self.min_child_samples, max(5, num_rows // 6)),
            "lambda_l2": self.reg_lambda,
            "feature_fraction": self.feature_fraction,
            "seed": self.random_state,
            "feature_fraction_seed": self.random_state,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }


class AuxiliarySubmodelSuite:
    """Coordinates gallop-risk, expected-speed, and top-3 submodels with chronological OOF."""

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] | None = None,
        n_oof_folds: int = 4,
        random_state: int = 42,
    ) -> None:
        self._feature_cols = tuple(feature_cols) if feature_cols is not None else None
        self.n_oof_folds = max(2, n_oof_folds)
        self.random_state = random_state
        self.gallop_model = GallopRiskSubmodel(
            feature_cols=self._feature_cols, random_state=random_state
        )
        self.speed_model = ExpectedSpeedSubmodel(
            feature_cols=self._feature_cols, random_state=random_state
        )
        self.top3_model = Top3ProbSubmodel(
            feature_cols=self._feature_cols, random_state=random_state
        )

    def fit_transform_oof(self, train_starts: pl.DataFrame) -> pl.DataFrame:
        """Attach chronological OOF submodel predictions to ``train_starts`` and fit final models.

        The earliest warmup slice has no prior training fold and receives neutral NaN
        submodel values (handled natively by LightGBM).
        """
        if train_starts.height == 0:
            empty = np.empty(0, dtype=np.float64)
            return _attach_submodel_columns(train_starts, empty, empty, empty)

        oof_gallop = np.full(train_starts.height, np.nan, dtype=np.float64)
        oof_speed = np.full(train_starts.height, np.nan, dtype=np.float64)
        oof_top3 = np.full(train_starts.height, np.nan, dtype=np.float64)

        if "race_date" in train_starts.columns:
            dates = sorted(train_starts["race_date"].drop_nulls().unique().to_list())
            n_splits = self.n_oof_folds + 1
            if len(dates) >= n_splits * 2:
                boundaries = [dates[int(len(dates) * k / n_splits) - 1] for k in range(1, n_splits)]
                race_dates_col = train_starts["race_date"].to_numpy()
                for fold_idx, cutoff in enumerate(boundaries):
                    next_cutoff = (
                        boundaries[fold_idx + 1] if fold_idx + 1 < len(boundaries) else None
                    )
                    train_mask = race_dates_col <= cutoff
                    if next_cutoff is not None:
                        val_mask = (race_dates_col > cutoff) & (race_dates_col <= next_cutoff)
                    else:
                        val_mask = race_dates_col > cutoff

                    if not np.any(train_mask) or not np.any(val_mask):
                        continue

                    fold_train = train_starts.filter(pl.Series(train_mask))
                    fold_val = train_starts.filter(pl.Series(val_mask))

                    g_model = GallopRiskSubmodel(
                        feature_cols=self._feature_cols,
                        random_state=self.random_state + fold_idx,
                    ).fit(fold_train)
                    s_model = ExpectedSpeedSubmodel(
                        feature_cols=self._feature_cols,
                        random_state=self.random_state + fold_idx,
                    ).fit(fold_train)
                    t_model = Top3ProbSubmodel(
                        feature_cols=self._feature_cols,
                        random_state=self.random_state + fold_idx,
                    ).fit(fold_train)

                    oof_gallop[val_mask] = g_model.predict(fold_val)
                    oof_speed[val_mask] = s_model.predict(fold_val)
                    oof_top3[val_mask] = t_model.predict(fold_val)

        # Fit final submodels on all training data for evaluation / upcoming races.
        self.gallop_model = GallopRiskSubmodel(
            feature_cols=self._feature_cols, random_state=self.random_state
        ).fit(train_starts)
        self.speed_model = ExpectedSpeedSubmodel(
            feature_cols=self._feature_cols, random_state=self.random_state
        ).fit(train_starts)
        self.top3_model = Top3ProbSubmodel(
            feature_cols=self._feature_cols, random_state=self.random_state
        ).fit(train_starts)

        return _attach_submodel_columns(train_starts, oof_gallop, oof_speed, oof_top3)

    def transform(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Attach submodel predictions using the fitted models."""
        if starts.height == 0:
            empty = np.empty(0, dtype=np.float64)
            return _attach_submodel_columns(starts, empty, empty, empty)
        return _attach_submodel_columns(
            starts,
            self.gallop_model.predict(starts),
            self.speed_model.predict(starts),
            self.top3_model.predict(starts),
        )


def _gallop_reporting_starts(train_starts: pl.DataFrame) -> pl.DataFrame:
    """Filter completed non-scratched starts to countries that actually report gallops."""
    valid = train_starts.filter(
        ~pl.col("scratched").fill_null(False) & pl.col("is_winner").is_not_null()
    )
    if valid.height == 0 or "track_country" not in valid.columns:
        return valid
    country_rates = (
        valid.filter(pl.col("track_country").is_not_null())
        .group_by("track_country")
        .agg(pl.col("galloped").fill_null(False).cast(pl.Float64).mean().alias("_rate"))
    )
    reporting = country_rates.filter(pl.col("_rate") >= _MIN_COUNTRY_GALLOP_RATE)[
        "track_country"
    ].to_list()
    if not reporting:
        return valid
    return valid.filter(
        pl.col("track_country").is_null() | pl.col("track_country").is_in(reporting)
    )


def _top3_targets(df: pl.DataFrame) -> np.ndarray:
    return (
        (pl.col("place").is_not_null() & (pl.col("place") >= 1) & (pl.col("place") <= 3))
        .cast(pl.Float64)
        .alias("_y")
    ).pipe(lambda expr: df.select(expr)["_y"].to_numpy().astype(np.float64))


def _resolve_non_market_features(
    df: pl.DataFrame, requested: Sequence[str] | None
) -> tuple[str, ...]:
    candidates = requested if requested is not None else feature_columns("none")
    return tuple(col for col in candidates if col in df.columns)


def _clean_speed_targets(starts: pl.DataFrame) -> pl.DataFrame:
    """Return clean finishers with a clipped race-relative km-time target."""
    is_active = ~pl.col("scratched").fill_null(False)
    is_clean = (
        is_active
        & pl.col("is_winner").is_not_null()
        & ~pl.col("galloped").fill_null(False)
        & pl.col("km_time_seconds").is_finite()
        & (pl.col("km_time_seconds") > _MIN_KM_TIME_SECONDS)
        & (pl.col("km_time_seconds") < _MAX_KM_TIME_SECONDS)
    )
    with_rel = starts.with_columns(
        pl.when(is_clean)
        .then(pl.col("km_time_seconds").cast(pl.Float64))
        .otherwise(None)
        .alias("_clean_km")
    ).with_columns(
        (pl.col("_clean_km") - pl.col("_clean_km").median().over("race_id"))
        .clip(-5.0, 5.0)
        .alias("_target_rel_km")
    )
    return with_rel.filter(pl.col("_target_rel_km").is_not_null()).drop("_clean_km")


def _attach_submodel_columns(
    starts: pl.DataFrame,
    gallop_prob: np.ndarray,
    expected_rel_km: np.ndarray,
    top3_prob: np.ndarray,
) -> pl.DataFrame:
    active = ~pl.col("scratched").fill_null(False)
    with_raw = starts.with_columns(
        pl.Series("sub_gallop_prob", gallop_prob, dtype=pl.Float64),
        pl.Series("sub_expected_rel_km", expected_rel_km, dtype=pl.Float64),
        pl.Series("sub_top3_prob", top3_prob, dtype=pl.Float64),
    )
    return with_raw.with_columns(
        (
            pl.col("sub_gallop_prob").fill_nan(None)
            - pl.col("sub_gallop_prob").fill_nan(None).filter(active).mean().over("race_id")
        ).alias("sub_gallop_prob_rel"),
        (
            pl.col("sub_expected_rel_km").fill_nan(None)
            - pl.col("sub_expected_rel_km").fill_nan(None).filter(active).mean().over("race_id")
        ).alias("sub_expected_rel_km_rel"),
        (
            pl.col("sub_top3_prob").fill_nan(None)
            - pl.col("sub_top3_prob").fill_nan(None).filter(active).mean().over("race_id")
        ).alias("sub_top3_prob_rel"),
    )
