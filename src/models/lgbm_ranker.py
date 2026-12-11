"""LightGBM tabular ML ranking model for trotting race winner prediction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from src.features.pipeline import FEATURE_COLUMNS
from src.models.base import normalize_race_probabilities
from src.models.conditional_logit import fit_softmax_temperature

_MIN_VAL_RACES = 25


class LightGBMRankingModel:
    """Gradient-boosted decision tree model with race-level softmax normalization.

    Trains a deterministic LightGBM model on ``is_winner`` using pre-race and
    leakage-free historical features, uses chronological internal early stopping and
    temperature calibration when enough history is available, and maps raw log-odds
    margins through a per-race softmax so probabilities sum to 1.0 across active starters.
    """

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] | None = None,
        random_state: int = 42,
        n_estimators: int = 120,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        max_depth: int = 4,
        min_child_samples: int = 20,
        reg_lambda: float = 5.0,
        early_stopping_rounds: int | None = 25,
        val_fraction: float = 0.2,
        calibrate: bool = True,
        name: str = "lightgbm",
    ) -> None:
        self._requested_features = tuple(feature_cols) if feature_cols is not None else None
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.early_stopping_rounds = early_stopping_rounds
        self.val_fraction = val_fraction
        self.calibrate = calibrate
        self.name = name
        self.feature_cols_: tuple[str, ...] = ()
        self._booster: lgb.Booster | None = None
        self.temperature_: float = 1.0
        self.best_iteration_: int = n_estimators

    def fit(self, train_starts: pl.DataFrame) -> LightGBMRankingModel:
        """Fit LightGBM on completed non-scratched training starts."""
        self.feature_cols_ = self._resolve_feature_cols(train_starts)
        self._booster = None
        self.temperature_ = 1.0
        self.best_iteration_ = self.n_estimators
        if not self.feature_cols_:
            return self

        active = train_starts.filter(
            ~pl.col("scratched").fill_null(False) & pl.col("is_winner").is_not_null()
        )
        if active.height < 4:
            return self

        y = active["is_winner"].to_numpy().astype(np.int32)
        if int(np.sum(y)) == 0 or int(np.sum(y)) == y.size:
            return self

        num_rounds = self.n_estimators
        if (self.early_stopping_rounds is not None or self.calibrate) and self._can_split_val(
            active
        ):
            num_rounds, self.temperature_ = self._tune_rounds_and_temperature(active)

        self.best_iteration_ = num_rounds
        x_train = _extract_matrix(active, self.feature_cols_)
        dataset = lgb.Dataset(x_train, label=y, feature_name=list(self.feature_cols_))
        params = self._build_params(active.height)
        self._booster = lgb.train(params, dataset, num_boost_round=num_rounds)
        return self

    def _can_split_val(self, active: pl.DataFrame) -> bool:
        if "race_date" not in active.columns:
            return False
        return (
            active["race_id"].n_unique() >= _MIN_VAL_RACES
            and active["race_date"].drop_nulls().n_unique() >= 2
        )

    def _tune_rounds_and_temperature(self, active: pl.DataFrame) -> tuple[int, float]:
        dates = sorted(active["race_date"].drop_nulls().unique().to_list())
        split_idx = max(1, min(len(dates) - 1, int(len(dates) * (1.0 - self.val_fraction))))
        cutoff_date = dates[split_idx - 1]
        inner_train = active.filter(pl.col("race_date") <= cutoff_date)
        inner_val = active.filter(pl.col("race_date") > cutoff_date)

        y_tr = inner_train["is_winner"].to_numpy().astype(np.int32)
        y_va = inner_val["is_winner"].to_numpy().astype(np.int32)
        if (
            inner_train.height < 4
            or inner_val.height < 2
            or int(np.sum(y_tr)) == 0
            or int(np.sum(y_va)) == 0
        ):
            return self.n_estimators, 1.0

        x_tr = _extract_matrix(inner_train, self.feature_cols_)
        x_va = _extract_matrix(inner_val, self.feature_cols_)
        tr_ds = lgb.Dataset(x_tr, label=y_tr, feature_name=list(self.feature_cols_))
        va_ds = lgb.Dataset(
            x_va, label=y_va, reference=tr_ds, feature_name=list(self.feature_cols_)
        )

        callbacks = (
            [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
            if self.early_stopping_rounds is not None
            else []
        )
        booster = lgb.train(
            self._build_params(inner_train.height),
            tr_ds,
            num_boost_round=self.n_estimators,
            valid_sets=[va_ds],
            callbacks=callbacks,
        )
        best_rounds = (
            booster.best_iteration
            if booster.best_iteration and booster.best_iteration > 0
            else self.n_estimators
        )

        temperature = 1.0
        if self.calibrate:
            val_logits = np.asarray(
                booster.predict(x_va, raw_score=True, num_iteration=best_rounds),
                dtype=np.float64,
            )
            temperature = fit_softmax_temperature(inner_val, val_logits)

        return int(best_rounds), temperature

    def _build_params(self, num_rows: int) -> dict[str, Any]:
        return {
            "objective": "binary",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_data_in_leaf": min(self.min_child_samples, max(1, num_rows // 4)),
            "lambda_l2": self.reg_lambda,
            "feature_fraction": 0.8,
            "seed": self.random_state,
            "feature_fraction_seed": self.random_state,
            "bagging_seed": self.random_state,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Predict per-race softmax-normalized win probabilities and ranks."""
        if starts.height == 0 or self._booster is None or not self.feature_cols_:
            scored = starts.with_columns(pl.lit(1.0, dtype=pl.Float64()).alias("_raw_score"))
            return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")

        x_eval = _extract_matrix(starts, self.feature_cols_)
        raw_logits = np.asarray(
            self._booster.predict(x_eval, raw_score=True),
            dtype=np.float64,
        )
        scaled_logits = raw_logits / max(self.temperature_, 1e-6)

        scored = (
            starts.with_columns(pl.Series("_logit", scaled_logits))
            .with_columns(pl.col("_logit").max().over("race_id").alias("_max_logit"))
            .with_columns((pl.col("_logit") - pl.col("_max_logit")).exp().alias("_raw_score"))
            .drop(["_logit", "_max_logit"])
        )
        return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")

    def _resolve_feature_cols(self, df: pl.DataFrame) -> tuple[str, ...]:
        candidates = self._requested_features or FEATURE_COLUMNS
        return tuple(col for col in candidates if col in df.columns)


def _extract_matrix(df: pl.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    cols = [
        df[col].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy() for col in feature_cols
    ]
    return np.column_stack(cols).astype(np.float64)
