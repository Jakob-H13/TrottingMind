"""LightGBM tabular ML ranking model for trotting race winner prediction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from src.features.pipeline import FEATURE_COLUMNS
from src.models.base import normalize_race_probabilities


class LightGBMRankingModel:
    """Gradient-boosted decision tree model with race-level softmax normalization.

    Trains a deterministic ``LGBMClassifier`` on ``is_winner`` using pre-race and
    leakage-free historical features, then maps raw log-odds margins through a
    per-race softmax so probabilities sum to 1.0 across active starters.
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
        self.name = name
        self.feature_cols_: tuple[str, ...] = ()
        self._booster: lgb.Booster | None = None

    def fit(self, train_starts: pl.DataFrame) -> LightGBMRankingModel:
        """Fit LightGBM on completed non-scratched training starts."""
        self.feature_cols_ = self._resolve_feature_cols(train_starts)
        self._booster = None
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

        x_train = _extract_matrix(active, self.feature_cols_)
        dataset = lgb.Dataset(x_train, label=y, feature_name=list(self.feature_cols_))
        params: dict[str, Any] = {
            "objective": "binary",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_data_in_leaf": min(self.min_child_samples, max(1, active.height // 4)),
            "lambda_l2": self.reg_lambda,
            "feature_fraction": 0.8,
            "seed": self.random_state,
            "feature_fraction_seed": self.random_state,
            "bagging_seed": self.random_state,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }
        self._booster = lgb.train(params, dataset, num_boost_round=self.n_estimators)
        return self

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Predict per-race normalized win probabilities and ranks."""
        if starts.height == 0 or self._booster is None or not self.feature_cols_:
            scored = starts.with_columns(pl.lit(1.0, dtype=pl.Float64()).alias("_raw_score"))
            return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")

        x_eval = _extract_matrix(starts, self.feature_cols_)
        raw_probs = np.asarray(
            self._booster.predict(x_eval, raw_score=False),
            dtype=np.float64,
        )

        scored = starts.with_columns(pl.Series("_raw_score", np.clip(raw_probs, 1e-6, 1.0)))
        return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")

    def _resolve_feature_cols(self, df: pl.DataFrame) -> tuple[str, ...]:
        candidates = self._requested_features or FEATURE_COLUMNS
        return tuple(col for col in candidates if col in df.columns)


def _extract_matrix(df: pl.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    cols = [
        df[col].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy() for col in feature_cols
    ]
    return np.column_stack(cols).astype(np.float64)
