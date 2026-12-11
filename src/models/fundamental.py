"""Fundamental trotting ranking model trained strictly without market data.

Uses dynamic strength ratings, race-relative features, and strictly out-of-fold
predictions from auxiliary outcome submodels (gallop risk and expected clean speed),
trained with a per-race softmax cross-entropy objective and calibrated with segmented
softmax temperature scaling.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from src.features.pipeline import feature_columns
from src.models.calibration import SegmentedTemperatureCalibrator
from src.models.race_softmax import (
    RaceSegments,
    chronological_holdout,
    completed_training_starts,
    probabilities_from_logits,
    raw_matrix,
    uniform_probabilities,
)
from src.models.submodels import SUBMODEL_FEATURES, AuxiliarySubmodelSuite

_MIN_VAL_RACES = 25
_MIN_HESSIAN = 1e-6
_VAL_METRIC = "race_log_loss"


class FundamentalRankingModel:
    """Pure fundamental GBDT ranking model (``market='none'``) with race-softmax loss."""

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] | None = None,
        use_submodels: bool = True,
        precomputed_submodels: AuxiliarySubmodelSuite | None = None,
        random_state: int = 42,
        n_estimators: int = 400,
        learning_rate: float = 0.04,
        num_leaves: int = 12,
        max_depth: int = 5,
        min_child_samples: int = 80,
        reg_lambda: float = 12.0,
        feature_fraction: float = 0.65,
        early_stopping_rounds: int | None = 30,
        val_fraction: float = 0.2,
        calibrate: bool = True,
        name: str = "fundamental",
    ) -> None:
        self._requested_features = tuple(feature_cols) if feature_cols is not None else None
        self.use_submodels = use_submodels
        self._precomputed_submodels = precomputed_submodels
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.feature_fraction = feature_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.val_fraction = val_fraction
        self.calibrate = calibrate
        self.name = name

        self.feature_cols_: tuple[str, ...] = ()
        self._submodels: AuxiliarySubmodelSuite | None = None
        self._booster: lgb.Booster | None = None
        self._calibrator = SegmentedTemperatureCalibrator()
        self.best_iteration_: int = 0

    @property
    def temperature_(self) -> float:
        """Global fitted softmax temperature (for inspection and diagnostics)."""
        return self._calibrator.global_temperature_

    def fit(self, train_starts: pl.DataFrame) -> FundamentalRankingModel:
        """Fit auxiliary submodels (OOF) and the fundamental race-softmax GBDT."""
        self._submodels = None
        self._booster = None
        self._calibrator = SegmentedTemperatureCalibrator()
        self.best_iteration_ = 0

        completed = completed_training_starts(train_starts)
        if completed.height < 4:
            self.feature_cols_ = ()
            return self

        if self.use_submodels:
            if self._precomputed_submodels is not None and all(
                col in completed.columns for col in SUBMODEL_FEATURES
            ):
                self._submodels = self._precomputed_submodels
                enriched = completed
            else:
                self._submodels = AuxiliarySubmodelSuite(
                    feature_cols=self._requested_features,
                    random_state=self.random_state,
                )
                enriched = self._submodels.fit_transform_oof(completed)
        else:
            enriched = completed

        self.feature_cols_ = self._resolve_feature_cols(enriched)
        if not self.feature_cols_:
            return self

        num_rounds = self.n_estimators
        split = chronological_holdout(enriched, self.val_fraction, min_races=_MIN_VAL_RACES)
        if split is not None:
            num_rounds = self._tune_and_calibrate(*split)

        self.best_iteration_ = num_rounds
        if num_rounds > 0:
            self._booster = lgb.train(
                self._build_params(enriched.height),
                self._dataset(enriched),
                num_boost_round=num_rounds,
            )
        return self

    def raw_logits(self, starts: pl.DataFrame) -> np.ndarray:
        """Return calibrated per-starter fundamental logits (zeros before fitting)."""
        if starts.height == 0 or self._booster is None or self.best_iteration_ <= 0:
            return np.zeros(starts.height, dtype=np.float64)
        if self._submodels is not None and not all(
            col in starts.columns for col in SUBMODEL_FEATURES
        ):
            enriched = self._submodels.transform(starts)
        else:
            enriched = starts
        logits = np.asarray(
            self._booster.predict(
                raw_matrix(enriched, self.feature_cols_),
                raw_score=True,
                num_iteration=self.best_iteration_,
            ),
            dtype=np.float64,
        )
        return self._calibrator.apply(enriched, logits) if self.calibrate else logits

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Predict per-race normalized win probabilities and ranks."""
        if starts.height == 0 or self._booster is None or self.best_iteration_ <= 0:
            return uniform_probabilities(starts)
        return probabilities_from_logits(starts, self.raw_logits(starts))

    def _dataset(
        self,
        completed: pl.DataFrame,
        *,
        reference: lgb.Dataset | None = None,
    ) -> lgb.Dataset:
        segments = RaceSegments.from_sorted_race_ids(completed["race_id"])
        return lgb.Dataset(
            raw_matrix(completed, self.feature_cols_),
            label=segments.winner_targets(completed["is_winner"].to_numpy()),
            group=np.diff(segments.starts, append=completed.height),
            feature_name=list(self.feature_cols_),
            reference=reference,
        )

    def _tune_and_calibrate(self, inner_train: pl.DataFrame, inner_val: pl.DataFrame) -> int:
        train_ds = self._dataset(inner_train)
        val_ds = self._dataset(inner_val, reference=train_ds)

        evals: dict[str, dict[str, list[float]]] = {}
        callbacks: list[Any] = [lgb.record_evaluation(evals)]
        if self.early_stopping_rounds is not None:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))

        booster = lgb.train(
            self._build_params(inner_train.height),
            train_ds,
            num_boost_round=self.n_estimators,
            valid_sets=[val_ds],
            valid_names=["val"],
            feval=_race_log_loss_metric,
            callbacks=callbacks,
        )
        val_losses = evals.get("val", {}).get(_VAL_METRIC, [])
        best_rounds = int(np.argmin(val_losses)) + 1 if val_losses else 0

        if self.calibrate and best_rounds > 0:
            val_segments = RaceSegments.from_sorted_race_ids(inner_val["race_id"])
            val_targets = val_segments.winner_targets(inner_val["is_winner"].to_numpy())
            val_logits = np.asarray(
                booster.predict(
                    raw_matrix(inner_val, self.feature_cols_),
                    raw_score=True,
                    num_iteration=best_rounds,
                ),
                dtype=np.float64,
            )
            self._calibrator.fit(inner_val, val_logits, val_targets)

        return best_rounds

    def _build_params(self, num_rows: int) -> dict[str, Any]:
        return {
            "objective": _race_softmax_objective,
            "metric": "None",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_data_in_leaf": min(self.min_child_samples, max(1, num_rows // 4)),
            "lambda_l2": self.reg_lambda,
            "feature_fraction": self.feature_fraction,
            "seed": self.random_state,
            "feature_fraction_seed": self.random_state,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
        }

    def _resolve_feature_cols(self, df: pl.DataFrame) -> tuple[str, ...]:
        base = self._requested_features or feature_columns("none")
        candidates = (*base, *SUBMODEL_FEATURES) if self.use_submodels else base
        return tuple(dict.fromkeys(col for col in candidates if col in df.columns))


def _segments_of(dataset: lgb.Dataset) -> RaceSegments:
    sizes = np.asarray(dataset.get_group(), dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    return RaceSegments(codes=np.repeat(np.arange(sizes.size), sizes), starts=starts)


def _race_softmax_objective(
    scores: np.ndarray, dataset: lgb.Dataset
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and diagonal Hessian of per-race softmax cross-entropy."""
    probs = _segments_of(dataset).softmax(scores)
    targets = np.asarray(dataset.get_label(), dtype=np.float64)
    return probs - targets, np.maximum(probs * (1.0 - probs), _MIN_HESSIAN)


def _race_log_loss_metric(scores: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
    targets = np.asarray(dataset.get_label(), dtype=np.float64)
    return _VAL_METRIC, _segments_of(dataset).mean_log_loss(scores, targets), False
