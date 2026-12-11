"""LightGBM tabular ML ranking model for trotting race winner prediction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from src.features.pipeline import MarketInfo, feature_columns
from src.models.conditional_logit import ConditionalLogitModel
from src.models.race_softmax import (
    RaceSegments,
    chronological_holdout,
    completed_training_starts,
    fit_softmax_temperature,
    probabilities_from_logits,
    raw_matrix,
    uniform_probabilities,
)

_MIN_VAL_RACES = 25
_MIN_HESSIAN = 1e-6
_VAL_METRIC = "race_log_loss"


class LightGBMRankingModel:
    """Gradient-boosted trees correcting a conditional logit, trained on race log-loss.

    A conditional logit supplies the starting utilities; LightGBM then boosts the
    residual with a per-race softmax objective, so trees only have to learn what the
    linear model misses (non-linearities and interactions). The number of boosting
    rounds and the softmax temperature come from a chronological inner holdout; when
    boosting does not improve the holdout, the model falls back to the logit alone.
    """

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] | None = None,
        market: MarketInfo = "bet_distribution",
        random_state: int = 42,
        n_estimators: int = 400,
        learning_rate: float = 0.03,
        num_leaves: int = 4,
        max_depth: int = -1,
        min_child_samples: int = 100,
        reg_lambda: float = 10.0,
        feature_fraction: float = 0.5,
        early_stopping_rounds: int | None = 40,
        val_fraction: float = 0.2,
        calibrate: bool = False,
        base_l2_reg: float = 0.005,
        name: str = "lightgbm",
    ) -> None:
        self._requested_features = tuple(feature_cols) if feature_cols is not None else None
        self.market: MarketInfo = market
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
        self.base_l2_reg = base_l2_reg
        self.name = name
        self.feature_cols_: tuple[str, ...] = ()
        self._base: ConditionalLogitModel | None = None
        self._booster: lgb.Booster | None = None
        self.temperature_: float = 1.0
        self.best_iteration_: int = 0

    def fit(self, train_starts: pl.DataFrame) -> LightGBMRankingModel:
        """Fit the logit base and boosted residual on completed training races."""
        self.feature_cols_ = self._resolve_feature_cols(train_starts)
        self._base = None
        self._booster = None
        self.temperature_ = 1.0
        self.best_iteration_ = 0
        if not self.feature_cols_:
            return self

        completed = completed_training_starts(train_starts)
        if completed.height < 4:
            return self

        num_rounds = self.n_estimators
        split = chronological_holdout(completed, self.val_fraction, min_races=_MIN_VAL_RACES)
        if split is not None:
            num_rounds, self.temperature_ = self._tune_rounds_and_temperature(*split)

        self._base = self._new_base().fit(completed)
        self.best_iteration_ = num_rounds
        if num_rounds > 0:
            self._booster = lgb.train(
                self._build_params(completed.height),
                self._dataset(completed, self._base),
                num_boost_round=num_rounds,
            )
        return self

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Predict per-race softmax-normalized win probabilities and ranks."""
        if starts.height == 0 or self._base is None:
            return uniform_probabilities(starts)
        logits = self._logits(starts, self._base, self._booster, self.best_iteration_)
        return probabilities_from_logits(starts, logits / max(self.temperature_, 1e-6))

    def _new_base(self) -> ConditionalLogitModel:
        # The combined utilities are calibrated once, after boosting.
        return ConditionalLogitModel(market=self.market, l2_reg=self.base_l2_reg, calibrate=False)

    def _dataset(
        self,
        completed: pl.DataFrame,
        base: ConditionalLogitModel,
        *,
        reference: lgb.Dataset | None = None,
    ) -> lgb.Dataset:
        segments = RaceSegments.from_sorted_race_ids(completed["race_id"])
        return lgb.Dataset(
            raw_matrix(completed, self.feature_cols_),
            label=segments.winner_targets(completed["is_winner"].to_numpy()),
            group=np.diff(segments.starts, append=completed.height),
            init_score=base.utilities(completed),
            feature_name=list(self.feature_cols_),
            reference=reference,
        )

    def _logits(
        self,
        starts: pl.DataFrame,
        base: ConditionalLogitModel,
        booster: lgb.Booster | None,
        num_rounds: int,
    ) -> np.ndarray:
        logits = base.utilities(starts)
        if booster is not None and num_rounds > 0:
            logits = logits + np.asarray(
                booster.predict(
                    raw_matrix(starts, self.feature_cols_),
                    raw_score=True,
                    num_iteration=num_rounds,
                ),
                dtype=np.float64,
            )
        return logits

    def _tune_rounds_and_temperature(
        self, inner_train: pl.DataFrame, inner_val: pl.DataFrame
    ) -> tuple[int, float]:
        base = self._new_base().fit(inner_train)
        train_ds = self._dataset(inner_train, base)
        val_ds = self._dataset(inner_val, base, reference=train_ds)

        val_segments = RaceSegments.from_sorted_race_ids(inner_val["race_id"])
        val_targets = val_segments.winner_targets(inner_val["is_winner"].to_numpy())
        base_loss = val_segments.mean_log_loss(base.utilities(inner_val), val_targets)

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
        if not val_losses or val_losses[best_rounds - 1] >= base_loss:
            best_rounds = 0

        temperature = 1.0
        if self.calibrate:
            temperature = fit_softmax_temperature(
                val_segments, self._logits(inner_val, base, booster, best_rounds), val_targets
            )
        return best_rounds, temperature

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
        candidates = self._requested_features or feature_columns(self.market)
        return tuple(col for col in candidates if col in df.columns)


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
