"""Conditional logit (Plackett-Luce) model for race winner prediction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.optimize import minimize

from src.features.pipeline import FEATURE_COLUMNS
from src.models.base import normalize_race_probabilities


class ConditionalLogitModel:
    """McFadden conditional logit model with L2 regularization.

    Models per-race win probabilities via softmax over linear utilities:
    ``P(i wins race r) = exp(w · x_{r,i}) / sum_j exp(w · x_{r,j})``.
    """

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] | None = None,
        l2_reg: float = 1.0,
        name: str = "conditional_logit",
    ) -> None:
        self._requested_features = tuple(feature_cols) if feature_cols is not None else None
        self.l2_reg = l2_reg
        self.name = name
        self.feature_cols_: tuple[str, ...] = ()
        self.weights_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None

    def fit(self, train_starts: pl.DataFrame) -> ConditionalLogitModel:
        """Fit conditional logit weights on completed non-scratched training races."""
        self.feature_cols_ = self._resolve_feature_cols(train_starts)
        if not self.feature_cols_:
            self.weights_ = np.zeros(0, dtype=np.float64)
            return self

        active = train_starts.filter(
            ~pl.col("scratched").fill_null(False) & pl.col("is_winner").is_not_null()
        )
        if active.height == 0:
            self.weights_ = np.zeros(len(self.feature_cols_), dtype=np.float64)
            self.means_ = np.zeros(len(self.feature_cols_), dtype=np.float64)
            self.stds_ = np.ones(len(self.feature_cols_), dtype=np.float64)
            return self

        x_raw = _extract_matrix(active, self.feature_cols_)
        means = np.mean(x_raw, axis=0)
        stds = np.std(x_raw, axis=0)
        stds = np.where(stds > 1e-8, stds, 1.0)
        x_scaled = (x_raw - means) / stds

        race_ids = active["race_id"].to_list()
        winners = active["is_winner"].to_numpy().astype(np.bool_)

        race_groups: list[tuple[np.ndarray, np.ndarray]] = []
        indices_by_race: dict[str, list[int]] = {}
        for idx, rid in enumerate(race_ids):
            indices_by_race.setdefault(str(rid), []).append(idx)

        for idxs in indices_by_race.values():
            idx_arr = np.array(idxs, dtype=np.int64)
            win_mask = winners[idx_arr]
            if np.any(win_mask):
                race_groups.append((x_scaled[idx_arr], win_mask.astype(np.float64)))

        self.means_ = means
        self.stds_ = stds
        if not race_groups:
            self.weights_ = np.zeros(len(self.feature_cols_), dtype=np.float64)
            return self

        num_races = float(len(race_groups))
        l2 = self.l2_reg

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            total_loss = 0.0
            grad = np.zeros_like(w)
            for x_r, y_r in race_groups:
                y_norm = y_r / np.sum(y_r)
                logits = x_r @ w
                logits = logits - np.max(logits)
                exp_logits = np.exp(logits)
                probs = exp_logits / np.sum(exp_logits)
                total_loss -= float(np.sum(y_norm * np.log(np.clip(probs, 1e-15, 1.0))))
                grad += x_r.T @ (probs - y_norm)

            avg_loss = total_loss / num_races + 0.5 * l2 * float(np.dot(w, w))
            avg_grad = grad / num_races + l2 * w
            return avg_loss, avg_grad

        result = minimize(
            loss_and_grad,
            x0=np.zeros(len(self.feature_cols_), dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
        )
        self.weights_ = result.x.astype(np.float64)
        return self

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Predict per-race normalized win probabilities and ranks."""
        if starts.height == 0 or self.weights_ is None or len(self.feature_cols_) == 0:
            scored = starts.with_columns(pl.lit(1.0, dtype=pl.Float64()).alias("_raw_score"))
            return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")

        assert self.means_ is not None and self.stds_ is not None
        x_raw = _extract_matrix(starts, self.feature_cols_)
        x_scaled = (x_raw - self.means_) / self.stds_
        logits = x_scaled @ self.weights_

        # Shift logits per race for numerical stability before exp().
        scored = (
            starts.with_columns(pl.Series("_logit", logits))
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
