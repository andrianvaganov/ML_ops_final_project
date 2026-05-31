from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class RidgeDemandModel:
    feature_names: list[str]
    coefficients: list[float]
    intercept: float
    feature_means: list[float]
    feature_scales: list[float]
    alpha: float

    @classmethod
    def fit(cls, features: pd.DataFrame, target: pd.Series, alpha: float = 1.0) -> "RidgeDemandModel":
        feature_names = list(features.columns)
        x = features.to_numpy(dtype=float)
        y = target.to_numpy(dtype=float)

        means = x.mean(axis=0)
        scales = x.std(axis=0)
        scales[scales == 0] = 1.0
        x_scaled = (x - means) / scales
        x_design = np.column_stack([np.ones(len(x_scaled)), x_scaled])

        regularization = np.eye(x_design.shape[1]) * alpha
        regularization[0, 0] = 0.0

        weights = np.linalg.pinv(x_design.T @ x_design + regularization) @ x_design.T @ y

        return cls(
            feature_names=feature_names,
            coefficients=weights[1:].astype(float).tolist(),
            intercept=float(weights[0]),
            feature_means=means.astype(float).tolist(),
            feature_scales=scales.astype(float).tolist(),
            alpha=alpha,
        )

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        missing_features = set(self.feature_names) - set(features.columns)
        if missing_features:
            raise ValueError(f"Missing model features: {sorted(missing_features)}")

        ordered_features = features[self.feature_names]
        x = ordered_features.to_numpy(dtype=float)
        means = np.array(self.feature_means, dtype=float)
        scales = np.array(self.feature_scales, dtype=float)
        coefficients = np.array(self.coefficients, dtype=float)
        predictions = self.intercept + ((x - means) / scales) @ coefficients
        return np.clip(predictions, a_min=0, a_max=None)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RidgeDemandModel":
        return cls(
            feature_names=list(payload["feature_names"]),
            coefficients=[float(value) for value in payload["coefficients"]],
            intercept=float(payload["intercept"]),
            feature_means=[float(value) for value in payload["feature_means"]],
            feature_scales=[float(value) for value in payload["feature_scales"]],
            alpha=float(payload["alpha"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "ridge_regression",
            "target": "demand_units",
            "feature_names": self.feature_names,
            "coefficients": self.coefficients,
            "intercept": self.intercept,
            "feature_means": self.feature_means,
            "feature_scales": self.feature_scales,
            "alpha": self.alpha,
        }
