from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from warehouse_ml.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass(frozen=True)
class ModelPipelineConfig:
    model_alpha: float = 1.0
    use_log_target: bool = True


def build_model_pipeline(config: ModelPipelineConfig) -> Pipeline | TransformedTargetRegressor:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    estimator = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", Ridge(alpha=config.model_alpha)),
        ]
    )

    if not config.use_log_target:
        return estimator

    return TransformedTargetRegressor(
        regressor=estimator,
        func=np.log1p,
        inverse_func=np.expm1,
    )
