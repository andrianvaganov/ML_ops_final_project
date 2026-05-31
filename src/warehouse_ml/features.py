import numpy as np
import pandas as pd


TARGET_COLUMN = "demand_units"


def build_feature_matrix(records: pd.DataFrame) -> pd.DataFrame:
    data = records.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["day_of_week"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month
    data["day_of_year"] = data["date"].dt.dayofyear
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["day_of_year_sin"] = np.sin(2 * np.pi * data["day_of_year"] / 365)
    data["day_of_year_cos"] = np.cos(2 * np.pi * data["day_of_year"] / 365)
    data["log_price"] = np.log1p(data["price"])
    data["log_base_price"] = np.log1p(data["base_price"])
    data["log_inventory_on_hand"] = np.log1p(data["inventory_on_hand"])
    data["log_product_popularity"] = np.log1p(data["product_popularity"])
    data["log_traffic_index"] = np.log1p(data["traffic_index"])
    data["log_assortment_size"] = np.log1p(data["assortment_size"])

    numeric_columns = [
        "store_id",
        "product_id",
        "promo",
        "price",
        "inventory_on_hand",
        "base_price",
        "shelf_life_days",
        "product_popularity",
        "traffic_index",
        "assortment_size",
        "day_of_week",
        "month",
        "day_of_year_sin",
        "day_of_year_cos",
        "is_weekend",
        "log_price",
        "log_base_price",
        "log_inventory_on_hand",
        "log_product_popularity",
        "log_traffic_index",
        "log_assortment_size",
    ]
    categorical_columns = ["category", "region", "store_type"]

    features = data[numeric_columns + categorical_columns]
    features = pd.get_dummies(features, columns=categorical_columns, drop_first=False, dtype=float)
    return features.astype(float)


def build_features(orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = build_feature_matrix(orders)
    target = orders[TARGET_COLUMN].astype(float)
    return features, target


def split_by_date(
    orders: pd.DataFrame,
    validation_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    sorted_dates = pd.Series(pd.to_datetime(orders["date"]).sort_values().unique())
    split_index = int(len(sorted_dates) * (1 - validation_fraction))
    cutoff_date = sorted_dates.iloc[split_index]

    train = orders[pd.to_datetime(orders["date"]) < cutoff_date].copy()
    validation = orders[pd.to_datetime(orders["date"]) >= cutoff_date].copy()

    if train.empty or validation.empty:
        raise ValueError("Train/validation split produced an empty dataset")

    return train, validation
