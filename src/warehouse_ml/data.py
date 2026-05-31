from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DataConfig:
    """Synthetic data settings for the educational MVP."""

    start_date: str = "2025-01-01"
    days: int = 180
    stores: int = 6
    products: int = 18
    random_seed: int = 42


def generate_products(config: DataConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    categories = np.array(["fresh", "grocery", "household", "seasonal"])

    rows = []
    for product_id in range(1, config.products + 1):
        category = categories[(product_id - 1) % len(categories)]
        base_price = rng.uniform(80, 900)
        shelf_life_days = {
            "fresh": 5,
            "grocery": 120,
            "household": 365,
            "seasonal": 45,
        }[category]
        rows.append(
            {
                "product_id": product_id,
                "category": category,
                "base_price": round(float(base_price), 2),
                "shelf_life_days": shelf_life_days,
                "product_popularity": rng.uniform(0.7, 1.6),
            }
        )

    return pd.DataFrame(rows)


def generate_stores(config: DataConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + 1)
    regions = np.array(["central", "north", "south"])
    store_types = np.array(["small", "standard", "flagship"])

    rows = []
    for store_id in range(1, config.stores + 1):
        store_type = store_types[(store_id - 1) % len(store_types)]
        rows.append(
            {
                "store_id": store_id,
                "region": regions[(store_id - 1) % len(regions)],
                "store_type": store_type,
                "traffic_index": round(float(rng.uniform(0.8, 1.45)), 3),
                "assortment_size": {"small": 0.85, "standard": 1.0, "flagship": 1.25}[store_type],
            }
        )

    return pd.DataFrame(rows)


def generate_orders(config: DataConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed + 2)
    products = generate_products(config)
    stores = generate_stores(config)
    dates = pd.date_range(config.start_date, periods=config.days, freq="D")

    rows = []
    for date in dates:
        day_of_week = date.dayofweek
        weekend_multiplier = 1.25 if day_of_week >= 5 else 1.0
        month_angle = 2 * np.pi * date.dayofyear / 365
        seasonal_multiplier = 1 + 0.18 * np.sin(month_angle)

        for _, store in stores.iterrows():
            for _, product in products.iterrows():
                promo = rng.random() < 0.12
                promo_multiplier = 1.45 if promo else 1.0
                category_multiplier = {
                    "fresh": 1.3,
                    "grocery": 1.0,
                    "household": 0.75,
                    "seasonal": 1.1 + 0.3 * np.sin(month_angle),
                }[product["category"]]

                expected_demand = (
                    32
                    * store["traffic_index"]
                    * store["assortment_size"]
                    * product["product_popularity"]
                    * category_multiplier
                    * seasonal_multiplier
                    * weekend_multiplier
                    * promo_multiplier
                )
                demand_units = max(0, int(rng.poisson(expected_demand)))

                inventory_noise = rng.normal(loc=1.05, scale=0.35)
                inventory_on_hand = max(0, int(expected_demand * inventory_noise))
                units_sold = min(demand_units, inventory_on_hand)
                stockout = int(demand_units > inventory_on_hand)

                rows.append(
                    {
                        "date": date,
                        "store_id": int(store["store_id"]),
                        "product_id": int(product["product_id"]),
                        "promo": int(promo),
                        "price": round(
                            float(product["base_price"] * (0.9 if promo else 1.0)),
                            2,
                        ),
                        "inventory_on_hand": inventory_on_hand,
                        "demand_units": demand_units,
                        "units_sold": units_sold,
                        "stockout": stockout,
                    }
                )

    orders = pd.DataFrame(rows)
    return orders.merge(products, on="product_id").merge(stores, on="store_id")


def validate_orders(orders: pd.DataFrame) -> None:
    required_columns = {
        "date",
        "store_id",
        "product_id",
        "promo",
        "price",
        "inventory_on_hand",
        "demand_units",
        "units_sold",
        "category",
        "region",
        "store_type",
    }
    missing_columns = required_columns - set(orders.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if orders.empty:
        raise ValueError("Orders dataset is empty")

    non_negative_columns = ["price", "inventory_on_hand", "demand_units", "units_sold"]
    for column in non_negative_columns:
        if (orders[column] < 0).any():
            raise ValueError(f"Column {column} contains negative values")

    if orders[["store_id", "product_id", "date"]].isna().any().any():
        raise ValueError("Primary business keys contain null values")

    duplicates = orders.duplicated(["date", "store_id", "product_id"]).sum()
    if duplicates:
        raise ValueError(f"Dataset contains duplicate date/store/product rows: {duplicates}")
