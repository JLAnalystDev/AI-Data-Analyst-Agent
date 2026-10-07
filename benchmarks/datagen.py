"""Deterministic, business-realistic synthetic datasets for the benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REGIONS = ["West", "East", "Central", "South"]
SEGMENTS = ["Consumer", "Corporate", "Home Office"]
CATEGORIES = ["Furniture", "Office Supplies", "Technology"]
SUB_CATEGORIES = [
    "Bookcases", "Chairs", "Tables", "Furnishings", "Binders", "Paper",
    "Art", "Labels", "Storage", "Appliances", "Phones", "Copiers",
    "Machines", "Accessories", "Fasteners", "Supplies", "Envelopes",
]
SHIP_MODES = ["Standard Class", "Second Class", "First Class", "Same Day"]

DEFAULT_DATE_COLUMNS = ["Order Date", "Ship Date"]
DEFAULT_COLUMNS = [
    "Order ID",
    "Order Date",
    "Ship Date",
    "Segment",
    "Region",
    "Category",
    "Sub-Category",
    "Ship Mode",
    "Sales",
    "Quantity",
    "Discount",
    "Profit",
]


def synthesize_df(rows: int, seed: int = 0) -> pd.DataFrame:
    """Return a deterministic Superstore-like frame with ``rows`` rows."""
    rng = np.random.default_rng(seed)
    order_day_span = (pd.Timestamp("2025-07-31") - pd.Timestamp("2021-01-01")).days
    order_offset = rng.integers(0, int(order_day_span), size=rows)
    order_date = pd.Timestamp("2021-01-01") + pd.to_timedelta(order_offset, unit="D")
    ship_date = order_date + pd.to_timedelta(rng.integers(1, 7, size=rows), unit="D")

    sales = np.maximum(1.0, rng.lognormal(mean=np.log(220.0), sigma=0.85, size=rows))
    quantity = rng.integers(1, 8, size=rows).astype(np.int64)
    discount = (rng.integers(0, 13, size=rows).astype(np.float64)) * 0.05
    profit = (0.30 - discount) * sales + rng.normal(0.0, 24.0, size=rows)

    identifiers = np.char.zfill(np.arange(rows).astype(str), 9)
    order_ids = np.char.add(np.full(rows, "ORD-", dtype=np.str_), identifiers)

    def category_pool(values: List[str]) -> np.ndarray:
        return rng.choice(np.asarray(values, dtype=object), size=rows)

    return pd.DataFrame(
        {
            "Order ID": order_ids,
            "Order Date": order_date,
            "Ship Date": ship_date,
            "Segment": category_pool(SEGMENTS),
            "Region": category_pool(REGIONS),
            "Category": category_pool(CATEGORIES),
            "Sub-Category": category_pool(SUB_CATEGORIES),
            "Ship Mode": category_pool(SHIP_MODES),
            "Sales": sales,
            "Quantity": quantity,
            "Discount": discount,
            "Profit": profit,
        }
    )


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def read_csv(path: Path, parse_dates: bool = True) -> pd.DataFrame:
    if parse_dates:
        return pd.read_csv(path, parse_dates=DEFAULT_DATE_COLUMNS)
    return pd.read_csv(path)