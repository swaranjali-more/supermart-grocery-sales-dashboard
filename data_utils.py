"""Data loading, validation, and reusable calculations for the Supermart dashboard."""
from __future__ import annotations

from pathlib import Path
import re
from typing import BinaryIO

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "Order ID",
    "Category",
    "Sub Category",
    "City",
    "Order Date",
    "Region",
    "Sales",
    "Discount",
    "Profit",
    "State",
]

ALIASES = {
    "orderid": "Order ID",
    "order_id": "Order ID",
    "customername": "Customer Name",
    "customer_name": "Customer Name",
    "category": "Category",
    "subcategory": "Sub Category",
    "sub_category": "Sub Category",
    "city": "City",
    "orderdate": "Order Date",
    "order_date": "Order Date",
    "region": "Region",
    "sales": "Sales",
    "discount": "Discount",
    "profit": "Profit",
    "state": "State",
    "productname": "Product Name",
    "product_name": "Product Name",
    "product": "Product Name",
    "itemname": "Product Name",
    "item_name": "Product Name",
}


def _normalise_column_name(name: object) -> str:
    raw = str(name).strip()
    compact = re.sub(r"[^a-z0-9]+", "", raw.lower())
    underscored = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    return ALIASES.get(compact, ALIASES.get(underscored, raw))


def _parse_mixed_order_dates(values: pd.Series) -> pd.Series:
    """Parse the dataset's mixed date formats without dropping valid dates.

    The supplied file uses DD-MM-YYYY for hyphenated dates and M/D/YYYY for
    slash-separated dates. ISO dates are also accepted for replacement files.
    """
    text = values.astype("string").str.strip()
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")

    slash_mask = text.str.contains("/", na=False)
    dash_mask = text.str.contains("-", na=False)
    iso_mask = text.str.match(r"^\d{4}-\d{1,2}-\d{1,2}$", na=False)
    dmy_mask = dash_mask & ~iso_mask

    if slash_mask.any():
        result.loc[slash_mask] = pd.to_datetime(
            text.loc[slash_mask], format="mixed", dayfirst=False, errors="coerce"
        )
    if dmy_mask.any():
        result.loc[dmy_mask] = pd.to_datetime(
            text.loc[dmy_mask], format="mixed", dayfirst=True, errors="coerce"
        )
    if iso_mask.any():
        result.loc[iso_mask] = pd.to_datetime(
            text.loc[iso_mask], format="%Y-%m-%d", errors="coerce"
        )
    return result


def prepare_dataframe(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Standardise columns and types; return prepared data and quality profile."""
    df = raw.copy()
    original_columns = list(df.columns)
    df.columns = [_normalise_column_name(c) for c in df.columns]

    # Keep the first instance if a source file has duplicate column labels.
    df = df.loc[:, ~pd.Index(df.columns).duplicated()].copy()
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: " + ", ".join(missing_columns)
        )

    for col in ["Order ID", "Category", "Sub Category", "City", "Region", "State"]:
        df[col] = df[col].astype("string").str.strip()

    # Preserve the original raw date text for quality reporting.
    raw_dates = df["Order Date"].copy()
    parsed_dates = _parse_mixed_order_dates(raw_dates)
    date_parse_failures = int((parsed_dates.isna() & raw_dates.notna()).sum())
    df["Order Date"] = parsed_dates

    for col in ["Sales", "Discount", "Profit"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Discount"] = df["Discount"].clip(lower=0)
    df = df.replace({pd.NA: np.nan})

    invalid_required = df[REQUIRED_COLUMNS].isna().any(axis=1)
    invalid_rows = int(invalid_required.sum())
    if invalid_rows:
        df = df.loc[~invalid_required].copy()

    if df.empty:
        raise ValueError("No usable rows remain after validating required fields.")

    df["Profit Margin"] = np.where(df["Sales"] != 0, df["Profit"] / df["Sales"], np.nan)
    df["Month"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()
    df["Year"] = df["Order Date"].dt.year

    # The supplied source has no Product Name. Sub-category is the correct
    # available level for product-performance analysis.
    product_column = "Product Name" if "Product Name" in df.columns else None
    analysis_product_dimension = product_column or "Sub Category"

    quality = {
        "source_rows": int(len(raw)),
        "usable_rows": int(len(df)),
        "invalid_rows_removed": invalid_rows,
        "column_count": int(len(original_columns)),
        "missing_values_after_cleaning": int(df.isna().sum().sum()),
        "source_missing_values": int(raw.isna().sum().sum()),
        "duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_order_ids": int(df["Order ID"].duplicated().sum()),
        "states": sorted(df["State"].dropna().astype(str).unique().tolist()),
        "regions": sorted(df["Region"].dropna().astype(str).unique().tolist()),
        "categories": sorted(df["Category"].dropna().astype(str).unique().tolist()),
        "sub_categories": sorted(df["Sub Category"].dropna().astype(str).unique().tolist()),
        "cities": sorted(df["City"].dropna().astype(str).unique().tolist()),
        "date_min": df["Order Date"].min(),
        "date_max": df["Order Date"].max(),
        "date_parse_failures": date_parse_failures,
        "product_column": product_column,
        "analysis_product_dimension": analysis_product_dimension,
        "has_quantity": any(str(c).strip().lower() in {"quantity", "qty", "units"} for c in original_columns),
    }
    return df, quality


def load_csv(source: str | Path | BinaryIO) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(source)
    return prepare_dataframe(raw)


def indian_number(value: float, decimals: int = 0) -> str:
    """Format a number using Indian digit grouping."""
    if pd.isna(value):
        return "—"
    sign = "-" if value < 0 else ""
    absolute = abs(float(value))
    rendered = f"{absolute:.{decimals}f}"
    whole, dot, fraction = rendered.partition(".")
    if len(whole) > 3:
        last_three = whole[-3:]
        head = whole[:-3]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [last_three])
    return f"{sign}{whole}{dot}{fraction}"


def currency(value: float, decimals: int = 0) -> str:
    return f"₹{indian_number(value, decimals)}"


def profit_margin(frame: pd.DataFrame) -> float:
    total_sales = frame["Sales"].sum()
    return float(frame["Profit"].sum() / total_sales) if total_sales else 0.0


def aggregate_dimension(frame: pd.DataFrame, dimension: str) -> pd.DataFrame:
    result = (
        frame.groupby(dimension, dropna=False)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum"),
            Transactions=("Order ID", "nunique"),
            Average_Discount=("Discount", "mean"),
        )
        .reset_index()
    )
    result["Profit Margin"] = np.where(result["Sales"] != 0, result["Profit"] / result["Sales"], np.nan)
    return result