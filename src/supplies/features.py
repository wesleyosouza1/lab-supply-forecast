"""Features that only use the past.

Rule: the row for month T may only depend on months <= T - horizon.
The tests in tests/test_features.py check this rule by changing the future.
"""
from collections.abc import Sequence
from functools import lru_cache
import calendar
import math

import polars as pl
from workalendar.registry import registry

KEYS = ["lab_id", "item_id"]


def _monthly_grid(df: pl.DataFrame, keys: list[str], date_column: str, value_column: str) -> pl.DataFrame:
    """Sum by group and month, with every month present and in order.

    Without the grid, shift(1) takes the previous row, which may not be the previous month.
    A month with no known value stays null, never zero.
    """
    months = pl.DataFrame({
        date_column: pl.date_range(df[date_column].min(), df[date_column].max(), "1mo", eager=True)
    })
    totals = df.group_by([*keys, date_column]).agg(
        pl.when(pl.col(value_column).count() > 0).then(pl.col(value_column).sum()).alias(value_column)
    )
    return (
        df.select(keys).unique().join(months, how="cross")
        .join(totals, on=[*keys, date_column], how="left")
        .sort([*keys, date_column])
    )


def lag_features(
    df: pl.DataFrame,
    date_column: str = "month",
    group_columns: Sequence[str] = tuple(KEYS),
    value_column: str = "demand",
    lags: Sequence[int] = (1, 2, 3, 4, 5, 6, 12),
) -> pl.DataFrame:
    """Calendar-month lags that do not depend on the order of the input rows."""
    if min(lags) < 1:
        raise ValueError("A lag below 1 would use the month being forecast.")
    keys = list(group_columns)
    grid = _monthly_grid(df, keys, date_column, value_column).with_columns(
        pl.col(value_column).shift(k).over(keys).alias(f"{value_column}_lag_{k}") for k in lags
    )
    return df.join(grid.drop(value_column), on=[*keys, date_column], how="left")


def seasonal_features(
    df: pl.DataFrame,
    prefix: str,
    date_column: str = "month",
    value_column: str = "demand",
    group_columns: Sequence[str] = (),
    period: int = 12,
    horizon: int = 1,
) -> pl.DataFrame:
    """Level, seasonality and recent deviation of a group, computed from the past only.

    {prefix}_level: average of the last `period` known months.
    {prefix}_seasonal: average relative deviation of the same month in previous years.
    {prefix}_recent: relative deviation of the last known month from the level.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    keys = list(group_columns)
    if not keys:
        df = df.with_columns(pl.lit(0).alias("_all"))
        keys = ["_all"]

    value = pl.col(value_column)
    grid = _monthly_grid(df, keys, date_column, value_column)
    # Moving average that ends in the month itself (never centered).
    grid = grid.with_columns(
        value.rolling_mean(period, min_samples=period // 2).over(keys).alias("_level")
    ).with_columns(
        pl.when(pl.col("_level") > 0).then(value / pl.col("_level") - 1).alias("_deviation")
    )
    years = [pl.col("_deviation").shift(period * y).over(keys) for y in (1, 2, 3) if period * y >= horizon]
    grid = grid.with_columns(
        pl.col("_level").shift(horizon).over(keys).alias(f"{prefix}_level"),
        pl.mean_horizontal(years).alias(f"{prefix}_seasonal"),
        pl.col("_deviation").shift(horizon).over(keys).alias(f"{prefix}_recent"),
    ).select([*keys, date_column, f"{prefix}_level", f"{prefix}_seasonal", f"{prefix}_recent"])
    return df.join(grid, on=[*keys, date_column], how="left").drop("_all", strict=False)


@lru_cache(maxsize=None)
def _count_days(state: str, year: int, month: int) -> tuple[int, int]:
    cal = registry.get(f"BR-{state}")()
    days = [d for d in calendar.Calendar().itermonthdates(year, month) if d.month == month]
    return sum(cal.is_working_day(d) for d in days), sum(cal.is_holiday(d) for d in days)


def calendar_features(df: pl.DataFrame, date_column: str = "month", state_column: str = "state") -> pl.DataFrame:
    """Working days and holidays by state. The calendar is known in advance, so nothing leaks."""
    base = df.select(date_column, state_column).unique()
    counts = [_count_days(state, d.year, d.month) for d, state in base.iter_rows()]
    angle = pl.col(date_column).dt.month() * 2 * math.pi / 12
    base = base.with_columns(
        pl.Series("working_days", [c[0] for c in counts]),
        pl.Series("holidays", [c[1] for c in counts]),
        angle.sin().alias("month_sin"),
        angle.cos().alias("month_cos"),
    )
    return df.join(base, on=[date_column, state_column], how="left")


def build_features(df: pl.DataFrame, horizon: int = 1) -> pl.DataFrame:
    """All model features. There is no fill_null(-1): XGBoost handles nulls."""
    lags = sorted({*range(horizon, horizon + 6), 12, 13})
    df = lag_features(df, lags=lags)
    for prefix, group in {
        "overall": [], "item": ["item_id"], "rep": ["sales_rep"], "lab": ["lab_id"], "series": KEYS,
    }.items():
        df = seasonal_features(df, prefix, group_columns=group, horizon=horizon)
    return calendar_features(df)
