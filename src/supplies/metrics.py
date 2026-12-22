"""Forecast and inventory metrics."""
import numpy as np
import polars as pl


def wmape(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(actual - forecast).sum() / np.abs(actual).sum())


def bias(actual, forecast) -> float:
    """Positive: forecast too high. Negative: forecast too low."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float((forecast - actual).sum() / actual.sum())


def simulate_inventory(actual, forecast, margin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Ending stock and shortage for each month of a series, starting with no stock.

    Each month's shipment tops the stock up to the forecast plus margin. Any shortage becomes a corrective shipment.
    """
    stock, stocks, shortages = 0.0, [], []
    for a, f in zip(actual, forecast, strict=True):
        available = max(stock, f * (1 + margin))
        shortages.append(max(a - available, 0.0))
        stock = max(available - a, 0.0)
        stocks.append(stock)
    return np.array(stocks), np.array(shortages)


def summarize_inventory(df: pl.DataFrame, column: str, margin: float = 0.0) -> dict[str, float]:
    stocks, shortages = [], []
    for _, series in df.sort("month").group_by("lab_id", "item_id", maintain_order=True):
        stock, shortage = simulate_inventory(series["demand"], series[column], margin)
        stocks.append(stock)
        shortages.append(shortage)
    total = df["demand"].sum()
    shortage = np.concatenate(shortages)
    return {
        "stockout_%_series_months": 100 * float((shortage > 0).mean()),
        "unmet_demand_%": 100 * float(shortage.sum() / total),
        "average_stock_%_demand": 100 * float(np.concatenate(stocks).sum() / total),
    }
