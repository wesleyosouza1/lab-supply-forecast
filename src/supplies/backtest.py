"""Month-by-month backtest: for each month, train only on what was already known and forecast it.

Usage: python -m supplies.backtest [--months 12] [--horizon 1]
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from .data import generate_data
from .features import build_features
from .legacy import build_leaky_features
from .metrics import bias, summarize_inventory, wmape

EXCLUDED = ["demand", "month", "state"]
PARAMS = {"n_estimators": 180, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8,
          "colsample_bytree": 0.8, "min_child_weight": 5, "random_state": 42}
# What the old job actually ran (100 trees, because num_boost_round was ignored).
OLD_PARAMS = {"n_estimators": 100, "max_depth": 8, "min_child_weight": 4,
              "learning_rate": 0.29333721634561016, "gamma": 2.672433412630305,
              "colsample_bytree": 0.5171285672219947, "reg_alpha": 1.5249447548146196,
              "reg_lambda": 0.00014141808044747692, "subsample": 0.6872063579835448, "random_state": 42}


def train_and_forecast(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    """Forecast the ratio of demand to the series' recent level, then convert back to units.

    The ratio puts small and large series on the same scale. The weight restores the importance of volume.
    """
    columns = [c for c in train.columns if c not in EXCLUDED]
    # Only train where the level is known; without it there is no ratio to compute.
    train = train.filter(pl.col("demand").is_not_null() & (pl.col("series_level") > 0))
    level = train["series_level"].to_numpy()

    def x(d):
        scaled = [c for c in columns if c.startswith("demand_lag_")]
        return d.select(columns).with_columns(pl.col(scaled) / pl.col("series_level")).to_numpy()

    model = xgb.XGBRegressor(objective="reg:absoluteerror", **PARAMS)
    model.fit(x(train), train["demand"].to_numpy() / level, sample_weight=level)
    forecast = model.predict(x(test)) * test["series_level"].fill_null(0).to_numpy()
    return np.clip(forecast, 0, None)


def _old_model(features: pl.DataFrame, month) -> pl.DataFrame:
    columns = [c for c in features.columns if c not in EXCLUDED]
    train, test = features.filter(pl.col("month") < month), features.filter(pl.col("month") == month)
    model = xgb.XGBRegressor(**OLD_PARAMS).fit(train.select(columns).to_numpy(), train["demand"].to_numpy())
    # Same cap as the old job: +-20% around the min and max of the last 3 months.
    last = pl.concat_list([f"demand_lag_{k}" for k in (1, 2, 3)])
    return test.select(
        "month", "lab_id", "item_id",
        pl.Series("forecast", np.clip(model.predict(test.select(columns).to_numpy()), 0, None)),
        (last.list.min() * 0.8).alias("low"), (last.list.max() * 1.2).alias("high"),
    )


def run(df: pl.DataFrame, months: int = 12, horizon: int = 1, include_old: bool = True) -> pl.DataFrame:
    keys = ["month", "lab_id", "item_id"]
    parts = []
    full_history_features = build_leaky_features(df) if include_old else None
    capped = pl.col("forecast").clip(pl.col("low"), pl.col("high"))
    for month in df["month"].unique().sort().to_list()[-months:]:
        cutoff = pl.lit(month).dt.offset_by(f"-{horizon}mo")
        # Everything after the cutoff is erased BEFORE any feature is computed.
        visible = df.filter(pl.col("month") <= month).with_columns(
            pl.when(pl.col("month") <= cutoff).then(pl.col("demand")).alias("demand")
        )
        features = build_features(visible, horizon)
        test = features.filter(pl.col("month") == month)
        result = test.select(
            *keys,
            pl.col(f"demand_lag_{horizon}").alias("last_month"),
            pl.mean_horizontal([f"demand_lag_{k}" for k in range(horizon, horizon + 3)]).alias("moving_average_3m"),
            pl.Series("xgb_fixed", train_and_forecast(features.filter(pl.col("month") <= cutoff), test)),
        )
        if include_old:
            old = _old_model(build_leaky_features(visible), month)
            # Same old model with only the features swapped: isolates the effect of the fix.
            mixed = _old_model(features.filter(pl.col("month") <= month), month)
            illusion = _old_model(full_history_features, month)
            result = (
                result.join(old.select(*keys, capped.alias("xgb_old")), on=keys, how="left")
                .join(mixed.select(*keys, capped.alias("xgb_old_with_new_features")), on=keys, how="left")
                .join(illusion.select(*keys, pl.col("forecast").alias("xgb_old_leaky_validation")), on=keys, how="left")
            )
        parts.append(result)
    forecasts = pl.concat(parts).join(df.select(*keys, "demand"), on=keys)
    # Only compare rows where every model has a forecast.
    return forecasts.drop_nulls()


def summarize(forecasts: pl.DataFrame, margin: float = 0.0) -> pl.DataFrame:
    models = [c for c in forecasts.columns if c not in ("month", "lab_id", "item_id", "demand")]
    return pl.DataFrame([
        {"model": m, "wmape_%": 100 * wmape(forecasts["demand"], forecasts[m]),
         "bias_%": 100 * bias(forecasts["demand"], forecasts[m]), **summarize_inventory(forecasts, m, margin)}
        for m in models
    ]).with_columns(pl.selectors.float().round(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=1)
    args = parser.parse_args()
    # The old model only existed with horizon 1.
    forecasts = run(generate_data(), args.months, args.horizon, include_old=args.horizon == 1)
    folder = Path("reports")
    folder.mkdir(exist_ok=True)
    forecasts.write_csv(folder / f"forecasts_h{args.horizon}.csv")
    table = summarize(forecasts)
    table.write_csv(folder / f"metrics_h{args.horizon}.csv")
    with pl.Config(tbl_cols=-1, tbl_width_chars=160, fmt_str_lengths=40):
        print(table)


if __name__ == "__main__":
    main()
