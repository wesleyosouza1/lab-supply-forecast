"""Old version of the seasonal features, kept only to measure the effect of the leak. Do not use."""
import polars as pl

LAGS = range(1, 25)


def leaky_seasonal_features(df: pl.DataFrame, prefix: str, group: list[str]) -> pl.DataFrame:
    keys = group or ["_all"]
    if not group:
        df = df.with_columns(pl.lit(0).alias("_all"))
    g = df.group_by([*keys, "month"]).agg(pl.col("demand").sum()).sort([*keys, "month"])
    # BUG 1: shift(-6) centers the moving average, so the trend uses 6 months of the future.
    g = g.with_columns(
        pl.col("demand").rolling_mean(12).rolling_mean(2).shift(-6).over(keys).alias("t")
    ).with_columns((pl.col("demand") - pl.col("t")).alias("d"), pl.col("month").dt.month().alias("m"))
    # BUG 2: the average by month uses every year, including later ones.
    g = g.with_columns(pl.col("d").mean().over([*keys, "m"]).alias("s"))
    # BUG 3: t + s + r of the month itself equals the group's demand.
    g = g.with_columns((pl.col("d") - pl.col("s")).alias("r")).with_columns(
        pl.col("t", "s", "r").fill_null(-1)
    )
    g = g.with_columns(
        pl.col(c).shift(k).over(keys).alias(f"{c}-{k}") for c in "tsr" for k in LAGS
    ).drop("demand", "d", "m")
    g = g.rename({c: f"{prefix}_{c}" for c in g.columns if c not in (*keys, "month")})
    return df.join(g, on=[*keys, "month"], how="left").drop("_all", strict=False)


def build_leaky_features(df: pl.DataFrame) -> pl.DataFrame:
    df = df.sort("lab_id", "item_id", "month").with_columns(
        pl.col("demand").shift(k).over("lab_id", "item_id").alias(f"demand_lag_{k}") for k in LAGS
    )
    for prefix, group in {"overall": [], "item": ["item_id"], "rep": ["sales_rep"], "lab": ["lab_id"]}.items():
        df = leaky_seasonal_features(df, prefix, group)
    return df.with_columns(pl.exclude("demand", "month", "state").fill_null(-1))
