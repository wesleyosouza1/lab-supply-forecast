"""Proof that the features only use the past.

Idea: if I change the future and a month's feature changes too, there is a leak.
"""
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from supplies.data import generate_data
from supplies.features import build_features, lag_features
from supplies.legacy import build_leaky_features

KEYS = ["lab_id", "item_id", "month"]


@pytest.fixture(scope="module")
def df():
    return generate_data(n_labs=6, n_months=48)


def _change_from(df, month):
    return df.with_columns(
        pl.when(pl.col("month") >= month).then(pl.col("demand") * 10 + 999).otherwise("demand").alias("demand")
    )


def _up_to(features, month):
    return features.filter(pl.col("month") <= month).drop("demand").sort(KEYS)


@pytest.mark.parametrize("position", [26, 36, 47])
def test_changing_the_future_does_not_change_the_features(df, position):
    # Changes month T itself and every later month: features up to T must not change.
    month = df["month"].unique().sort()[position]
    before = _up_to(build_features(df), month)
    after = _up_to(build_features(_change_from(df, month)), month)
    assert_frame_equal(before, after)


def test_horizon_2_does_not_use_the_previous_month(df):
    months = df["month"].unique().sort()
    before = _up_to(build_features(df, horizon=2), months[40])
    after = _up_to(build_features(_change_from(df, months[39]), horizon=2), months[40])
    assert_frame_equal(before, after)


def test_the_check_catches_the_leak_in_the_old_version(df):
    # Makes sure the test above does not pass for the wrong reason.
    month = df["month"].unique().sort()[36]
    before = _up_to(build_leaky_features(df), month)
    after = _up_to(build_leaky_features(_change_from(df, month)), month)
    with pytest.raises(AssertionError):
        assert_frame_equal(before, after)


def test_row_order_does_not_matter(df):
    shuffled = df.sample(fraction=1, shuffle=True, seed=1)
    assert_frame_equal(build_features(df).sort(KEYS), build_features(shuffled).sort(KEYS))


def test_lag_respects_a_missing_month():
    d = pl.DataFrame({
        "month": ["2024-01-01", "2024-03-01"], "lab_id": [1, 1], "item_id": [1, 1], "demand": [10.0, 30.0],
    }).with_columns(pl.col("month").str.to_date())
    march = lag_features(d, lags=[1, 2]).filter(pl.col("month").dt.month() == 3)
    assert march["demand_lag_1"].item() is None  # there is no February
    assert march["demand_lag_2"].item() == 10.0


def test_lag_zero_is_rejected(df):
    with pytest.raises(ValueError):
        lag_features(df, lags=[0, 1])
