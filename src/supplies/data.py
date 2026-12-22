"""Synthetic data generator. No number here comes from real data."""
from datetime import date

import numpy as np
import polars as pl

ITEMS = {
    1: "EDTA tube", 2: "Gel tube", 3: "Citrate tube", 4: "Swab with medium",
    5: "Urine cup", 6: "Amber bottle", 7: "Urine culture tube",
    8: "Cytology kit", 9: "Blood culture bottle", 10: "Newborn screening card",
}
STATES = ["SP", "MG", "RJ", "PR", "BA"]  # Brazilian states


def generate_data(
    n_labs: int = 60, n_months: int = 48, start: date = date(2021, 1, 1), seed: int = 42
) -> pl.DataFrame:
    """One row per month, lab and item: month, lab_id, item_id, state, sales_rep, demand."""
    rng = np.random.default_rng(seed)
    months = pl.date_range(
        start, pl.select(pl.lit(start).dt.offset_by(f"{n_months - 1}mo")).item(), "1mo", eager=True
    ).to_list()
    t = np.arange(n_months)
    month_number = np.array([m.month for m in months])

    amplitude = rng.uniform(0.02, 0.25, len(ITEMS))
    peak = rng.integers(1, 13, len(ITEMS))
    item_scale = rng.lognormal(0, 0.8, len(ITEMS))

    rows = []
    for lab in range(1, n_labs + 1):
        lab_scale = rng.lognormal(3.6, 1.0)
        growth = rng.normal(0.004, 0.008)
        state = STATES[rng.integers(len(STATES))]
        rep = int(rng.integers(1, 9))
        first_month = int(rng.integers(0, 13)) if rng.random() < 0.25 else 0
        for k, item in enumerate(ITEMS):
            if rng.random() < 0.3:  # not every lab uses every item
                continue
            seasonal = 1 + amplitude[k] * np.cos(2 * np.pi * (month_number - peak[k]) / 12)
            # persistent shock: level changes that last a few months
            shock = np.zeros(n_months)
            for i in range(1, n_months):
                shock[i] = 0.7 * shock[i - 1] + rng.normal(0, 0.12)
            mean = lab_scale * item_scale[k] * seasonal * np.exp(growth * t + shock)
            quantity = rng.poisson(rng.gamma(12, mean / 12))
            for i in range(first_month, n_months):
                if rng.random() < 0.02:  # month with no record
                    continue
                rows.append((months[i], lab, item, state, rep, float(quantity[i])))
    return pl.DataFrame(
        rows,
        schema={
            "month": pl.Date, "lab_id": pl.Int32, "item_id": pl.Int32,
            "state": pl.String, "sales_rep": pl.Int32, "demand": pl.Float64,
        },
        orient="row",
    )
