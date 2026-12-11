"""Task 1 - load, clean and explore the Malligai Fibernet customer data."""
import os
import sys

import matplotlib

matplotlib.use("Agg")  # draw charts to a file, no window needed
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_PATH = "data/customers.csv"
OUT_DIR = "out"
INT_COLUMNS = ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]


def load_raw(path):
    """Read every value as text, so nothing is changed before cleaning."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Claude), checked by me
def clean_customers(raw):
    """Apply rules R1-R8 in order and return a new DataFrame (raw is not changed)."""
    columns = list(raw.columns)
    df = raw.copy()

    # R1: remove spaces at the start and end of every value
    for col in columns:
        df[col] = df[col].str.strip()

    # R2: plan and area_type in Title case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: monthly_fee as a whole number ("Rs 1,099" -> 1099)
    fee = df["monthly_fee"].str.replace("Rs", "", case=False, regex=False)
    fee = fee.str.replace(",", "", regex=False).str.strip()
    df["monthly_fee"] = fee.astype(int)

    # R4: churned -> 1 / 0, drop rows with any other value (e.g. empty)
    churn_map = {"yes": 1, "no": 0}
    df["churned"] = df["churned"].str.lower().map(churn_map)
    df = df[df["churned"].notna()].copy()
    df["churned"] = df["churned"].astype(int)

    # R5: drop repeated customer_id rows, keep the first
    df = df.drop_duplicates(subset="customer_id", keep="first")

    # R6: tenure_months must be a whole number >= 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    keep = (tenure >= 1) & (tenure % 1 == 0)  # NaN gives False, so empty values are dropped
    df = df[keep].copy()
    df["tenure_months"] = tenure[keep].astype(int)

    # R7: avg_speed_mbps as a number, missing values stay NaN (filled later in the pipeline)
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: count columns as int, original column order, index 0, 1, 2, ...
    for col in INT_COLUMNS:
        df[col] = df[col].astype(int)
    return df[columns].reset_index(drop=True)