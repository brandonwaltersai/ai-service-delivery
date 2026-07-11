"""Clean the raw CFPB complaint sample into a balanced, labeled training set.

Source: CFPB Consumer Complaint Database (public domain, consumerfinance.gov).
CFPB renamed several product categories over the life of the database; this
consolidates those into a fixed label set and caps class size so the most
common categories (credit reporting) don't drown out the rest.
"""
from pathlib import Path

import pandas as pd

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "complaints_raw_sample.csv"
CLEAN_PATH = Path(__file__).resolve().parents[1] / "data" / "complaints_clean.csv"

# CFPB renamed these categories at various points; consolidate to one label each.
PRODUCT_MAP = {
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Credit reporting": "Credit reporting",
    "Credit card or prepaid card": "Credit card",
    "Credit card": "Credit card",
    "Prepaid card": "Credit card",
    "Payday loan, title loan, or personal loan": "Payday/title/personal loan",
    "Payday loan, title loan, personal loan, or advance loan": "Payday/title/personal loan",
    "Payday loan": "Payday/title/personal loan",
    "Bank account or service": "Checking or savings account",
    "Checking or savings account": "Checking or savings account",
    "Debt collection": "Debt collection",
    "Mortgage": "Mortgage",
    "Money transfer, virtual currency, or money service": "Money transfer/virtual currency",
    "Student loan": "Student loan",
    "Vehicle loan or lease": "Vehicle loan or lease",
}

MIN_CLASS_SIZE = 200
MAX_PER_CLASS = 3000
RANDOM_SEED = 42


def build_clean_dataset() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH, dtype=str, keep_default_na=False)
    df["label"] = df["Product"].map(PRODUCT_MAP)
    df = df.dropna(subset=["label"])
    df = df[df["Consumer complaint narrative"].str.strip() != ""]
    df = df.drop_duplicates(subset=["Consumer complaint narrative"])

    counts = df["label"].value_counts()
    keep_labels = counts[counts >= MIN_CLASS_SIZE].index
    df = df[df["label"].isin(keep_labels)]

    df = (
        df.groupby("label", group_keys=False)
        .apply(lambda g: g.sample(n=min(len(g), MAX_PER_CLASS), random_state=RANDOM_SEED), include_groups=True)
        .reset_index(drop=True)
    )

    out = df[["Complaint ID", "label", "Consumer complaint narrative", "Company", "State",
              "Submitted via", "Company response to consumer", "Timely response?"]].copy()
    out = out.rename(columns={
        "Complaint ID": "complaint_id", "Consumer complaint narrative": "narrative",
        "Company": "company", "State": "state", "Submitted via": "channel",
        "Company response to consumer": "company_response", "Timely response?": "timely",
    })
    out.to_csv(CLEAN_PATH, index=False)
    return out


if __name__ == "__main__":
    df = build_clean_dataset()
    print(f"Wrote {len(df):,} rows -> {CLEAN_PATH}")
    print(df["label"].value_counts())
