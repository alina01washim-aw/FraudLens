
"""
FraudLens - Amount Deviation Feature Engineering.

Calculates personalized amount deviation features using
point-in-time customer behavioural profiles.

Features:
    - amount_zscore
    - amount_ratio

The module preserves unavailable statistics and prevents
division-by-zero errors.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.fraudlens.profiling.customer_profiler import (
    prepare_transactions,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRANSACTION_PATH = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "synthetic_transactions.csv"
)

PROFILE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "profiling"
    / "synthetic_customer_profiles.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "features"
    / "synthetic_amount_features.csv"
)

PROFILE_REQUIRED_COLUMNS = [
    "transaction_id",
    "customer_id",
    "transaction_timestamp",
    "customer_txn_count",
    "customer_avg_amount",
    "customer_std_amount",
]

MERGE_KEYS = [
    "transaction_id",
    "customer_id",
    "transaction_timestamp",
]


# ============================================================
# 2. CUSTOMER PROFILE VALIDATION
# ============================================================

def prepare_profiles(profiles):
    """Validate the required historical profile attributes."""

    missing_columns = [
        column
        for column in PROFILE_REQUIRED_COLUMNS
        if column not in profiles.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing profile columns: {missing_columns}"
        )

    if profiles.empty:
        raise ValueError("Customer profile dataset is empty.")

    result = profiles[
        PROFILE_REQUIRED_COLUMNS
    ].copy()

    # Validate mandatory identifiers and timestamps.

    if result[MERGE_KEYS].isna().any().any():
        raise ValueError(
            "Missing mandatory profile identifiers."
        )

    for column in ["transaction_id", "customer_id"]:

        result[column] = result[column].astype("string")

        if result[column].str.strip().eq("").any():
            raise ValueError(
                f"Empty profile IDs found in {column}."
            )

    if result["transaction_id"].duplicated().any():
        raise ValueError(
            "Duplicate transaction IDs in customer profiles."
        )

    # Require timezone-aware timestamps.

    timestamps = result[
        "transaction_timestamp"
    ].map(pd.Timestamp)

    if any(
        pd.isna(timestamp)
        or timestamp.tzinfo is None
        or timestamp.utcoffset() is None
        for timestamp in timestamps
    ):
        raise ValueError(
            "Profile timestamps must be timezone-aware."
        )

    result["transaction_timestamp"] = pd.to_datetime(
        timestamps.tolist(),
        utc=True,
        errors="raise",
    )

    # Validate historical transaction counts.

    counts = pd.to_numeric(
        result["customer_txn_count"],
        errors="raise",
    ).astype(float)

    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts % 1 != 0).any()
    ):
        raise ValueError(
            "Invalid historical transaction counts."
        )

    result["customer_txn_count"] = counts

    # Validate historical spending statistics.

    for column in [
        "customer_avg_amount",
        "customer_std_amount",
    ]:

        values = pd.to_numeric(
            result[column],
            errors="raise",
        ).astype(float)

        available = values.dropna()

        if not np.isfinite(available).all():
            raise ValueError(
                f"Non-finite historical values in {column}."
            )

        if (available < 0).any():
            raise ValueError(
                f"Negative historical values in {column}."
            )

        result[column] = values

    return result


# ============================================================
# 3. TRANSACTION AND PROFILE INTEGRATION
# ============================================================

def merge_transactions_and_profiles(
    transactions,
    profiles,
):
    """Safely join transactions with historical profiles."""

    # Reuse the existing transaction validation module.

    transactions = prepare_transactions(transactions)

    profiles = prepare_profiles(profiles)

    transactions = transactions[
        MERGE_KEYS + ["amount"]
    ]

    merged = transactions.merge(
        profiles,
        on=MERGE_KEYS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    # Reject missing or incorrectly matched profiles.

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        raise ValueError(
            f"Found {unmatched.sum()} unmatched rows "
            "between transactions and customer profiles."
        )

    merged = merged.drop(columns=["_merge"])

    return merged.sort_values(
        ["transaction_timestamp", "transaction_id"]
    ).reset_index(drop=True)


# ============================================================
# 4. AMOUNT FEATURE CALCULATION
# ============================================================

def build_amount_features(transactions, profiles):
    """Calculate personalized amount deviation features."""

    df = merge_transactions_and_profiles(
        transactions,
        profiles,
    )

    amount = df["amount"]

    historical_mean = df["customer_avg_amount"]

    historical_std = df["customer_std_amount"]

    historical_count = df["customer_txn_count"]

    # Initialize features as unavailable.

    df["amount_ratio"] = np.nan

    df["amount_zscore"] = np.nan

    # --------------------------------------------------------
    # 4.1 Amount Ratio
    # --------------------------------------------------------

    valid_ratio = (
        (historical_count >= 1)
        & historical_mean.notna()
        & (historical_mean > 0)
    )

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):

        df.loc[valid_ratio, "amount_ratio"] = (
            amount.loc[valid_ratio]
            / historical_mean.loc[valid_ratio]
        )

    # --------------------------------------------------------
    # 4.2 Amount Z-score
    # --------------------------------------------------------

    valid_zscore = (
        (historical_count >= 2)
        & historical_mean.notna()
        & historical_std.notna()
        & (historical_std > 0)
    )

    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):

        df.loc[valid_zscore, "amount_zscore"] = (
            (
                amount.loc[valid_zscore]
                - historical_mean.loc[valid_zscore]
            )
            / historical_std.loc[valid_zscore]
        )

    # Preserve unavailable results instead of infinity.

    for column in ["amount_ratio", "amount_zscore"]:

        df[column] = df[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    # Export only the transaction identifier and new features.

    return df[
        [
            "transaction_id",
            "amount_zscore",
            "amount_ratio",
        ]
    ].copy()


# ============================================================
# 5. OUTPUT VALIDATION
# ============================================================

def validate_amount_features(transactions, features):
    """Validate amount feature output integrity."""

    if len(transactions) != len(features):
        raise ValueError("Feature row count mismatch.")

    if not features["transaction_id"].is_unique:
        raise ValueError(
            "Duplicate transaction IDs in feature output."
        )

    expected_ids = set(
        transactions["transaction_id"].astype("string")
    )

    actual_ids = set(features["transaction_id"])

    if expected_ids != actual_ids:
        raise ValueError(
            "Transaction IDs do not match feature output."
        )

    for column in ["amount_zscore", "amount_ratio"]:

        available = features[column].dropna()

        if not np.isfinite(available).all():
            raise ValueError(
                f"Non-finite values detected in {column}."
            )

    if (
        features["amount_ratio"].dropna() < 0
    ).any():
        raise ValueError(
            "Negative amount ratios detected."
        )

    if "is_fraud" in features.columns:
        raise ValueError(
            "Fraud label must not appear in feature output."
        )

    print("Amount feature validation passed.")


# ============================================================
# 6. MAIN EXECUTION PIPELINE
# ============================================================

def main():
    """Generate amount features for the synthetic dataset."""

    print("Starting FraudLens amount feature engine...")

    for path in [TRANSACTION_PATH, PROFILE_PATH]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {path}"
            )

    transactions = pd.read_csv(
        TRANSACTION_PATH,
        dtype={
            "transaction_id": "string",
            "customer_id": "string",
            "merchant_id": "string",
        },
    )

    profiles = pd.read_csv(
        PROFILE_PATH,
        dtype={
            "transaction_id": "string",
            "customer_id": "string",
        },
    )

    features = build_amount_features(
        transactions,
        profiles,
    )

    validate_amount_features(
        transactions,
        features,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    features.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nAmount features generated successfully!")

    print("-" * 60)

    print(f"Input transactions: {len(transactions):,}")

    print(f"Generated feature rows: {len(features):,}")

    for column in ["amount_zscore", "amount_ratio"]:

        available = features[column].notna().sum()

        missing = features[column].isna().sum()

        print(f"\nFeature: {column}")

        print(f"Available values: {available:,}")

        print(f"Unavailable values: {missing:,}")

        print("\nDescriptive statistics:")

        print(features[column].describe())

    print("\nSample amount features:")

    print(features.head(10).to_string(index=False))

    print(f"\nOutput file: {OUTPUT_PATH}")

    print("-" * 60)


if __name__ == "__main__":
    main()
