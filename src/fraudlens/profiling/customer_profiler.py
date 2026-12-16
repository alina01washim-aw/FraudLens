
"""
FraudLens - Customer Behavioural Profiling Engine.

Generates point-in-time-correct customer profiles using
strictly historical transaction records.

The module does not use fraud labels for profiling.
"""

from collections import Counter
from pathlib import Path
import math

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "synthetic_transactions.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "profiling"
    / "synthetic_customer_profiles.csv"
)

MIN_HISTORY = 5

PROFILE_TIMEZONE = "Asia/Kolkata"

REQUIRED_COLUMNS = [
    "transaction_id",
    "customer_id",
    "transaction_timestamp",
    "amount",
]


# ============================================================
# 2. INPUT PREPARATION AND VALIDATION
# ============================================================

def prepare_transactions(df):
    """Validate and chronologically organize transaction data."""

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Transaction dataset is empty.")

    selected_columns = REQUIRED_COLUMNS.copy()

    if "merchant_id" in df.columns:
        selected_columns.append("merchant_id")

    transactions = df[selected_columns].copy()

    if transactions[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing values found in mandatory columns."
        )

    for column in ["transaction_id", "customer_id"]:

        transactions[column] = (
            transactions[column].astype("string")
        )

        if transactions[column].str.strip().eq("").any():
            raise ValueError(f"Empty IDs found in {column}.")

    if transactions["transaction_id"].duplicated().any():
        raise ValueError("Duplicate transaction IDs detected.")

    # Require explicit timezone information.
    timestamps = transactions[
        "transaction_timestamp"
    ].map(pd.Timestamp)

    if any(
        pd.isna(timestamp)
        or timestamp.tzinfo is None
        or timestamp.utcoffset() is None
        for timestamp in timestamps
    ):
        raise ValueError(
            "Transaction timestamps must be valid "
            "and timezone-aware."
        )

    # Standardize timestamps internally to UTC.
    transactions["transaction_timestamp"] = pd.to_datetime(
        timestamps.tolist(),
        utc=True,
        errors="raise",
    )

    transactions["amount"] = pd.to_numeric(
        transactions["amount"],
        errors="raise",
    ).astype(float)

    if not np.isfinite(transactions["amount"]).all():
        raise ValueError(
            "Non-finite transaction amounts detected."
        )

    # Initial synthetic dataset contains purchases only.
    if (transactions["amount"] <= 0).any():
        raise ValueError(
            "Non-positive amounts require explicit "
            "refund or reversal handling."
        )

    # Merchant information is optional.
    if "merchant_id" not in transactions.columns:
        transactions["merchant_id"] = pd.NA

    transactions["merchant_id"] = (
        transactions["merchant_id"].astype("string")
    )

    transactions["merchant_id"] = (
        transactions["merchant_id"].replace(
            r"^\s*$",
            pd.NA,
            regex=True,
        )
    )

    transactions = transactions.sort_values(
        [
            "customer_id",
            "transaction_timestamp",
            "transaction_id",
        ]
    ).reset_index(drop=True)

    return transactions


# ============================================================
# 3. CUSTOMER HISTORY STATE
# ============================================================

class CustomerHistory:
    """Maintain historical information for one customer."""

    def __init__(self):

        self.count = 0

        self.mean_amount = 0.0

        self.m2 = 0.0

        self.first_timestamp = None

        self.last_timestamp = None

        self.hour_counts = Counter()

        self.seen_merchants = set()

        self.missing_merchant_count = 0

    def get_standard_deviation(self):
        """Return historical sample standard deviation."""

        if self.count < 2:
            return np.nan

        variance = max(
            self.m2 / (self.count - 1),
            0.0,
        )

        return math.sqrt(variance)

    def get_typical_hour(self):
        """Return the most frequently observed historical hour."""

        if not self.hour_counts:
            return None

        # Choose the earliest hour when frequencies are tied.
        return min(
            self.hour_counts,
            key=lambda hour: (
                -self.hour_counts[hour],
                hour,
            ),
        )

    def get_transaction_frequency(self, timestamp):
        """Calculate prior transactions per observed day."""

        if self.count == 0:
            return np.nan

        elapsed_days = (
            timestamp - self.first_timestamp
        ).total_seconds() / 86400

        # Avoid division by zero and unstable tiny denominators.
        observed_days = max(elapsed_days, 1.0)

        return self.count / observed_days

    def get_merchant_novelty(self, merchant_id):
        """Determine whether a merchant is previously unseen."""

        if pd.isna(merchant_id) or self.count == 0:
            return pd.NA

        if merchant_id in self.seen_merchants:
            return False

        # Missing historical merchant IDs make novelty uncertain.
        if self.missing_merchant_count > 0:
            return pd.NA

        return True

    def get_profile(self, timestamp, merchant_id):
        """Return a snapshot without modifying customer history."""

        time_since_last = (
            (
                timestamp - self.last_timestamp
            ).total_seconds()
            if self.last_timestamp is not None
            else np.nan
        )

        return {
            "customer_txn_count": self.count,

            "customer_avg_amount": (
                self.mean_amount
                if self.count > 0
                else np.nan
            ),

            "customer_std_amount": (
                self.get_standard_deviation()
            ),

            "customer_txn_frequency_per_day": (
                self.get_transaction_frequency(timestamp)
            ),

            "customer_typical_hour": (
                self.get_typical_hour()
            ),

            "customer_unique_merchants": (
                len(self.seen_merchants)
            ),

            "time_since_last_txn_sec": time_since_last,

            "is_new_merchant": (
                self.get_merchant_novelty(merchant_id)
            ),

            "is_cold_start": self.count < MIN_HISTORY,
        }

    def update(self, amount, timestamp, merchant_id):
        """Update historical statistics after profiling."""

        if self.first_timestamp is None:
            self.first_timestamp = timestamp

        self.count += 1

        # Welford's online algorithm.
        delta = amount - self.mean_amount

        self.mean_amount += delta / self.count

        delta2 = amount - self.mean_amount

        self.m2 += delta * delta2

        self.last_timestamp = timestamp

        local_hour = timestamp.tz_convert(
            PROFILE_TIMEZONE
        ).hour

        self.hour_counts[local_hour] += 1

        if pd.notna(merchant_id):
            self.seen_merchants.add(merchant_id)
        else:
            self.missing_merchant_count += 1


# ============================================================
# 4. POINT-IN-TIME CUSTOMER PROFILE GENERATION
# ============================================================

def build_customer_profiles(df):
    """Generate strictly historical profiles for transactions."""

    transactions = prepare_transactions(df)

    profiles = []

    for customer_id, customer_transactions in (
        transactions.groupby("customer_id", sort=False)
    ):

        history = CustomerHistory()

        # Process identical timestamps as one batch.
        timestamp_groups = customer_transactions.groupby(
            "transaction_timestamp",
            sort=False,
        )

        for timestamp, batch in timestamp_groups:

            rows = list(
                batch.itertuples(index=False)
            )

            # STEP A:
            # Calculate all profiles before updating history.

            for row in rows:

                profile = history.get_profile(
                    timestamp=timestamp,
                    merchant_id=row.merchant_id,
                )

                profiles.append({
                    "transaction_id": row.transaction_id,
                    "customer_id": customer_id,
                    "transaction_timestamp": timestamp,
                    **profile,
                })

            # STEP B:
            # Update history only after the whole batch
            # has been profiled.

            for row in rows:

                history.update(
                    amount=row.amount,
                    timestamp=timestamp,
                    merchant_id=row.merchant_id,
                )

    result = pd.DataFrame(profiles)

    result["customer_typical_hour"] = (
        result["customer_typical_hour"].astype("Int64")
    )

    result["is_new_merchant"] = (
        result["is_new_merchant"].astype("boolean")
    )

    result = result.sort_values(
        ["transaction_timestamp", "transaction_id"]
    ).reset_index(drop=True)

    return result


# ============================================================
# 5. BASIC OUTPUT VALIDATION
# ============================================================

def validate_profiles(transactions, profiles):
    """Validate basic profile integrity."""

    assert len(transactions) == len(profiles)

    assert profiles["transaction_id"].is_unique

    assert set(transactions["transaction_id"]) == set(
        profiles["transaction_id"]
    )

    assert (
        profiles["customer_txn_count"] >= 0
    ).all()

    assert (
        profiles["customer_std_amount"]
        .dropna()
        .ge(0)
        .all()
    )

    assert (
        profiles["time_since_last_txn_sec"]
        .dropna()
        .gt(0)
        .all()
    )

    first_transactions = profiles[
        profiles["customer_txn_count"] == 0
    ]

    assert first_transactions[
        "customer_avg_amount"
    ].isna().all()

    assert first_transactions[
        "customer_std_amount"
    ].isna().all()

    assert first_transactions[
        "is_cold_start"
    ].all()

    assert (
        profiles["is_cold_start"]
        == (
            profiles["customer_txn_count"] < MIN_HISTORY
        )
    ).all()

    assert "is_fraud" not in profiles.columns

    print("Customer profile validation passed.")


# ============================================================
# 6. MAIN EXECUTION PIPELINE
# ============================================================

def main():
    """Run profiling on the synthetic transaction dataset."""

    print("Starting FraudLens customer profiling engine...")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Transaction dataset not found: {INPUT_PATH}"
        )

    transactions = pd.read_csv(
        INPUT_PATH,
        dtype={
            "transaction_id": "string",
            "customer_id": "string",
            "merchant_id": "string",
        },
    )

    profiles = build_customer_profiles(transactions)

    validate_profiles(transactions, profiles)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    profiles.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nCustomer profiling completed successfully!")

    print("-" * 60)

    print(f"Input transactions: {len(transactions):,}")

    print(f"Generated profiles: {len(profiles):,}")

    print(
        f"Unique customers: "
        f"{profiles['customer_id'].nunique():,}"
    )

    print(
        f"Cold-start transactions: "
        f"{profiles['is_cold_start'].sum():,}"
    )

    print(
        f"Established-history transactions: "
        f"{(~profiles['is_cold_start']).sum():,}"
    )

    print(
        f"Minimum historical transactions: "
        f"{profiles['customer_txn_count'].min()}"
    )

    print(
        f"Maximum historical transactions: "
        f"{profiles['customer_txn_count'].max()}"
    )

    print("\nSample customer profiles:")

    print(profiles.head(10).to_string(index=False))

    print(f"\nOutput file: {OUTPUT_PATH}")

    print("-" * 60)


if __name__ == "__main__":
    main()
