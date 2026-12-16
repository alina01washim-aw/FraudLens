
"""
FraudLens - Transaction Velocity Feature Engineering.

Calculates point-in-time-correct rolling transaction counts
and historical spending using efficient sliding windows.

Features:
    - txn_count_1h
    - txn_count_24h
    - txn_amount_24h

Current, future, and simultaneous transactions are excluded
from historical feature calculations.
"""

from collections import deque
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

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "synthetic_transactions.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "features"
    / "synthetic_velocity_features.csv"
)

WINDOW_1H = pd.Timedelta(hours=1)

WINDOW_24H = pd.Timedelta(hours=24)

FEATURE_COLUMNS = [
    "txn_count_1h",
    "txn_count_24h",
    "txn_amount_24h",
]


# ============================================================
# 2. CUSTOMER VELOCITY STATE
# ============================================================

class CustomerVelocityHistory:
    """Maintain rolling transaction windows for one customer."""

    def __init__(self):

        # Stores timestamps of transactions within one hour.
        self.window_1h = deque()

        # Stores timestamp and amount within 24 hours.
        self.window_24h = deque()

        # Running total of transaction amounts in 24 hours.
        self.amount_24h = 0.0

    def remove_expired_transactions(self, timestamp):
        """Remove transactions outside the historical windows."""

        cutoff_1h = timestamp - WINDOW_1H

        cutoff_24h = timestamp - WINDOW_24H

        # Strictly earlier than cutoff means expired.
        # Transactions exactly at cutoff are retained.

        while (
            self.window_1h
            and self.window_1h[0] < cutoff_1h
        ):
            self.window_1h.popleft()

        while (
            self.window_24h
            and self.window_24h[0][0] < cutoff_24h
        ):

            _, expired_amount = (
                self.window_24h.popleft()
            )

            self.amount_24h -= expired_amount

        # Reset an empty window to an exact zero.

        if not self.window_24h:
            self.amount_24h = 0.0

    def get_features(self):
        """Return velocity features without adding transactions."""

        return {
            "txn_count_1h": len(self.window_1h),

            "txn_count_24h": len(self.window_24h),

            "txn_amount_24h": self.amount_24h,
        }

    def update(self, timestamp, amount):
        """Add a transaction after its features are calculated."""

        self.window_1h.append(timestamp)

        self.window_24h.append(
            (timestamp, float(amount))
        )

        self.amount_24h += float(amount)


# ============================================================
# 3. POINT-IN-TIME VELOCITY FEATURE GENERATION
# ============================================================

def build_velocity_features(df):
    """Generate historical rolling features for each transaction."""

    # Reuse existing transaction preparation and validation.

    transactions = prepare_transactions(df)

    feature_records = []

    # Maintain independent histories for every customer.

    customer_groups = transactions.groupby(
        "customer_id",
        sort=False,
    )

    for customer_id, customer_transactions in customer_groups:

        history = CustomerVelocityHistory()

        # Group transactions with identical timestamps.

        timestamp_groups = customer_transactions.groupby(
            "transaction_timestamp",
            sort=False,
        )

        for timestamp, batch in timestamp_groups:

            rows = list(
                batch.itertuples(index=False)
            )

            # STEP A:
            # Remove expired historical transactions.

            history.remove_expired_transactions(
                timestamp
            )

            # STEP B:
            # Calculate features using strictly prior history.

            velocity_features = history.get_features()

            # Every transaction at the same timestamp
            # receives the same historical velocity features.

            for row in rows:

                feature_records.append({
                    "transaction_id": row.transaction_id,
                    "transaction_timestamp": timestamp,
                    **velocity_features,
                })

            # STEP C:
            # Update history only after calculating features
            # for the complete timestamp batch.

            for row in rows:

                history.update(
                    timestamp=timestamp,
                    amount=row.amount,
                )

    result = pd.DataFrame(feature_records)

    result = result.sort_values(
        [
            "transaction_timestamp",
            "transaction_id",
        ]
    ).reset_index(drop=True)

    # Export only the transaction identifier and features.

    return result[
        ["transaction_id"] + FEATURE_COLUMNS
    ].copy()


# ============================================================
# 4. OUTPUT VALIDATION
# ============================================================

def validate_velocity_features(transactions, features):
    """Validate generated transaction velocity features."""

    if len(transactions) != len(features):
        raise ValueError(
            "Velocity feature row count mismatch."
        )

    if not features["transaction_id"].is_unique:
        raise ValueError(
            "Duplicate transaction IDs in velocity features."
        )

    expected_ids = set(
        transactions["transaction_id"].astype("string")
    )

    actual_ids = set(
        features["transaction_id"]
    )

    if expected_ids != actual_ids:
        raise ValueError(
            "Transaction IDs do not match velocity features."
        )

    expected_columns = [
        "transaction_id"
    ] + FEATURE_COLUMNS

    if features.columns.tolist() != expected_columns:
        raise ValueError(
            "Unexpected velocity feature schema."
        )

    if features[FEATURE_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing values found in velocity features."
        )

    if not np.isfinite(
        features[FEATURE_COLUMNS].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite velocity feature values detected."
        )

    if (features[FEATURE_COLUMNS] < 0).any().any():
        raise ValueError(
            "Negative velocity feature values detected."
        )

    for column in [
        "txn_count_1h",
        "txn_count_24h",
    ]:

        if not (
            features[column] % 1 == 0
        ).all():
            raise ValueError(
                f"Non-integer transaction counts in {column}."
            )

    # A one-hour window is a subset of a 24-hour window.

    if (
        features["txn_count_1h"]
        > features["txn_count_24h"]
    ).any():
        raise ValueError(
            "One-hour count exceeds 24-hour count."
        )

    empty_windows = (
        features["txn_count_24h"] == 0
    )

    if not (
        features.loc[
            empty_windows,
            "txn_amount_24h",
        ] == 0
    ).all():
        raise ValueError(
            "Non-zero spending in empty historical windows."
        )

    if "is_fraud" in features.columns:
        raise ValueError(
            "Fraud label must not appear in velocity features."
        )

    print("Velocity feature validation passed.")


# ============================================================
# 5. MAIN EXECUTION PIPELINE
# ============================================================

def main():
    """Generate transaction velocity features."""

    print(
        "Starting FraudLens transaction velocity engine..."
    )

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

    features = build_velocity_features(
        transactions
    )

    validate_velocity_features(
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

    print(
        "\nTransaction velocity features generated successfully!"
    )

    print("-" * 60)

    print(
        f"Input transactions: {len(transactions):,}"
    )

    print(
        f"Generated feature rows: {len(features):,}"
    )

    print(
        f"Generated velocity features: {len(FEATURE_COLUMNS)}"
    )

    for column in FEATURE_COLUMNS:

        print(f"\nFeature: {column}")

        print(
            f"Available values: "
            f"{features[column].notna().sum():,}"
        )

        print(
            f"Unavailable values: "
            f"{features[column].isna().sum():,}"
        )

        print("\nDescriptive statistics:")

        print(features[column].describe())

    print("\nSample velocity features:")

    print(
        features.head(10).to_string(index=False)
    )

    print("\nTop 10 transactions by one-hour velocity:")

    print(
        features.nlargest(
            10,
            "txn_count_1h",
        ).to_string(index=False)
    )

    print(f"\nOutput file: {OUTPUT_PATH}")

    print("-" * 60)


if __name__ == "__main__":
    main()
