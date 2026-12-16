
"""
FraudLens - Time-Based Behavioural Feature Engineering.

Generates personalized transaction timing features using
strictly historical customer transaction frequencies.

Features:
    - transaction_hour
    - is_unusual_hour

Current, future, and simultaneous transactions are excluded
from historical frequency calculations.
"""

from pathlib import Path
from zoneinfo import ZoneInfo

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
    / "synthetic_time_features.csv"
)

DEFAULT_TIMEZONE = "Asia/Kolkata"

MIN_HISTORY_TRANSACTIONS = 5

UNUSUAL_HOUR_THRESHOLD = 0.05

FEATURE_COLUMNS = [
    "transaction_hour",
    "is_unusual_hour",
]


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================

def validate_time_configuration(
    timezone,
    min_history,
    unusual_threshold,
):
    """Validate configurable time feature parameters."""

    # Check whether the supplied timezone is valid.

    ZoneInfo(timezone)

    if (
        isinstance(min_history, bool)
        or not isinstance(min_history, (int, np.integer))
        or min_history < 1
    ):
        raise ValueError(
            "Minimum history must be a positive integer."
        )

    if (
        isinstance(unusual_threshold, bool)
        or not isinstance(
            unusual_threshold,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(unusual_threshold)
        or not 0 < unusual_threshold <= 1
    ):
        raise ValueError(
            "Unusual-hour threshold must be "
            "greater than 0 and at most 1."
        )


# ============================================================
# 3. CUSTOMER HOURLY BEHAVIOURAL STATE
# ============================================================

class CustomerTimeHistory:
    """Maintain historical hourly frequencies for one customer."""

    def __init__(self):

        # One counter for each hour from 0 to 23.

        self.hour_counts = np.zeros(
            24,
            dtype=np.int64,
        )

        self.total_transactions = 0

    def get_hour_frequency(self, hour):
        """Return the historical frequency of an hour."""

        if self.total_transactions == 0:

            return np.nan

        return (
            self.hour_counts[hour]
            / self.total_transactions
        )

    def get_features(
        self,
        hour,
        min_history,
        unusual_threshold,
    ):
        """Generate time features using previous transactions."""

        if self.total_transactions < min_history:

            # Insufficient history is not evidence
            # of either normal or unusual behaviour.

            unusual_hour = pd.NA

        else:

            historical_frequency = (
                self.get_hour_frequency(hour)
            )

            unusual_hour = bool(
                historical_frequency < unusual_threshold
            )

        return {
            "transaction_hour": int(hour),
            "is_unusual_hour": unusual_hour,
        }

    def update(self, hour):
        """Update history after feature calculation."""

        self.hour_counts[hour] += 1

        self.total_transactions += 1


# ============================================================
# 4. POINT-IN-TIME TIME FEATURE GENERATION
# ============================================================

def build_time_features(
    df,
    timezone=DEFAULT_TIMEZONE,
    min_history=MIN_HISTORY_TRANSACTIONS,
    unusual_threshold=UNUSUAL_HOUR_THRESHOLD,
):
    """Generate personalized time-based transaction features."""

    validate_time_configuration(
        timezone,
        min_history,
        unusual_threshold,
    )

    # Reuse core transaction validation.
    # Prepared timestamps are normalized to UTC.

    transactions = prepare_transactions(df)

    # Convert UTC timestamps into the configured local timezone.

    transactions["transaction_hour"] = (
        transactions["transaction_timestamp"]
        .dt.tz_convert(timezone)
        .dt.hour
        .astype("int64")
    )

    feature_records = []

    # Maintain independent behavioural histories
    # for every customer.

    customer_groups = transactions.groupby(
        "customer_id",
        sort=False,
    )

    for _, customer_transactions in customer_groups:

        history = CustomerTimeHistory()

        # Group transactions with identical timestamps
        # to prevent simultaneous transaction leakage.

        timestamp_groups = customer_transactions.groupby(
            "transaction_timestamp",
            sort=False,
        )

        for timestamp, batch in timestamp_groups:

            rows = list(
                batch.itertuples(index=False)
            )

            # STEP A:
            # Calculate features from strictly prior history.

            for row in rows:

                time_features = history.get_features(
                    hour=row.transaction_hour,
                    min_history=min_history,
                    unusual_threshold=unusual_threshold,
                )

                feature_records.append({
                    "transaction_id": row.transaction_id,
                    "transaction_timestamp": timestamp,
                    **time_features,
                })

            # STEP B:
            # Update history only after generating features
            # for every transaction in the timestamp batch.

            for row in rows:

                history.update(
                    hour=row.transaction_hour
                )

    result = pd.DataFrame(feature_records)

    # Preserve nullable Boolean semantics:
    # True, False, and NA.

    result["is_unusual_hour"] = (
        result["is_unusual_hour"].astype("boolean")
    )

    result["transaction_hour"] = (
        result["transaction_hour"].astype("int64")
    )

    # Maintain consistent chronological output ordering.

    result = result.sort_values(
        [
            "transaction_timestamp",
            "transaction_id",
        ]
    ).reset_index(drop=True)

    return result[
        ["transaction_id"] + FEATURE_COLUMNS
    ].copy()


# ============================================================
# 5. OUTPUT VALIDATION
# ============================================================

def validate_time_features(transactions, features):
    """Validate generated time-based behavioural features."""

    expected_columns = [
        "transaction_id"
    ] + FEATURE_COLUMNS

    if features.columns.tolist() != expected_columns:

        raise ValueError(
            "Unexpected time feature schema."
        )

    if len(transactions) != len(features):

        raise ValueError(
            "Time feature row count mismatch."
        )

    if not features["transaction_id"].is_unique:

        raise ValueError(
            "Duplicate transaction IDs in time features."
        )

    expected_ids = set(
        transactions["transaction_id"].astype("string")
    )

    actual_ids = set(
        features["transaction_id"]
    )

    if expected_ids != actual_ids:

        raise ValueError(
            "Transaction IDs do not match time features."
        )

    if features["transaction_hour"].isna().any():

        raise ValueError(
            "Missing transaction hour values."
        )

    if not pd.api.types.is_integer_dtype(
        features["transaction_hour"]
    ):

        raise ValueError(
            "Transaction hour must have an integer dtype."
        )

    if not features["transaction_hour"].between(
        0,
        23,
    ).all():

        raise ValueError(
            "Transaction hour must be between 0 and 23."
        )

    if features["is_unusual_hour"].dtype != pd.BooleanDtype():

        raise ValueError(
            "Unusual-hour feature must use nullable Boolean dtype."
        )

    if "is_fraud" in features.columns:

        raise ValueError(
            "Fraud label must not appear in time features."
        )

    print("Time feature validation passed.")


# ============================================================
# 6. MAIN EXECUTION PIPELINE
# ============================================================

def main():
    """Generate time-based behavioural features."""

    print(
        "Starting FraudLens time-based behavioural engine..."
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

    features = build_time_features(
        transactions
    )

    validate_time_features(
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

    unusual_hours = features["is_unusual_hour"]

    unusual_count = int(
        unusual_hours.eq(True).sum()
    )

    normal_count = int(
        unusual_hours.eq(False).sum()
    )

    unavailable_count = int(
        unusual_hours.isna().sum()
    )

    available_count = int(
        unusual_hours.notna().sum()
    )

    print(
        "\nTime-based behavioural features "
        "generated successfully!"
    )

    print("-" * 60)

    print(
        f"Input transactions: {len(transactions):,}"
    )

    print(
        f"Generated feature rows: {len(features):,}"
    )

    print(
        f"Generated time features: {len(FEATURE_COLUMNS)}"
    )

    print("\nConfiguration:")

    print(f"Timezone: {DEFAULT_TIMEZONE}")

    print(
        f"Minimum historical transactions: "
        f"{MIN_HISTORY_TRANSACTIONS}"
    )

    print(
        f"Unusual-hour threshold: "
        f"{UNUSUAL_HOUR_THRESHOLD:.2%}"
    )

    print("\nFeature: transaction_hour")

    print(
        f"Available values: "
        f"{features['transaction_hour'].notna().sum():,}"
    )

    print(
        f"Unavailable values: "
        f"{features['transaction_hour'].isna().sum():,}"
    )

    print("\nHourly transaction distribution:")

    print(
        features["transaction_hour"]
        .value_counts()
        .reindex(range(24), fill_value=0)
        .sort_index()
        .to_string()
    )

    print("\nFeature: is_unusual_hour")

    print(f"Available values: {available_count:,}")

    print(f"Unavailable values: {unavailable_count:,}")

    print(f"Unusual-hour transactions: {unusual_count:,}")

    print(f"Non-unusual-hour transactions: {normal_count:,}")

    print(f"Insufficient history: {unavailable_count:,}")

    if available_count > 0:

        unusual_rate = (
            unusual_count / available_count
        )

        print(
            f"Unusual-hour rate among available values: "
            f"{unusual_rate:.2%}"
        )

    print("\nSample time-based features:")

    print(
        features.head(10).to_string(index=False)
    )

    print("\nSample unusual-hour transactions:")

    print(
        features[
            unusual_hours.fillna(False)
        ].head(10).to_string(index=False)
    )

    print(f"\nOutput file: {OUTPUT_PATH}")

    print("-" * 60)


if __name__ == "__main__":
    main()
