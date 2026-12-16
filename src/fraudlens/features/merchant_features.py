
"""
FraudLens - Merchant Category Risk Feature Engineering.

Generates personalized, label-free merchant category
rarity scores using strictly historical customer
transaction categories.

Feature:
    - merchant_category_risk

The generated score represents behavioural rarity,
not a calibrated probability of fraud.

Current, future, and simultaneous transactions are
excluded from historical frequency calculations.
"""

from collections import Counter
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
    / "synthetic_merchant_features.csv"
)

MIN_HISTORY_TRANSACTIONS = 5

CATEGORY_COLUMN = "merchant_category"

FEATURE_COLUMNS = [
    "merchant_category_risk",
]


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================

def validate_merchant_configuration(min_history):
    """Validate the minimum known category history requirement."""

    if (
        isinstance(min_history, (bool, np.bool_))
        or not isinstance(min_history, (int, np.integer))
        or min_history < 1
    ):
        raise ValueError(
            "Minimum history must be a positive integer."
        )


# ============================================================
# 3. MERCHANT CATEGORY NORMALIZATION
# ============================================================

def prepare_merchant_categories(df):
    """Prepare and normalize optional merchant category values."""

    categories = pd.DataFrame({
        "transaction_id": df["transaction_id"].astype("string")
    })

    # Merchant category is an optional input field.
    # Never fabricate category information when unavailable.

    if CATEGORY_COLUMN not in df.columns:

        categories[CATEGORY_COLUMN] = pd.Series(
            pd.NA,
            index=categories.index,
            dtype="string",
        )

        return categories

    # Convert categories to nullable strings,
    # remove surrounding whitespace,
    # and normalize case consistently.

    normalized = (
        df[CATEGORY_COLUMN]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    # Treat empty or whitespace-only values as missing.

    normalized = normalized.mask(
        normalized.eq("").fillna(False),
        pd.NA,
    )

    categories[CATEGORY_COLUMN] = normalized

    return categories


# ============================================================
# 4. CUSTOMER MERCHANT CATEGORY HISTORY
# ============================================================

class CustomerMerchantHistory:
    """Maintain historical merchant categories for one customer."""

    def __init__(self):

        # Store frequency of every observed category.

        self.category_counts = Counter()

        # Count only transactions with known categories.

        self.known_transactions = 0

    def get_category_frequency(self, category):
        """Return the historical frequency of a merchant category."""

        if (
            pd.isna(category)
            or self.known_transactions == 0
        ):

            return np.nan

        category_count = self.category_counts.get(
            category,
            0,
        )

        return (
            category_count
            / self.known_transactions
        )

    def get_features(self, category, min_history):
        """Generate category rarity using previous transactions."""

        # Missing current categories cannot be scored.

        if pd.isna(category):

            return {
                "merchant_category_risk": np.nan
            }

        # Insufficient known history is not evidence
        # of either familiar or unusual behaviour.

        if self.known_transactions < min_history:

            return {
                "merchant_category_risk": np.nan
            }

        historical_frequency = (
            self.get_category_frequency(category)
        )

        rarity_score = (
            1.0 - historical_frequency
        )

        return {
            "merchant_category_risk": float(rarity_score)
        }

    def update(self, category):
        """Update category history after feature calculation."""

        # Unknown categories must not enter the historical
        # frequency denominator.

        if pd.isna(category):

            return

        self.category_counts[category] += 1

        self.known_transactions += 1


# ============================================================
# 5. POINT-IN-TIME FEATURE GENERATION
# ============================================================

def build_merchant_features(
    df,
    min_history=MIN_HISTORY_TRANSACTIONS,
):
    """Generate personalized merchant category rarity features."""

    validate_merchant_configuration(
        min_history
    )

    # Reuse core transaction validation.
    # This also normalizes timestamps and transaction IDs.

    transactions = prepare_transactions(df)

    # The core preparation function does not retain
    # all optional transaction fields.
    # Prepare merchant categories separately.

    categories = prepare_merchant_categories(df)

    # Reattach categories using validated transaction IDs.

    transactions = transactions.merge(
        categories,
        on="transaction_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not transactions["_merge"].eq("both").all():

        raise ValueError(
            "Unable to match merchant categories "
            "with transaction IDs."
        )

    transactions = transactions.drop(
        columns=["_merge"]
    )

    # Ensure deterministic chronological ordering.

    transactions = transactions.sort_values([
        "customer_id",
        "transaction_timestamp",
        "transaction_id",
    ]).reset_index(drop=True)

    feature_records = []

    # Maintain an independent category history
    # for each customer.

    customer_groups = transactions.groupby(
        "customer_id",
        sort=False,
    )

    for _, customer_transactions in customer_groups:

        history = CustomerMerchantHistory()

        # Process simultaneous transactions as one batch.

        timestamp_groups = customer_transactions.groupby(
            "transaction_timestamp",
            sort=False,
        )

        for timestamp, batch in timestamp_groups:

            rows = list(
                batch.itertuples(index=False)
            )

            # STEP A:
            # Generate features using strictly earlier history.

            for row in rows:

                merchant_features = history.get_features(
                    category=row.merchant_category,
                    min_history=min_history,
                )

                feature_records.append({
                    "transaction_id": row.transaction_id,
                    "transaction_timestamp": timestamp,
                    **merchant_features,
                })

            # STEP B:
            # Update category counts only after calculating
            # features for the entire timestamp batch.

            for row in rows:

                history.update(
                    category=row.merchant_category
                )

    result = pd.DataFrame(
        feature_records
    )

    result["merchant_category_risk"] = (
        result["merchant_category_risk"]
        .astype("float64")
    )

    # Maintain the same output ordering as the
    # previously implemented feature modules.

    result = result.sort_values([
        "transaction_timestamp",
        "transaction_id",
    ]).reset_index(drop=True)

    return result[
        ["transaction_id"] + FEATURE_COLUMNS
    ].copy()


# ============================================================
# 6. OUTPUT VALIDATION
# ============================================================

def validate_merchant_features(transactions, features):
    """Validate generated merchant category rarity features."""

    expected_columns = [
        "transaction_id"
    ] + FEATURE_COLUMNS

    if features.columns.tolist() != expected_columns:

        raise ValueError(
            "Unexpected merchant feature schema."
        )

    if len(transactions) != len(features):

        raise ValueError(
            "Merchant feature row count mismatch."
        )

    if not features["transaction_id"].is_unique:

        raise ValueError(
            "Duplicate transaction IDs in merchant features."
        )

    expected_ids = set(
        transactions["transaction_id"].astype("string")
    )

    actual_ids = set(
        features["transaction_id"]
    )

    if expected_ids != actual_ids:

        raise ValueError(
            "Transaction IDs do not match merchant features."
        )

    scores = features["merchant_category_risk"]

    if not pd.api.types.is_float_dtype(scores):

        raise ValueError(
            "Merchant category risk must have a float dtype."
        )

    available_scores = scores.dropna()

    if not np.isfinite(
        available_scores.to_numpy(dtype="float64")
    ).all():

        raise ValueError(
            "Infinite merchant category risk values detected."
        )

    if not available_scores.between(
        0.0,
        1.0,
    ).all():

        raise ValueError(
            "Merchant category risk must be between 0 and 1."
        )

    if "is_fraud" in features.columns:

        raise ValueError(
            "Fraud label must not appear in merchant features."
        )

    print("Merchant feature validation passed.")


# ============================================================
# 7. MAIN EXECUTION PIPELINE
# ============================================================

def main():
    """Generate merchant category rarity features."""

    print(
        "Starting FraudLens merchant category risk engine..."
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
            "merchant_category": "string",
        },
    )

    if CATEGORY_COLUMN not in transactions.columns:

        print(
            "Warning: Merchant category column is unavailable. "
            "Category rarity scores will remain missing."
        )

    normalized_categories = prepare_merchant_categories(
        transactions
    )

    category_values = (
        normalized_categories[CATEGORY_COLUMN]
    )

    features = build_merchant_features(
        transactions
    )

    validate_merchant_features(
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

    scores = features["merchant_category_risk"]

    available_count = int(
        scores.notna().sum()
    )

    unavailable_count = int(
        scores.isna().sum()
    )

    unseen_category_count = int(
        scores.eq(1.0).sum()
    )

    fully_familiar_count = int(
        scores.eq(0.0).sum()
    )

    print(
        "\nMerchant category features "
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
        f"Generated merchant features: {len(FEATURE_COLUMNS)}"
    )

    print("\nConfiguration:")

    print(
        "Algorithm: Personalized historical category rarity"
    )

    print(
        f"Minimum known historical transactions: "
        f"{MIN_HISTORY_TRANSACTIONS}"
    )

    print("Fraud label dependency: None")

    print("\nMerchant category information:")

    print(
        f"Known category transactions: "
        f"{category_values.notna().sum():,}"
    )

    print(
        f"Missing category transactions: "
        f"{category_values.isna().sum():,}"
    )

    print(
        f"Unique known merchant categories: "
        f"{category_values.nunique():,}"
    )

    print("\nNormalized category distribution:")

    print(
        category_values
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nFeature: merchant_category_risk")

    print(f"Available values: {available_count:,}")

    print(f"Unavailable values: {unavailable_count:,}")

    print(
        f"Previously unseen category transactions: "
        f"{unseen_category_count:,}"
    )

    print(
        f"Fully familiar category transactions: "
        f"{fully_familiar_count:,}"
    )

    print("\nMerchant category rarity statistics:")

    print(
        scores.describe().to_string()
    )

    print("\nSample merchant category features:")

    print(
        features.head(10).to_string(index=False)
    )

    print("\nSample highest category rarity scores:")

    print(
        features.nlargest(
            10,
            "merchant_category_risk",
        )
        .to_string(index=False)
    )

    print(f"\nOutput file: {OUTPUT_PATH}")

    print("-" * 60)


if __name__ == "__main__":
    main()
