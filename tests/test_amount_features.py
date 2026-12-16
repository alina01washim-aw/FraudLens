
"""
FraudLens - Amount Feature Engineering Tests.

Verifies mathematical correctness, numerical edge cases,
transaction-profile integration, and data leakage prevention.
"""

import numpy as np
import pandas as pd
import pytest

from src.fraudlens.profiling.customer_profiler import (
    build_customer_profiles,
)

from src.fraudlens.features.amount_features import (
    build_amount_features,
)


# ============================================================
# 1. REUSABLE TEST DATA
# ============================================================

@pytest.fixture
def sample_transactions():
    """Generate controlled transaction history."""

    return pd.DataFrame({
        "transaction_id": [
            "T1", "T2", "T3", "T4", "T5"
        ],

        "customer_id": ["C1"] * 5,

        "transaction_timestamp": [
            "2026-01-01 09:00:00+05:30",
            "2026-01-02 09:00:00+05:30",
            "2026-01-03 09:00:00+05:30",
            "2026-01-04 09:00:00+05:30",
            "2026-01-05 09:00:00+05:30",
        ],

        "amount": [
            400.0,
            500.0,
            600.0,
            2500.0,
            100.0,
        ],

        "merchant_id": [
            "M1", "M1", "M2", "M3", "M1"
        ],

        "is_fraud": [
            0, 0, 0, 1, 0
        ],
    })


@pytest.fixture
def sample_profiles(sample_transactions):
    """Generate past-only customer profiles."""

    return build_customer_profiles(sample_transactions)


def get_feature(features, transaction_id):
    """Retrieve the engineered features for one transaction."""

    return features.set_index(
        "transaction_id"
    ).loc[transaction_id]


# ============================================================
# 2. MATHEMATICAL CORRECTNESS TESTS
# ============================================================

def test_amount_zscore(
    sample_transactions,
    sample_profiles,
):
    """Verify the mathematical Z-score calculation."""

    features = build_amount_features(
        sample_transactions,
        sample_profiles,
    )

    t4 = get_feature(features, "T4")

    # Previous amounts: 400, 500, 600
    # Historical mean: 500
    # Sample standard deviation: 100
    # Z-score: (2500 - 500) / 100 = 20

    assert t4["amount_zscore"] == pytest.approx(20.0)


def test_amount_ratio(
    sample_transactions,
    sample_profiles,
):
    """Verify the mathematical amount ratio calculation."""

    features = build_amount_features(
        sample_transactions,
        sample_profiles,
    )

    t4 = get_feature(features, "T4")

    # Amount ratio: 2500 / 500 = 5

    assert t4["amount_ratio"] == pytest.approx(5.0)


def test_negative_zscore(
    sample_transactions,
    sample_profiles,
):
    """Amounts below historical mean must retain negative scores."""

    features = build_amount_features(
        sample_transactions,
        sample_profiles,
    )

    t5 = get_feature(features, "T5")

    historical_amounts = np.array([
        400.0, 500.0, 600.0, 2500.0
    ])

    expected_zscore = (
        100.0 - historical_amounts.mean()
    ) / historical_amounts.std(ddof=1)

    assert t5["amount_zscore"] < 0

    assert t5["amount_zscore"] == pytest.approx(
        expected_zscore
    )


# ============================================================
# 3. NUMERICAL AND MISSING-VALUE EDGE CASES
# ============================================================

def test_no_customer_history(
    sample_transactions,
    sample_profiles,
):
    """Both amount features are unavailable without history."""

    features = build_amount_features(
        sample_transactions,
        sample_profiles,
    )

    t1 = get_feature(features, "T1")

    assert pd.isna(t1["amount_zscore"])

    assert pd.isna(t1["amount_ratio"])


def test_single_historical_transaction(
    sample_transactions,
    sample_profiles,
):
    """One previous transaction permits ratio but not Z-score."""

    features = build_amount_features(
        sample_transactions,
        sample_profiles,
    )

    t2 = get_feature(features, "T2")

    assert pd.isna(t2["amount_zscore"])

    assert t2["amount_ratio"] == pytest.approx(
        500.0 / 400.0
    )


def test_zero_standard_deviation(sample_transactions):
    """Constant historical amounts must not cause division by zero."""

    transactions = sample_transactions.copy()

    transactions.loc[
        transactions["transaction_id"].isin(
            ["T1", "T2", "T3"]
        ),
        "amount",
    ] = 500.0

    profiles = build_customer_profiles(transactions)

    features = build_amount_features(
        transactions,
        profiles,
    )

    t4 = get_feature(features, "T4")

    assert pd.isna(t4["amount_zscore"])

    assert t4["amount_ratio"] == pytest.approx(5.0)

    assert not np.isinf(
        features[
            ["amount_zscore", "amount_ratio"]
        ].to_numpy()
    ).any()


def test_zero_historical_mean(
    sample_transactions,
    sample_profiles,
):
    """A zero historical mean must not produce an infinite ratio."""

    profiles = sample_profiles.copy()

    profiles.loc[
        profiles["transaction_id"] == "T4",
        "customer_avg_amount",
    ] = 0.0

    features = build_amount_features(
        sample_transactions,
        profiles,
    )

    t4 = get_feature(features, "T4")

    assert pd.isna(t4["amount_ratio"])

    assert t4["amount_zscore"] == pytest.approx(
        25.0
    )


def test_missing_historical_statistics(
    sample_transactions,
    sample_profiles,
):
    """Preserve missing historical statistics."""

    profiles = sample_profiles.copy()

    # T3 has a missing historical mean.

    profiles.loc[
        profiles["transaction_id"] == "T3",
        "customer_avg_amount",
    ] = np.nan

    # T4 has a missing historical standard deviation.

    profiles.loc[
        profiles["transaction_id"] == "T4",
        "customer_std_amount",
    ] = np.nan

    features = build_amount_features(
        sample_transactions,
        profiles,
    )

    t3 = get_feature(features, "T3")
    t4 = get_feature(features, "T4")

    assert pd.isna(t3["amount_zscore"])

    assert pd.isna(t3["amount_ratio"])

    assert pd.isna(t4["amount_zscore"])

    assert t4["amount_ratio"] == pytest.approx(5.0)


# ============================================================
# 4. TRANSACTION-PROFILE INTEGRATION TESTS
# ============================================================

def test_duplicate_profile_ids(
    sample_transactions,
    sample_profiles,
):
    """Duplicate transaction profiles must be rejected."""

    profiles = pd.concat(
        [
            sample_profiles,
            sample_profiles.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate transaction IDs",
    ):

        build_amount_features(
            sample_transactions,
            profiles,
        )


def test_missing_customer_profile(
    sample_transactions,
    sample_profiles,
):
    """Every transaction must have a corresponding profile."""

    profiles = sample_profiles[
        sample_profiles["transaction_id"] != "T4"
    ].copy()

    with pytest.raises(
        ValueError,
        match="unmatched rows",
    ):

        build_amount_features(
            sample_transactions,
            profiles,
        )


def test_customer_id_mismatch(
    sample_transactions,
    sample_profiles,
):
    """Incorrect customer-profile mappings must be rejected."""

    profiles = sample_profiles.copy()

    profiles.loc[
        profiles["transaction_id"] == "T4",
        "customer_id",
    ] = "WRONG_CUSTOMER"

    with pytest.raises(
        ValueError,
        match="unmatched rows",
    ):

        build_amount_features(
            sample_transactions,
            profiles,
        )


def test_timestamp_mismatch(
    sample_transactions,
    sample_profiles,
):
    """Incorrect transaction-profile timestamps must be rejected."""

    profiles = sample_profiles.copy()

    mask = profiles["transaction_id"] == "T4"

    profiles.loc[
        mask,
        "transaction_timestamp",
    ] = (
        profiles.loc[
            mask,
            "transaction_timestamp",
        ] + pd.Timedelta(hours=1)
    )

    with pytest.raises(
        ValueError,
        match="unmatched rows",
    ):

        build_amount_features(
            sample_transactions,
            profiles,
        )


# ============================================================
# 5. DATA LEAKAGE PREVENTION TESTS
# ============================================================

def test_fraud_label_independence(
    sample_transactions,
    sample_profiles,
):
    """Fraud labels must not influence amount features."""

    original_features = build_amount_features(
        sample_transactions,
        sample_profiles,
    )

    modified = sample_transactions.copy()

    modified["is_fraud"] = 1 - modified["is_fraud"]

    modified_profiles = build_customer_profiles(modified)

    modified_features = build_amount_features(
        modified,
        modified_profiles,
    )

    pd.testing.assert_frame_equal(
        original_features,
        modified_features,
    )

    # Features must also be identical without fraud labels.

    unlabelled = sample_transactions.drop(
        columns=["is_fraud"]
    )

    unlabelled_profiles = build_customer_profiles(
        unlabelled
    )

    unlabelled_features = build_amount_features(
        unlabelled,
        unlabelled_profiles,
    )

    pd.testing.assert_frame_equal(
        original_features,
        unlabelled_features,
    )

    assert "is_fraud" not in original_features.columns


def test_future_transaction_independence(
    sample_transactions,
    sample_profiles,
):
    """Future transactions must not affect earlier features."""

    original_features = build_amount_features(
        sample_transactions,
        sample_profiles,
    )

    modified = sample_transactions.copy()

    modified.loc[
        modified["transaction_id"] == "T5",
        "amount",
    ] = 10000000.0

    modified_profiles = build_customer_profiles(modified)

    modified_features = build_amount_features(
        modified,
        modified_profiles,
    )

    earlier_ids = ["T1", "T2", "T3", "T4"]

    original_earlier = original_features[
        original_features["transaction_id"].isin(
            earlier_ids
        )
    ].reset_index(drop=True)

    modified_earlier = modified_features[
        modified_features["transaction_id"].isin(
            earlier_ids
        )
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_earlier,
        modified_earlier,
    )

    # Removing the future transaction entirely
    # must not affect earlier feature values.

    historical_only = sample_transactions[
        sample_transactions["transaction_id"] != "T5"
    ].copy()

    historical_profiles = build_customer_profiles(
        historical_only
    )

    historical_features = build_amount_features(
        historical_only,
        historical_profiles,
    )

    pd.testing.assert_frame_equal(
        original_earlier,
        historical_features.reset_index(drop=True),
    )
