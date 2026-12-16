
"""
FraudLens - Transaction Velocity Feature Tests.

Verifies rolling-window calculations, boundary conditions,
point-in-time correctness, customer isolation, and
transaction burst behaviour.
"""

import pandas as pd
import pytest

from src.fraudlens.features.velocity_features import (
    build_velocity_features,
)


# ============================================================
# 1. REUSABLE TEST DATA
# ============================================================

REFERENCE_TIME = pd.Timestamp(
    "2026-01-02 12:00:00+05:30"
)

FEATURE_COLUMNS = [
    "txn_count_1h",
    "txn_count_24h",
    "txn_amount_24h",
]


def make_transactions(rows):
    """Create controlled transactions relative to a reference time."""

    return pd.DataFrame([
        {
            "transaction_id": transaction_id,
            "customer_id": customer_id,
            "transaction_timestamp": (
                REFERENCE_TIME
                + pd.Timedelta(seconds=offset_seconds)
            ),
            "amount": float(amount),
            "merchant_id": "M1",
            "is_fraud": 0,
        }
        for (
            transaction_id,
            customer_id,
            offset_seconds,
            amount,
        ) in rows
    ])


@pytest.fixture
def sample_transactions():
    """Create transactions covering important window boundaries."""

    return make_transactions([
        # One second outside the 24-hour window.
        ("T1", "C1", -86401, 100),

        # Exactly at the 24-hour boundary.
        ("T2", "C1", -86400, 200),

        # One second outside the one-hour window.
        ("T3", "C1", -3601, 300),

        # Exactly at the one-hour boundary.
        ("T4", "C1", -3600, 400),

        # Inside both historical windows.
        ("T5", "C1", -1800, 500),

        # Current transaction at reference time.
        ("T6", "C1", 0, 600),

        # Future transaction after all history expires.
        ("T7", "C1", 86401, 700),

        # Separate customer inside the same time window.
        ("C2T1", "C2", -900, 9000),
    ])


def get_feature(features, transaction_id):
    """Retrieve features for a specific transaction."""

    return features.set_index(
        "transaction_id"
    ).loc[transaction_id]


def assert_velocity(row, count_1h, count_24h, amount_24h):
    """Verify all three velocity features."""

    assert row["txn_count_1h"] == count_1h

    assert row["txn_count_24h"] == count_24h

    assert row["txn_amount_24h"] == pytest.approx(
        amount_24h
    )


# ============================================================
# 2. MATHEMATICAL CORRECTNESS TESTS
# ============================================================

def test_first_transaction_zero_velocity(
    sample_transactions,
):
    """The first observed transaction has no prior history."""

    features = build_velocity_features(
        sample_transactions
    )

    t1 = get_feature(features, "T1")

    assert_velocity(t1, 0, 0, 0.0)


def test_one_hour_transaction_count(
    sample_transactions,
):
    """Verify the number of historical transactions in one hour."""

    features = build_velocity_features(
        sample_transactions
    )

    t6 = get_feature(features, "T6")

    # Included transactions: T4 and T5.

    assert t6["txn_count_1h"] == 2


def test_twenty_four_hour_transaction_count(
    sample_transactions,
):
    """Verify the historical 24-hour transaction count."""

    features = build_velocity_features(
        sample_transactions
    )

    t6 = get_feature(features, "T6")

    # Included transactions: T2, T3, T4, T5.

    assert t6["txn_count_24h"] == 4


def test_twenty_four_hour_transaction_amount(
    sample_transactions,
):
    """Verify total historical spending within 24 hours."""

    features = build_velocity_features(
        sample_transactions
    )

    t6 = get_feature(features, "T6")

    # Expected spending:
    # 200 + 300 + 400 + 500 = 1400

    assert t6["txn_amount_24h"] == pytest.approx(
        1400.0
    )


# ============================================================
# 3. TIME-WINDOW BOUNDARY TESTS
# ============================================================

def test_exact_one_hour_boundary():
    """Transactions exactly one hour earlier are included."""

    transactions = make_transactions([
        ("T1", "C1", -3600, 500),
        ("T2", "C1", 0, 1000),
    ])

    features = build_velocity_features(transactions)

    t2 = get_feature(features, "T2")

    assert_velocity(t2, 1, 1, 500.0)


def test_outside_one_hour_boundary():
    """Transactions older than one hour leave the one-hour window."""

    transactions = make_transactions([
        ("T1", "C1", -3601, 500),
        ("T2", "C1", 0, 1000),
    ])

    features = build_velocity_features(transactions)

    t2 = get_feature(features, "T2")

    # Excluded from one hour, retained in 24 hours.

    assert_velocity(t2, 0, 1, 500.0)


def test_exact_twenty_four_hour_boundary():
    """Transactions exactly 24 hours earlier are included."""

    transactions = make_transactions([
        ("T1", "C1", -86400, 500),
        ("T2", "C1", 0, 1000),
    ])

    features = build_velocity_features(transactions)

    t2 = get_feature(features, "T2")

    assert_velocity(t2, 0, 1, 500.0)


def test_outside_twenty_four_hour_boundary():
    """Transactions older than 24 hours are excluded."""

    transactions = make_transactions([
        ("T1", "C1", -86401, 500),
        ("T2", "C1", 0, 1000),
    ])

    features = build_velocity_features(transactions)

    t2 = get_feature(features, "T2")

    assert_velocity(t2, 0, 0, 0.0)


# ============================================================
# 4. DATA LEAKAGE PREVENTION TESTS
# ============================================================

def test_current_transaction_leakage(
    sample_transactions,
):
    """Current transaction amount must not influence its own history."""

    original_features = build_velocity_features(
        sample_transactions
    )

    modified = sample_transactions.copy()

    modified.loc[
        modified["transaction_id"] == "T6",
        "amount",
    ] = 10000000.0

    modified_features = build_velocity_features(
        modified
    )

    original_t6 = get_feature(
        original_features,
        "T6",
    )

    modified_t6 = get_feature(
        modified_features,
        "T6",
    )

    pd.testing.assert_series_equal(
        original_t6,
        modified_t6,
    )

    assert_velocity(modified_t6, 2, 4, 1400.0)


def test_future_transaction_leakage(
    sample_transactions,
):
    """Future transactions must not influence earlier features."""

    original_features = build_velocity_features(
        sample_transactions
    )

    modified = sample_transactions.copy()

    modified.loc[
        modified["transaction_id"] == "T7",
        "amount",
    ] = 10000000.0

    modified_features = build_velocity_features(
        modified
    )

    original_earlier = original_features[
        original_features["transaction_id"] != "T7"
    ].reset_index(drop=True)

    modified_earlier = modified_features[
        modified_features["transaction_id"] != "T7"
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_earlier,
        modified_earlier,
    )

    # Removing the future transaction must also
    # leave earlier feature values unchanged.

    historical_only = sample_transactions[
        sample_transactions["transaction_id"] != "T7"
    ].copy()

    historical_features = build_velocity_features(
        historical_only
    )

    pd.testing.assert_frame_equal(
        original_earlier,
        historical_features.reset_index(drop=True),
    )


def test_same_timestamp_leakage():
    """Simultaneous transactions must not enter each other's history."""

    transactions = make_transactions([
        ("T1", "C1", -600, 500),
        ("T2", "C1", 0, 1000),
        ("T3", "C1", 0, 2000),
        ("T4", "C1", 1, 3000),
    ])

    features = build_velocity_features(transactions)

    t2 = get_feature(features, "T2")

    t3 = get_feature(features, "T3")

    t4 = get_feature(features, "T4")

    # T2 and T3 occur simultaneously.
    # Neither may include the other.

    assert_velocity(t2, 1, 1, 500.0)

    assert_velocity(t3, 1, 1, 500.0)

    # Both become historical for T4.

    assert_velocity(t4, 3, 3, 3500.0)


def test_cross_customer_leakage(
    sample_transactions,
):
    """Transaction histories must remain isolated by customer."""

    original_features = build_velocity_features(
        sample_transactions
    )

    customer_two = get_feature(
        original_features,
        "C2T1",
    )

    assert_velocity(customer_two, 0, 0, 0.0)

    # Remove the second customer's transactions.

    customer_one_only = sample_transactions[
        sample_transactions["customer_id"] == "C1"
    ].copy()

    isolated_features = build_velocity_features(
        customer_one_only
    )

    original_customer_one = original_features[
        original_features["transaction_id"] != "C2T1"
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_customer_one,
        isolated_features.reset_index(drop=True),
    )


def test_fraud_label_independence(
    sample_transactions,
):
    """Fraud labels must not influence velocity features."""

    original_features = build_velocity_features(
        sample_transactions
    )

    modified = sample_transactions.copy()

    modified["is_fraud"] = 1 - modified["is_fraud"]

    modified_features = build_velocity_features(
        modified
    )

    pd.testing.assert_frame_equal(
        original_features,
        modified_features,
    )

    # Removing labels must also produce identical results.

    unlabelled = sample_transactions.drop(
        columns=["is_fraud"]
    )

    unlabelled_features = build_velocity_features(
        unlabelled
    )

    pd.testing.assert_frame_equal(
        original_features,
        unlabelled_features,
    )

    assert "is_fraud" not in original_features.columns


# ============================================================
# 5. INPUT ORDERING AND BEHAVIOURAL EDGE CASES
# ============================================================

def test_unsorted_transaction_input(
    sample_transactions,
):
    """Shuffling input rows must not change engineered features."""

    original_features = build_velocity_features(
        sample_transactions
    )

    shuffled = sample_transactions.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    shuffled_features = build_velocity_features(
        shuffled
    )

    pd.testing.assert_frame_equal(
        original_features,
        shuffled_features,
    )


def test_transaction_burst():
    """Rapid consecutive transactions must increase velocity."""

    transactions = make_transactions([
        ("T1", "C1", 0, 500),
        ("T2", "C1", 20, 600),
        ("T3", "C1", 40, 450),
        ("T4", "C1", 60, 550),
        ("T5", "C1", 80, 700),
    ])

    features = build_velocity_features(transactions)

    assert features["txn_count_1h"].tolist() == [
        0, 1, 2, 3, 4
    ]

    assert features["txn_count_24h"].tolist() == [
        0, 1, 2, 3, 4
    ]

    assert features["txn_amount_24h"].tolist() == pytest.approx([
        0.0,
        500.0,
        1100.0,
        1550.0,
        2100.0,
    ])


def test_expired_spending_window(
    sample_transactions,
):
    """Rolling spending must reset when all transactions expire."""

    features = build_velocity_features(
        sample_transactions
    )

    t6 = get_feature(features, "T6")

    t7 = get_feature(features, "T7")

    # T6 has valid historical spending.

    assert t6["txn_amount_24h"] == pytest.approx(
        1400.0
    )

    # By T7, every earlier transaction has expired.

    assert_velocity(t7, 0, 0, 0.0)

    # Validate the exact output schema.

    assert features.columns.tolist() == [
        "transaction_id",
        *FEATURE_COLUMNS,
    ]

    assert features["transaction_id"].is_unique

    assert len(features) == len(sample_transactions)
