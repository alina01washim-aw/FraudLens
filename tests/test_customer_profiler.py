
"""
FraudLens - Customer Behavioural Profiling Tests.

Tests point-in-time correctness, customer isolation,
same-timestamp handling, and fraud label independence.
"""

import pandas as pd
import pytest

from src.fraudlens.profiling.customer_profiler import (
    build_customer_profiles,
)


# ============================================================
# 1. REUSABLE TEST DATA
# ============================================================

@pytest.fixture
def sample_transactions():
    """Create a controlled transaction dataset."""

    return pd.DataFrame({
        "transaction_id": [
            "T1", "T2", "T3", "T4", "T5", "T6"
        ],

        "customer_id": [
            "C1", "C1", "C1", "C1", "C2", "C2"
        ],

        "transaction_timestamp": [
            "2026-01-01 09:00:00+05:30",
            "2026-01-02 10:00:00+05:30",
            "2026-01-03 11:00:00+05:30",
            "2026-01-04 12:00:00+05:30",
            "2026-01-01 09:30:00+05:30",
            "2026-01-02 10:30:00+05:30",
        ],

        "amount": [
            400.0,
            500.0,
            600.0,
            50000.0,
            10000.0,
            20000.0,
        ],

        "merchant_id": [
            "M1", "M1", "M2", "M3", "M4", "M5"
        ],

        "is_fraud": [
            0, 0, 0, 1, 0, 0
        ],
    })


def get_profile(profiles, transaction_id):
    """Retrieve the profile for a specific transaction."""

    return profiles.set_index(
        "transaction_id"
    ).loc[transaction_id]


# ============================================================
# 2. TEST CURRENT TRANSACTION LEAKAGE
# ============================================================

def test_current_transaction_leakage(sample_transactions):
    """Current amount must not influence its own profile."""

    original_profiles = build_customer_profiles(
        sample_transactions
    )

    original = get_profile(original_profiles, "T4")

    assert original["customer_txn_count"] == 3

    assert original["customer_avg_amount"] == pytest.approx(
        500.0
    )

    assert original["customer_std_amount"] == pytest.approx(
        100.0
    )

    modified = sample_transactions.copy()

    modified.loc[
        modified["transaction_id"] == "T4",
        "amount"
    ] = 1000000.0

    modified_profiles = build_customer_profiles(modified)

    updated = get_profile(modified_profiles, "T4")

    pd.testing.assert_series_equal(
        original,
        updated,
    )


# ============================================================
# 3. TEST FUTURE TRANSACTION LEAKAGE
# ============================================================

def test_future_transaction_leakage(sample_transactions):
    """Future transactions must not change earlier profiles."""

    original_profiles = build_customer_profiles(
        sample_transactions
    )

    original = get_profile(original_profiles, "T3")

    assert original["customer_txn_count"] == 2

    assert original["customer_avg_amount"] == pytest.approx(
        450.0
    )

    modified = sample_transactions.copy()

    modified.loc[
        modified["transaction_id"] == "T4",
        "amount"
    ] = 9999999.0

    modified.loc[
        modified["transaction_id"] == "T4",
        "merchant_id"
    ] = "FUTURE_MERCHANT"

    modified_profiles = build_customer_profiles(modified)

    updated = get_profile(modified_profiles, "T3")

    pd.testing.assert_series_equal(
        original,
        updated,
    )

    # Earlier profiles must also remain unchanged
    # when future transactions are removed entirely.

    historical_only = sample_transactions[
        sample_transactions["transaction_id"] != "T4"
    ].copy()

    historical_profiles = build_customer_profiles(
        historical_only
    )

    historical = get_profile(
        historical_profiles,
        "T3",
    )

    pd.testing.assert_series_equal(
        original,
        historical,
    )


# ============================================================
# 4. TEST SAME-TIMESTAMP LEAKAGE
# ============================================================

def test_same_timestamp_leakage():
    """Simultaneous transactions must share prior history."""

    transactions = pd.DataFrame({
        "transaction_id": [
            "T1", "T2", "T3", "T4", "T5"
        ],

        "customer_id": [
            "C1", "C1", "C1", "C1", "C1"
        ],

        "transaction_timestamp": [
            "2026-01-01 09:00:00+05:30",
            "2026-01-02 09:00:00+05:30",
            "2026-01-03 09:00:00+05:30",
            "2026-01-03 09:00:00+05:30",
            "2026-01-04 09:00:00+05:30",
        ],

        "amount": [
            400.0,
            600.0,
            5000.0,
            9000.0,
            700.0,
        ],

        "merchant_id": [
            "M1", "M2", "M3", "M3", "M3"
        ],
    })

    profiles = build_customer_profiles(transactions)

    t3 = get_profile(profiles, "T3")

    t4 = get_profile(profiles, "T4")

    t5 = get_profile(profiles, "T5")

    # Both simultaneous transactions must see
    # only the first two historical transactions.

    assert t3["customer_txn_count"] == 2

    assert t4["customer_txn_count"] == 2

    assert t3["customer_avg_amount"] == pytest.approx(
        500.0
    )

    assert t4["customer_avg_amount"] == pytest.approx(
        500.0
    )

    assert t3["time_since_last_txn_sec"] == pytest.approx(
        86400.0
    )

    assert t4["time_since_last_txn_sec"] == pytest.approx(
        86400.0
    )

    # Neither simultaneous transaction may make
    # the merchant appear familiar to the other.

    assert bool(t3["is_new_merchant"])

    assert bool(t4["is_new_merchant"])

    # The next transaction must include both
    # simultaneous transactions in its history.

    assert t5["customer_txn_count"] == 4

    assert t5["customer_avg_amount"] == pytest.approx(
        3750.0
    )

    assert not bool(t5["is_new_merchant"])


# ============================================================
# 5. TEST CROSS-CUSTOMER LEAKAGE
# ============================================================

def test_cross_customer_leakage(sample_transactions):
    """One customer's history must not affect another."""

    original_profiles = build_customer_profiles(
        sample_transactions
    )

    original_c1 = original_profiles[
        original_profiles["customer_id"] == "C1"
    ].reset_index(drop=True)

    modified = sample_transactions.copy()

    modified.loc[
        modified["customer_id"] == "C2",
        "amount"
    ] = 10000000.0

    modified.loc[
        modified["customer_id"] == "C2",
        "merchant_id"
    ] = "DIFFERENT_MERCHANT"

    modified_profiles = build_customer_profiles(modified)

    modified_c1 = modified_profiles[
        modified_profiles["customer_id"] == "C1"
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_c1,
        modified_c1,
    )

    c2_first = get_profile(
        original_profiles,
        "T5",
    )

    c2_second = get_profile(
        original_profiles,
        "T6",
    )

    assert c2_first["customer_txn_count"] == 0

    assert c2_second["customer_txn_count"] == 1

    assert c2_second["customer_avg_amount"] == pytest.approx(
        10000.0
    )


# ============================================================
# 6. TEST FRAUD LABEL LEAKAGE
# ============================================================

def test_fraud_label_leakage(sample_transactions):
    """Fraud labels must not influence customer profiles."""

    original_profiles = build_customer_profiles(
        sample_transactions
    )

    modified = sample_transactions.copy()

    # Reverse every fraud label.

    modified["is_fraud"] = 1 - modified["is_fraud"]

    modified_profiles = build_customer_profiles(modified)

    pd.testing.assert_frame_equal(
        original_profiles,
        modified_profiles,
    )

    # Profiling must also work without fraud labels.

    unlabelled = sample_transactions.drop(
        columns=["is_fraud"]
    )

    unlabelled_profiles = build_customer_profiles(
        unlabelled
    )

    pd.testing.assert_frame_equal(
        original_profiles,
        unlabelled_profiles,
    )

    assert "is_fraud" not in original_profiles.columns


# ============================================================
# 7. COLD-START AND EDGE-CASE TESTS
# ============================================================

def test_cold_start_boundary():
    """Verify the five-transaction cold-start threshold."""

    transactions = pd.DataFrame({
        "transaction_id": [
            f"T{i}" for i in range(1, 7)
        ],
        "customer_id": ["C1"] * 6,
        "transaction_timestamp": pd.date_range(
            start="2026-01-01",
            periods=6,
            freq="D",
            tz="Asia/Kolkata",
        ),
        "amount": [
            100.0, 200.0, 300.0,
            400.0, 500.0, 600.0,
        ],
        "merchant_id": ["M1"] * 6,
    })

    profiles = build_customer_profiles(transactions)

    assert profiles["customer_txn_count"].tolist() == [
        0, 1, 2, 3, 4, 5
    ]

    assert profiles["is_cold_start"].tolist() == [
        True, True, True, True, True, False
    ]

    first = get_profile(profiles, "T1")

    assert pd.isna(first["customer_avg_amount"])
    assert pd.isna(first["customer_std_amount"])
    assert pd.isna(first["customer_typical_hour"])
    assert pd.isna(first["time_since_last_txn_sec"])
    assert pd.isna(first["is_new_merchant"])

    second = get_profile(profiles, "T2")

    assert second["customer_avg_amount"] == pytest.approx(
        100.0
    )

    assert pd.isna(second["customer_std_amount"])

    sixth = get_profile(profiles, "T6")

    assert sixth["customer_avg_amount"] == pytest.approx(
        300.0
    )


def test_constant_transaction_amounts(sample_transactions):
    """Constant historical spending must have zero deviation."""

    transactions = sample_transactions.copy()

    transactions["amount"] = 500.0

    profiles = build_customer_profiles(transactions)

    profile = get_profile(profiles, "T4")

    assert profile["customer_avg_amount"] == pytest.approx(
        500.0
    )

    assert profile["customer_std_amount"] == pytest.approx(
        0.0
    )


def test_missing_merchant_information(sample_transactions):
    """Missing merchant history must preserve uncertainty."""

    transactions = sample_transactions.copy()

    transactions.loc[
        transactions["transaction_id"] == "T1",
        "merchant_id"
    ] = pd.NA

    transactions.loc[
        transactions["transaction_id"] == "T3",
        "merchant_id"
    ] = "M1"

    profiles = build_customer_profiles(transactions)

    t2 = get_profile(profiles, "T2")
    t3 = get_profile(profiles, "T3")
    t4 = get_profile(profiles, "T4")

    # Missing historical information prevents a
    # confident merchant novelty decision.

    assert pd.isna(t2["is_new_merchant"])

    # A previously observed merchant is familiar.

    assert not bool(t3["is_new_merchant"])

    # An unseen merchant remains uncertain when
    # some historical merchant IDs are unavailable.

    assert pd.isna(t4["is_new_merchant"])


def test_missing_merchant_column(sample_transactions):
    """Merchant information is optional."""

    transactions = sample_transactions.drop(
        columns=["merchant_id"]
    )

    profiles = build_customer_profiles(transactions)

    assert len(profiles) == len(transactions)

    assert profiles["is_new_merchant"].isna().all()

    assert (
        profiles["customer_unique_merchants"] == 0
    ).all()

    profile = get_profile(profiles, "T4")

    assert profile["customer_avg_amount"] == pytest.approx(
        500.0
    )


# ============================================================
# 8. INVALID INPUT TESTS
# ============================================================

@pytest.mark.parametrize(
    "invalid_case",
    [
        "duplicate_id",
        "missing_column",
        "negative_amount",
        "missing_timezone",
        "empty_dataset",
    ],
)
def test_invalid_transaction_input(
    sample_transactions,
    invalid_case,
):
    """Reject invalid inputs instead of silently processing them."""

    transactions = sample_transactions.copy()

    if invalid_case == "duplicate_id":

        transactions.loc[1, "transaction_id"] = (
            transactions.loc[0, "transaction_id"]
        )

    elif invalid_case == "missing_column":

        transactions = transactions.drop(
            columns=["customer_id"]
        )

    elif invalid_case == "negative_amount":

        transactions.loc[0, "amount"] = -500.0

    elif invalid_case == "missing_timezone":

        transactions.loc[
            0,
            "transaction_timestamp"
        ] = "2026-01-01 09:00:00"

    elif invalid_case == "empty_dataset":

        transactions = transactions.iloc[0:0].copy()

    with pytest.raises(ValueError):

        build_customer_profiles(transactions)
