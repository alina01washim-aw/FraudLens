
"""
FraudLens - Time-Based Behavioural Feature Tests.

Verifies timezone conversion, personalized historical
frequency, cold-start handling, configurable thresholds,
data leakage prevention, and output integrity.
"""

from zoneinfo import ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import pytest

from src.fraudlens.features.time_features import (
    build_time_features,
    validate_time_features,
)


# ============================================================
# 1. REUSABLE TEST DATA
# ============================================================

FEATURE_COLUMNS = [
    "transaction_hour",
    "is_unusual_hour",
]


def make_transactions(rows):
    """Create controlled transaction records."""

    return pd.DataFrame([
        {
            "transaction_id": transaction_id,
            "customer_id": customer_id,
            "transaction_timestamp": pd.Timestamp(timestamp),
            "amount": 500.0,
            "merchant_id": "M1",
            "is_fraud": 0,
        }
        for transaction_id, customer_id, timestamp in rows
    ])


def make_history(
    historical_hours,
    current_hour,
    customer_id="C1",
):
    """Create daily historical transactions and one current transaction."""

    start_date = pd.Timestamp(
        "2026-01-01 00:00:00+05:30"
    )

    all_hours = list(historical_hours) + [current_hour]

    rows = []

    for index, hour in enumerate(all_hours):

        timestamp = (
            start_date
            + pd.Timedelta(days=index)
            + pd.Timedelta(hours=hour)
        )

        rows.append((
            f"{customer_id}T{index + 1}",
            customer_id,
            timestamp,
        ))

    return make_transactions(rows)


@pytest.fixture
def sample_transactions():
    """Create a customer with five daytime transactions."""

    return make_history(
        historical_hours=[9, 9, 9, 9, 9],
        current_hour=3,
    )


def get_feature(features, transaction_id):
    """Retrieve features for a specific transaction."""

    return features.set_index(
        "transaction_id"
    ).loc[transaction_id]


# ============================================================
# 2. TIMEZONE AND HOUR EXTRACTION TESTS
# ============================================================

def test_local_hour_extraction():
    """Extract the correct hour from an IST timestamp."""

    transactions = make_transactions([
        (
            "T1",
            "C1",
            "2026-01-01 14:45:30+05:30",
        ),
    ])

    features = build_time_features(transactions)

    assert get_feature(
        features, "T1"
    )["transaction_hour"] == 14


def test_utc_to_ist_conversion():
    """UTC timestamps must be converted into IST."""

    transactions = make_transactions([
        (
            "T1",
            "C1",
            "2026-01-01 06:30:00+00:00",
        ),
    ])

    features = build_time_features(transactions)

    # 06:30 UTC = 12:00 IST.

    assert get_feature(
        features, "T1"
    )["transaction_hour"] == 12


def test_midnight_date_rollover():
    """Timezone conversion must correctly handle date changes."""

    transactions = make_transactions([
        (
            "T1",
            "C1",
            "2026-01-01 21:30:00+00:00",
        ),
    ])

    features = build_time_features(transactions)

    # January 1, 21:30 UTC
    # becomes January 2, 03:00 IST.

    assert get_feature(
        features, "T1"
    )["transaction_hour"] == 3


def test_configurable_timezone():
    """Changing the configured timezone must change local hours."""

    transactions = make_transactions([
        (
            "T1",
            "C1",
            "2026-01-01 06:30:00+00:00",
        ),
    ])

    ist_features = build_time_features(
        transactions,
        timezone="Asia/Kolkata",
    )

    utc_features = build_time_features(
        transactions,
        timezone="UTC",
    )

    assert get_feature(
        ist_features, "T1"
    )["transaction_hour"] == 12

    assert get_feature(
        utc_features, "T1"
    )["transaction_hour"] == 6


# ============================================================
# 3. COLD-START AND HISTORICAL FREQUENCY TESTS
# ============================================================

def test_first_transaction_cold_start(
    sample_transactions,
):
    """The first transaction must have an unknown unusual-hour state."""

    features = build_time_features(
        sample_transactions
    )

    first = get_feature(features, "C1T1")

    assert first["transaction_hour"] == 9

    assert pd.isna(
        first["is_unusual_hour"]
    )


def test_insufficient_historical_transactions(
    sample_transactions,
):
    """Transactions with fewer than five prior records remain unknown."""

    features = build_time_features(
        sample_transactions
    )

    first_five = features[
        features["transaction_id"].isin([
            "C1T1",
            "C1T2",
            "C1T3",
            "C1T4",
            "C1T5",
        ])
    ]

    assert first_five[
        "is_unusual_hour"
    ].isna().all()


def test_exact_minimum_history_boundary(
    sample_transactions,
):
    """Classification becomes available after five prior transactions."""

    features = build_time_features(
        sample_transactions,
        min_history=5,
    )

    fifth = get_feature(features, "C1T5")

    sixth = get_feature(features, "C1T6")

    assert pd.isna(
        fifth["is_unusual_hour"]
    )

    assert pd.notna(
        sixth["is_unusual_hour"]
    )

    # A configurable minimum must also be respected.

    stricter_features = build_time_features(
        sample_transactions,
        min_history=6,
    )

    assert pd.isna(
        get_feature(
            stricter_features, "C1T6"
        )["is_unusual_hour"]
    )


def test_previously_unseen_transaction_hour(
    sample_transactions,
):
    """An unseen hour must be unusual with sufficient history."""

    features = build_time_features(
        sample_transactions
    )

    sixth = get_feature(features, "C1T6")

    # Historical transactions at 3 AM: 0
    # Total historical transactions: 5
    # Historical frequency: 0%

    assert sixth["transaction_hour"] == 3

    assert sixth["is_unusual_hour"] == True


def test_frequently_observed_transaction_hour():
    """A frequently observed historical hour must not be unusual."""

    transactions = make_history(
        historical_hours=[9, 9, 9, 9, 9],
        current_hour=9,
    )

    features = build_time_features(transactions)

    sixth = get_feature(features, "C1T6")

    # Historical frequency: 5 / 5 = 100%.

    assert sixth["is_unusual_hour"] == False


# ============================================================
# 4. MATHEMATICAL THRESHOLD TESTS
# ============================================================

def test_frequency_below_threshold():
    """A historical frequency below 5% must be unusual."""

    transactions = make_history(
        historical_hours=[3] + [9] * 20,
        current_hour=3,
    )

    features = build_time_features(transactions)

    current = get_feature(features, "C1T22")

    # Historical frequency:
    # 1 / 21 = approximately 4.76%.

    assert current["is_unusual_hour"] == True


def test_frequency_exactly_at_threshold():
    """Exactly 5% must not be classified as unusual."""

    transactions = make_history(
        historical_hours=[3] + [9] * 19,
        current_hour=3,
    )

    features = build_time_features(
        transactions,
        unusual_threshold=0.05,
    )

    current = get_feature(features, "C1T21")

    # Historical frequency:
    # 1 / 20 = exactly 5%.
    #
    # Rule: frequency < threshold.
    # Equality must return False.

    assert current["is_unusual_hour"] == False


def test_custom_frequency_threshold():
    """The configured frequency threshold must control classification."""

    transactions = make_history(
        historical_hours=[3, 9, 9, 9, 9],
        current_hour=3,
    )

    lower_threshold = build_time_features(
        transactions,
        unusual_threshold=0.20,
    )

    higher_threshold = build_time_features(
        transactions,
        unusual_threshold=0.25,
    )

    # Historical frequency: 1 / 5 = 20%.

    assert get_feature(
        lower_threshold, "C1T6"
    )["is_unusual_hour"] == False

    assert get_feature(
        higher_threshold, "C1T6"
    )["is_unusual_hour"] == True


# ============================================================
# 5. DATA LEAKAGE PREVENTION TESTS
# ============================================================

def test_current_transaction_leakage(
    sample_transactions,
):
    """The current transaction must not enter its own hourly history."""

    features = build_time_features(
        sample_transactions
    )

    sixth = get_feature(features, "C1T6")

    # Correct past-only frequency: 0 / 5 = 0%.
    #
    # Incorrect frequency including current transaction:
    # 1 / 6 = approximately 16.67%.
    #
    # The correct result must be True.

    assert sixth["is_unusual_hour"] == True


def test_future_transaction_leakage(
    sample_transactions,
):
    """Adding or modifying future transactions must not affect the past."""

    original_features = build_time_features(
        sample_transactions
    )

    future = make_transactions([
        (
            "FUTURE1",
            "C1",
            "2026-02-01 03:00:00+05:30",
        ),
        (
            "FUTURE2",
            "C1",
            "2026-02-02 03:00:00+05:30",
        ),
    ])

    extended = pd.concat(
        [sample_transactions, future],
        ignore_index=True,
    )

    extended_features = build_time_features(
        extended
    )

    earlier_features = extended_features[
        extended_features["transaction_id"].isin(
            sample_transactions["transaction_id"]
        )
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_features,
        earlier_features,
    )

    # Modify future transaction timings.

    extended.loc[
        extended["transaction_id"] == "FUTURE1",
        "transaction_timestamp",
    ] = pd.Timestamp(
        "2026-02-01 18:00:00+05:30"
    )

    modified_features = build_time_features(
        extended
    )

    modified_earlier = modified_features[
        modified_features["transaction_id"].isin(
            sample_transactions["transaction_id"]
        )
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_features,
        modified_earlier,
    )


def test_same_timestamp_leakage(
    sample_transactions,
):
    """Simultaneous transactions must not enter each other's history."""

    simultaneous = make_transactions([
        (
            "SIMULTANEOUS",
            "C1",
            "2026-01-06 03:00:00+05:30",
        ),
        (
            "LATER",
            "C1",
            "2026-01-06 03:00:01+05:30",
        ),
    ])

    transactions = pd.concat(
        [sample_transactions, simultaneous],
        ignore_index=True,
    )

    features = build_time_features(transactions)

    first_current = get_feature(
        features, "C1T6"
    )

    second_current = get_feature(
        features, "SIMULTANEOUS"
    )

    later = get_feature(
        features, "LATER"
    )

    # Both simultaneous transactions see 0 / 5.

    assert first_current["is_unusual_hour"] == True

    assert second_current["is_unusual_hour"] == True

    # The later transaction sees both earlier 3 AM records.
    # Historical frequency: 2 / 7 = approximately 28.57%.

    assert later["is_unusual_hour"] == False


def test_cross_customer_isolation():
    """Each customer must have an independent hourly history."""

    customer_one = make_history(
        historical_hours=[9] * 5,
        current_hour=3,
        customer_id="C1",
    )

    customer_two = make_history(
        historical_hours=[3] * 5,
        current_hour=3,
        customer_id="C2",
    )

    transactions = pd.concat(
        [customer_one, customer_two],
        ignore_index=True,
    )

    features = build_time_features(transactions)

    # Same current hour, different historical behaviour.

    assert get_feature(
        features, "C1T6"
    )["is_unusual_hour"] == True

    assert get_feature(
        features, "C2T6"
    )["is_unusual_hour"] == False

    isolated_features = build_time_features(
        customer_one
    )

    combined_customer_one = features[
        features["transaction_id"].isin(
            customer_one["transaction_id"]
        )
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        isolated_features,
        combined_customer_one,
    )


def test_fraud_label_independence(
    sample_transactions,
):
    """Fraud labels must not influence time-based features."""

    original_features = build_time_features(
        sample_transactions
    )

    modified = sample_transactions.copy()

    modified["is_fraud"] = 1 - modified["is_fraud"]

    modified_features = build_time_features(
        modified
    )

    pd.testing.assert_frame_equal(
        original_features,
        modified_features,
    )

    unlabelled = sample_transactions.drop(
        columns=["is_fraud"]
    )

    unlabelled_features = build_time_features(
        unlabelled
    )

    pd.testing.assert_frame_equal(
        original_features,
        unlabelled_features,
    )

    assert "is_fraud" not in original_features.columns


# ============================================================
# 6. INPUT ORDERING, CONFIGURATION AND OUTPUT TESTS
# ============================================================

def test_unsorted_transaction_input(
    sample_transactions,
):
    """Shuffling input rows must not change engineered features."""

    original_features = build_time_features(
        sample_transactions
    )

    shuffled = sample_transactions.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    shuffled_features = build_time_features(
        shuffled
    )

    pd.testing.assert_frame_equal(
        original_features,
        shuffled_features,
    )


def test_invalid_configuration(
    sample_transactions,
):
    """Invalid configuration values must be rejected."""

    invalid_history_values = [
        0,
        -1,
        1.5,
        True,
        "5",
        None,
    ]

    for value in invalid_history_values:

        with pytest.raises(
            ValueError,
            match="Minimum history",
        ):

            build_time_features(
                sample_transactions,
                min_history=value,
            )

    invalid_threshold_values = [
        0,
        -0.05,
        1.01,
        np.nan,
        np.inf,
        True,
        "0.05",
        None,
    ]

    for value in invalid_threshold_values:

        with pytest.raises(
            ValueError,
            match="Unusual-hour threshold",
        ):

            build_time_features(
                sample_transactions,
                unusual_threshold=value,
            )

    with pytest.raises(ZoneInfoNotFoundError):

        build_time_features(
            sample_transactions,
            timezone="Invalid/Timezone",
        )


def test_output_schema_and_nullable_boolean(
    sample_transactions,
):
    """Validate output structure, transaction IDs and feature data types."""

    features = build_time_features(
        sample_transactions
    )

    assert features.columns.tolist() == [
        "transaction_id",
        *FEATURE_COLUMNS,
    ]

    assert len(features) == len(
        sample_transactions
    )

    assert features["transaction_id"].is_unique

    assert set(features["transaction_id"]) == set(
        sample_transactions["transaction_id"]
    )

    assert pd.api.types.is_integer_dtype(
        features["transaction_hour"]
    )

    assert features[
        "transaction_hour"
    ].notna().all()

    assert features[
        "transaction_hour"
    ].between(0, 23).all()

    assert (
        features["is_unusual_hour"].dtype
        == pd.BooleanDtype()
    )

    assert features[
        "is_unusual_hour"
    ].isna().sum() == 5

    assert features[
        "is_unusual_hour"
    ].eq(True).sum() == 1

    assert "is_fraud" not in features.columns

    validate_time_features(
        sample_transactions,
        features,
    )
