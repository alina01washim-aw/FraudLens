
"""
FraudLens - Geographical Distance Feature Tests.

Verifies Haversine calculations, geographical boundaries,
missing coordinates, numerical stability, transaction
mapping, and data leakage prevention.
"""

import numpy as np
import pandas as pd
import pytest

from src.fraudlens.features.distance_features import (
    haversine_distance,
    build_distance_features,
    validate_distance_features,
)


# ============================================================
# 1. REUSABLE TEST DATA
# ============================================================

EARTH_RADIUS_KM = 6371.0

COORDINATE_COLUMNS = [
    "customer_latitude",
    "customer_longitude",
    "merchant_latitude",
    "merchant_longitude",
]


@pytest.fixture
def sample_transactions():
    """Create controlled geographical transaction data."""

    return pd.DataFrame({
        "transaction_id": [
            "T1", "T2", "T3", "T4", "T5"
        ],

        "customer_id": [
            "C1", "C1", "C1", "C2", "C2"
        ],

        "transaction_timestamp": [
            "2026-01-01 09:00:00+05:30",
            "2026-01-02 09:00:00+05:30",
            "2026-01-03 09:00:00+05:30",
            "2026-01-04 09:00:00+05:30",
            "2026-01-05 09:00:00+05:30",
        ],

        "amount": [
            500.0,
            700.0,
            1200.0,
            800.0,
            1500.0,
        ],

        "merchant_id": [
            "M1", "M2", "M3", "M4", "M5"
        ],

        "customer_latitude": [
            0.0, 0.0, 0.0, 90.0, 90.0
        ],

        "customer_longitude": [
            0.0, 0.0, 0.0, 0.0, 0.0
        ],

        "merchant_latitude": [
            0.0, 1.0, 0.0, 0.0, -90.0
        ],

        "merchant_longitude": [
            0.0, 0.0, 1.0, 0.0, 0.0
        ],

        "is_fraud": [
            0, 0, 0, 1, 1
        ],
    })


def get_distance(features, transaction_id):
    """Retrieve geographical distance for one transaction."""

    return features.set_index(
        "transaction_id"
    ).loc[
        transaction_id,
        "distance_from_home_km",
    ]


# ============================================================
# 2. MATHEMATICAL CORRECTNESS TESTS
# ============================================================

def test_identical_coordinates():
    """Identical coordinates must produce zero distance."""

    distance = haversine_distance(
        22.5726,
        88.3639,
        22.5726,
        88.3639,
    )

    assert distance.item() == pytest.approx(
        0.0,
        abs=1e-10,
    )


def test_one_degree_latitude_difference():
    """One degree of latitude is approximately 111.19 km."""

    distance = haversine_distance(
        0.0, 0.0,
        1.0, 0.0,
    )

    expected = EARTH_RADIUS_KM * np.pi / 180.0

    assert distance.item() == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_one_degree_longitude_at_equator():
    """One degree of longitude at the equator is 111.19 km."""

    distance = haversine_distance(
        0.0, 0.0,
        0.0, 1.0,
    )

    expected = EARTH_RADIUS_KM * np.pi / 180.0

    assert distance.item() == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_quarter_circle_distance():
    """A 90-degree separation equals one-quarter circumference."""

    distance = haversine_distance(
        0.0, 0.0,
        0.0, 90.0,
    )

    expected = np.pi * EARTH_RADIUS_KM / 2.0

    assert distance.item() == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_antipodal_locations():
    """Opposite points must produce the maximum spherical distance."""

    distance = haversine_distance(
        0.0, 0.0,
        0.0, 180.0,
    )

    expected = np.pi * EARTH_RADIUS_KM

    assert distance.item() == pytest.approx(
        expected,
        abs=1e-6,
    )

    assert np.isfinite(distance).item()


def test_distance_symmetry():
    """Distance from A to B must equal distance from B to A."""

    forward = haversine_distance(
        22.5726, 88.3639,
        19.0760, 72.8777,
    )

    reverse = haversine_distance(
        19.0760, 72.8777,
        22.5726, 88.3639,
    )

    assert forward.item() == pytest.approx(
        reverse.item(),
        abs=1e-8,
    )


def test_international_date_line_crossing():
    """Longitude wrapping must produce the shortest distance."""

    distance = haversine_distance(
        0.0, 179.0,
        0.0, -179.0,
    )

    # The shortest angular separation is 2 degrees.

    expected = (
        EARTH_RADIUS_KM
        * np.radians(2.0)
    )

    assert distance.item() == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_polar_coordinates():
    """Valid polar coordinates must remain numerically stable."""

    north_to_south = haversine_distance(
        90.0, 0.0,
        -90.0, 0.0,
    )

    same_pole = haversine_distance(
        90.0, 0.0,
        90.0, 120.0,
    )

    assert north_to_south.item() == pytest.approx(
        np.pi * EARTH_RADIUS_KM,
        abs=1e-6,
    )

    # All longitudes meet at the same geographical pole.

    assert same_pole.item() == pytest.approx(
        0.0,
        abs=1e-8,
    )


# ============================================================
# 3. MISSING AND INVALID COORDINATE TESTS
# ============================================================

def test_missing_customer_coordinates(
    sample_transactions,
):
    """Missing customer coordinates must produce NaN."""

    transactions = sample_transactions.copy()

    transactions.loc[
        transactions["transaction_id"] == "T1",
        "customer_latitude",
    ] = np.nan

    features = build_distance_features(
        transactions
    )

    assert pd.isna(
        get_distance(features, "T1")
    )


def test_missing_merchant_coordinates(
    sample_transactions,
):
    """Missing merchant coordinates must produce NaN."""

    transactions = sample_transactions.copy()

    transactions.loc[
        transactions["transaction_id"] == "T1",
        "merchant_longitude",
    ] = np.nan

    features = build_distance_features(
        transactions
    )

    assert pd.isna(
        get_distance(features, "T1")
    )


def test_invalid_latitude(
    sample_transactions,
):
    """Latitudes outside the valid range must produce NaN."""

    transactions = sample_transactions.copy()

    transactions.loc[
        transactions["transaction_id"] == "T1",
        "customer_latitude",
    ] = 91.0

    transactions.loc[
        transactions["transaction_id"] == "T2",
        "merchant_latitude",
    ] = -91.0

    features = build_distance_features(
        transactions
    )

    assert pd.isna(
        get_distance(features, "T1")
    )

    assert pd.isna(
        get_distance(features, "T2")
    )


def test_invalid_longitude(
    sample_transactions,
):
    """Longitudes outside the valid range must produce NaN."""

    transactions = sample_transactions.copy()

    transactions.loc[
        transactions["transaction_id"] == "T1",
        "customer_longitude",
    ] = 181.0

    transactions.loc[
        transactions["transaction_id"] == "T2",
        "merchant_longitude",
    ] = -181.0

    features = build_distance_features(
        transactions
    )

    assert pd.isna(
        get_distance(features, "T1")
    )

    assert pd.isna(
        get_distance(features, "T2")
    )


def test_non_numeric_coordinates(
    sample_transactions,
):
    """Malformed coordinates must become unavailable features."""

    transactions = sample_transactions.copy()

    # Allow malformed strings in the test input.

    transactions["merchant_latitude"] = (
        transactions["merchant_latitude"].astype(object)
    )

    transactions.loc[
        transactions["transaction_id"] == "T1",
        "merchant_latitude",
    ] = "invalid_coordinate"

    features = build_distance_features(
        transactions
    )

    assert pd.isna(
        get_distance(features, "T1")
    )

    assert pd.notna(
        get_distance(features, "T2")
    )


def test_infinite_coordinates(
    sample_transactions,
):
    """Infinite geographical coordinates must produce NaN."""

    transactions = sample_transactions.copy()

    transactions.loc[
        transactions["transaction_id"] == "T1",
        "customer_latitude",
    ] = np.inf

    transactions.loc[
        transactions["transaction_id"] == "T2",
        "merchant_longitude",
    ] = -np.inf

    features = build_distance_features(
        transactions
    )

    assert pd.isna(
        get_distance(features, "T1")
    )

    assert pd.isna(
        get_distance(features, "T2")
    )


def test_missing_geographical_columns(
    sample_transactions,
):
    """Optional missing coordinate columns must not break the module."""

    # Test one missing coordinate column.

    partial = sample_transactions.drop(
        columns=["merchant_longitude"]
    )

    partial_features = build_distance_features(
        partial
    )

    assert partial_features[
        "distance_from_home_km"
    ].isna().all()

    # Test all geographical columns missing.

    transactions = sample_transactions.drop(
        columns=COORDINATE_COLUMNS
    )

    features = build_distance_features(
        transactions
    )

    assert len(features) == len(transactions)

    assert features[
        "distance_from_home_km"
    ].isna().all()

    validate_distance_features(
        transactions,
        features,
    )


def test_mixed_valid_and_invalid_coordinates(
    sample_transactions,
):
    """Invalid records must not affect valid geographical records."""

    transactions = sample_transactions.copy()

    transactions.loc[
        transactions["transaction_id"] == "T2",
        "customer_latitude",
    ] = np.nan

    transactions.loc[
        transactions["transaction_id"] == "T3",
        "merchant_longitude",
    ] = 999.0

    features = build_distance_features(
        transactions
    )

    assert get_distance(
        features, "T1"
    ) == pytest.approx(0.0)

    assert pd.isna(
        get_distance(features, "T2")
    )

    assert pd.isna(
        get_distance(features, "T3")
    )

    assert get_distance(
        features, "T4"
    ) == pytest.approx(
        np.pi * EARTH_RADIUS_KM / 2.0
    )

    assert get_distance(
        features, "T5"
    ) == pytest.approx(
        np.pi * EARTH_RADIUS_KM
    )

    validate_distance_features(
        transactions,
        features,
    )


# ============================================================
# 4. DATA INTEGRITY AND LEAKAGE PREVENTION
# ============================================================

def test_unsorted_transaction_input(
    sample_transactions,
):
    """Shuffling rows must not change geographical features."""

    original_features = build_distance_features(
        sample_transactions
    )

    shuffled = sample_transactions.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    shuffled_features = build_distance_features(
        shuffled
    )

    pd.testing.assert_frame_equal(
        original_features,
        shuffled_features,
    )


def test_fraud_label_independence(
    sample_transactions,
):
    """Fraud labels must not influence geographical distances."""

    original_features = build_distance_features(
        sample_transactions
    )

    modified = sample_transactions.copy()

    modified["is_fraud"] = 1 - modified["is_fraud"]

    modified_features = build_distance_features(
        modified
    )

    pd.testing.assert_frame_equal(
        original_features,
        modified_features,
    )

    # Removing labels must also preserve feature values.

    unlabelled = sample_transactions.drop(
        columns=["is_fraud"]
    )

    unlabelled_features = build_distance_features(
        unlabelled
    )

    pd.testing.assert_frame_equal(
        original_features,
        unlabelled_features,
    )

    assert "is_fraud" not in original_features.columns


def test_future_transaction_independence(
    sample_transactions,
):
    """Future coordinates must not affect earlier transactions."""

    original_features = build_distance_features(
        sample_transactions
    )

    modified = sample_transactions.copy()

    modified.loc[
        modified["transaction_id"] == "T5",
        "merchant_latitude",
    ] = 45.0

    modified.loc[
        modified["transaction_id"] == "T5",
        "merchant_longitude",
    ] = 120.0

    modified_features = build_distance_features(
        modified
    )

    original_earlier = original_features[
        original_features["transaction_id"] != "T5"
    ].reset_index(drop=True)

    modified_earlier = modified_features[
        modified_features["transaction_id"] != "T5"
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        original_earlier,
        modified_earlier,
    )

    # Removing a future transaction must not affect earlier rows.

    historical_only = sample_transactions[
        sample_transactions["transaction_id"] != "T5"
    ].copy()

    historical_features = build_distance_features(
        historical_only
    )

    pd.testing.assert_frame_equal(
        original_earlier,
        historical_features.reset_index(drop=True),
    )


def test_output_schema_and_transaction_mapping(
    sample_transactions,
):
    """Validate output structure, IDs, values, and geographical ranges."""

    features = build_distance_features(
        sample_transactions
    )

    assert features.columns.tolist() == [
        "transaction_id",
        "distance_from_home_km",
    ]

    assert len(features) == len(sample_transactions)

    assert features["transaction_id"].is_unique

    assert set(features["transaction_id"]) == set(
        sample_transactions["transaction_id"]
    )

    assert features[
        "distance_from_home_km"
    ].notna().all()

    assert np.isfinite(
        features["distance_from_home_km"]
    ).all()

    assert features[
        "distance_from_home_km"
    ].between(
        0.0,
        np.pi * EARTH_RADIUS_KM + 1e-6,
    ).all()

    # Check distances against their correct transaction IDs.

    expected = {
        "T1": 0.0,
        "T2": np.pi * EARTH_RADIUS_KM / 180.0,
        "T3": np.pi * EARTH_RADIUS_KM / 180.0,
        "T4": np.pi * EARTH_RADIUS_KM / 2.0,
        "T5": np.pi * EARTH_RADIUS_KM,
    }

    for transaction_id, expected_distance in expected.items():

        assert get_distance(
            features,
            transaction_id,
        ) == pytest.approx(
            expected_distance,
            abs=1e-6,
        )

    validate_distance_features(
        sample_transactions,
        features,
    )
