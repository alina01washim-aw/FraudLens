
"""
FraudLens - Geographical Distance Feature Engineering.

Calculates the great-circle distance between a customer's
home location and merchant location using the Haversine
formula and vectorized NumPy operations.

Feature:
    - distance_from_home_km

Missing or invalid coordinates produce NaN instead
of misleading geographical distance values.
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
    / "synthetic_distance_features.csv"
)

EARTH_RADIUS_KM = 6371.0

MAX_DISTANCE_KM = np.pi * EARTH_RADIUS_KM

COORDINATE_COLUMNS = [
    "customer_latitude",
    "customer_longitude",
    "merchant_latitude",
    "merchant_longitude",
]

FEATURE_COLUMNS = [
    "distance_from_home_km",
]


# ============================================================
# 2. COORDINATE VALIDATION
# ============================================================

def prepare_coordinates(df):
    """Prepare optional geographical coordinate information."""

    coordinates = df[["transaction_id"]].copy()

    coordinates["transaction_id"] = (
        coordinates["transaction_id"].astype("string")
    )

    for column in COORDINATE_COLUMNS:

        if column not in df.columns:

            # Geographical information is optional.
            # Missing columns must not become zero coordinates.

            coordinates[column] = np.nan

        else:

            # Convert malformed coordinate values to NaN.

            coordinates[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            ).astype("float64")

    return coordinates


def valid_coordinate_mask(latitude, longitude):
    """Identify finite coordinates within geographical ranges."""

    return (
        np.isfinite(latitude)
        & np.isfinite(longitude)
        & (latitude >= -90.0)
        & (latitude <= 90.0)
        & (longitude >= -180.0)
        & (longitude <= 180.0)
    )


# ============================================================
# 3. VECTORIZED HAVERSINE ENGINE
# ============================================================

def haversine_distance(
    latitude_1,
    longitude_1,
    latitude_2,
    longitude_2,
):
    """Calculate great-circle distances in kilometres."""

    latitude_1 = np.asarray(
        latitude_1,
        dtype=np.float64,
    )

    longitude_1 = np.asarray(
        longitude_1,
        dtype=np.float64,
    )

    latitude_2 = np.asarray(
        latitude_2,
        dtype=np.float64,
    )

    longitude_2 = np.asarray(
        longitude_2,
        dtype=np.float64,
    )

    # Both locations must contain valid coordinates.

    valid = (
        valid_coordinate_mask(
            latitude_1,
            longitude_1,
        )
        &
        valid_coordinate_mask(
            latitude_2,
            longitude_2,
        )
    )

    # Replace invalid coordinates with NaN before applying
    # trigonometric operations.

    latitude_1 = np.where(
        valid,
        latitude_1,
        np.nan,
    )

    longitude_1 = np.where(
        valid,
        longitude_1,
        np.nan,
    )

    latitude_2 = np.where(
        valid,
        latitude_2,
        np.nan,
    )

    longitude_2 = np.where(
        valid,
        longitude_2,
        np.nan,
    )

    # Convert geographical degrees into radians.

    phi_1 = np.radians(latitude_1)

    phi_2 = np.radians(latitude_2)

    lambda_1 = np.radians(longitude_1)

    lambda_2 = np.radians(longitude_2)

    # Calculate differences between the locations.

    delta_phi = phi_2 - phi_1

    delta_lambda = lambda_2 - lambda_1

    # Haversine formula.

    a = (
        np.sin(delta_phi / 2.0) ** 2
        +
        np.cos(phi_1)
        * np.cos(phi_2)
        * np.sin(delta_lambda / 2.0) ** 2
    )

    # Protect against floating-point rounding errors.

    a = np.clip(
        a,
        0.0,
        1.0,
    )

    central_angle = 2.0 * np.arctan2(
        np.sqrt(a),
        np.sqrt(1.0 - a),
    )

    distance = (
        EARTH_RADIUS_KM * central_angle
    )

    return np.where(
        valid,
        distance,
        np.nan,
    )


# ============================================================
# 4. DISTANCE FEATURE GENERATION
# ============================================================

def build_distance_features(df):
    """Generate geographical distance for every transaction."""

    # Reuse the existing core transaction validation.
    # The prepared dataset also provides chronological ordering.

    transactions = prepare_transactions(df)

    # Prepare geographical coordinates separately because
    # the core transaction preparation retains only its
    # required transaction and profiling columns.

    coordinates = prepare_coordinates(df)

    # Align geographical information using transaction IDs,
    # rather than relying on input row positions.

    merged = transactions[
        ["transaction_id", "transaction_timestamp"]
    ].merge(
        coordinates,
        on="transaction_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():

        raise ValueError(
            "Transaction-coordinate mapping mismatch."
        )

    merged = merged.drop(
        columns=["_merge"]
    )

    # Calculate all geographical distances simultaneously.

    merged["distance_from_home_km"] = (
        haversine_distance(
            merged["customer_latitude"].to_numpy(
                dtype=np.float64
            ),

            merged["customer_longitude"].to_numpy(
                dtype=np.float64
            ),

            merged["merchant_latitude"].to_numpy(
                dtype=np.float64
            ),

            merged["merchant_longitude"].to_numpy(
                dtype=np.float64
            ),
        )
    )

    # Maintain consistent output ordering across modules.

    merged = merged.sort_values(
        [
            "transaction_timestamp",
            "transaction_id",
        ]
    ).reset_index(drop=True)

    # Export only transaction ID and engineered feature.

    return merged[
        ["transaction_id"] + FEATURE_COLUMNS
    ].copy()


# ============================================================
# 5. OUTPUT VALIDATION
# ============================================================

def validate_distance_features(transactions, features):
    """Validate generated geographical distance features."""

    expected_columns = [
        "transaction_id"
    ] + FEATURE_COLUMNS

    if features.columns.tolist() != expected_columns:

        raise ValueError(
            "Unexpected distance feature schema."
        )

    if len(transactions) != len(features):

        raise ValueError(
            "Distance feature row count mismatch."
        )

    if not features["transaction_id"].is_unique:

        raise ValueError(
            "Duplicate transaction IDs in distance features."
        )

    expected_ids = set(
        transactions["transaction_id"].astype("string")
    )

    actual_ids = set(
        features["transaction_id"]
    )

    if expected_ids != actual_ids:

        raise ValueError(
            "Transaction IDs do not match distance features."
        )

    # Missing geographical values are legitimate.
    # Validate only available distances.

    available_distances = features[
        "distance_from_home_km"
    ].dropna()

    if not np.isfinite(
        available_distances.to_numpy()
    ).all():

        raise ValueError(
            "Non-finite geographical distances detected."
        )

    if (available_distances < 0).any():

        raise ValueError(
            "Negative geographical distances detected."
        )

    if (
        available_distances
        > MAX_DISTANCE_KM + 1e-6
    ).any():

        raise ValueError(
            "Geographical distance exceeds Earth's "
            "maximum great-circle distance."
        )

    if "is_fraud" in features.columns:

        raise ValueError(
            "Fraud label must not appear in distance features."
        )

    print("Distance feature validation passed.")


# ============================================================
# 6. MAIN EXECUTION PIPELINE
# ============================================================

def main():
    """Generate geographical distance features."""

    print(
        "Starting FraudLens geographical distance engine..."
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

    missing_columns = [
        column
        for column in COORDINATE_COLUMNS
        if column not in transactions.columns
    ]

    if missing_columns:

        print(
            "Warning: Missing geographical columns:",
            missing_columns,
        )

    features = build_distance_features(
        transactions
    )

    validate_distance_features(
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

    distance = features["distance_from_home_km"]

    print(
        "\nGeographical distance features "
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
        f"Generated geographical features: "
        f"{len(FEATURE_COLUMNS)}"
    )

    print("\nFeature: distance_from_home_km")

    print(
        f"Available values: {distance.notna().sum():,}"
    )

    print(
        f"Unavailable values: {distance.isna().sum():,}"
    )

    print(
        f"Availability: {distance.notna().mean() * 100:.2f}%"
    )

    print("\nDescriptive statistics:")

    print(distance.describe())

    print("\nSample geographical features:")

    print(
        features.head(10).to_string(index=False)
    )

    print("\nTop 10 transactions by geographical distance:")

    print(
        features.dropna(
            subset=["distance_from_home_km"]
        ).nlargest(
            10,
            "distance_from_home_km",
        ).to_string(index=False)
    )

    print(f"\nOutput file: {OUTPUT_PATH}")

    print("-" * 60)


if __name__ == "__main__":
    main()
