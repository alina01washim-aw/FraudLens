
"""
FraudLens - Merchant Category Risk Feature Tests.

Verifies personalized category rarity calculations,
missing-value handling, category normalization,
cold-start behaviour, configuration validation,
and point-in-time data leakage prevention.
"""

import numpy as np
import pandas as pd
import pytest

from src.fraudlens.features.merchant_features import (
    build_merchant_features,
    validate_merchant_features,
)


# ============================================================
# 1. REUSABLE TEST DATA
# ============================================================

FEATURE_COLUMNS = [
    "merchant_category_risk",
]


def make_transactions(
    categories,
    customer_id="C1",
    start_date="2026-01-01 10:00:00+05:30",
):
    """Create controlled daily transaction records."""

    start_timestamp = pd.Timestamp(start_date)

    return pd.DataFrame([
        {
            "transaction_id": f"{customer_id}T{index + 1}",
            "customer_id": customer_id,
            "transaction_timestamp": (
                start_timestamp
                + pd.Timedelta(days=index)
            ),
            "amount": 500.0,
            "merchant_id": f"M{index + 1}",
            "merchant_category": category,
            "is_fraud": 0,
        }
        for index, category in enumerate(categories)
    ])


@pytest.fixture
def sample_transactions():
    """Create a customer with five historical purchases."""

    return make_transactions([
        "grocery",
        "grocery",
        "grocery",
        "grocery",
        "fuel",
        "electronics",
    ])


def get_score(features, transaction_id):
    """Retrieve category rarity for a specific transaction."""

    return features.set_index(
        "transaction_id"
    ).loc[
        transaction_id,
        "merchant_category_risk",
    ]


# ============================================================
# 2. MATHEMATICAL RARITY CALCULATION TESTS
# ============================================================

def test_basic_rarity_calculation():
    """Verify personalized category rarity mathematics."""

    transactions = make_transactions([
        "grocery",
        "grocery",
        "grocery",
        "grocery",
        "fuel",
        "grocery",
    ])

    features = build_merchant_features(
        transactions
    )

    score = get_score(features, "C1T6")

    # Four grocery transactions out of five known records.
    #
    # Rarity = 1 - (4 / 5) = 0.20

    assert score == pytest.approx(0.20)


def test_previously_unseen_category(
    sample_transactions,
):
    """An unseen category must receive a rarity score of one."""

    features = build_merchant_features(
        sample_transactions
    )

    score = get_score(features, "C1T6")

    # Electronics has never appeared in prior history.
    #
    # Rarity = 1 - (0 / 5) = 1.0

    assert score == pytest.approx(1.0)


def test_fully_familiar_category():
    """A category representing all known history must score zero."""

    transactions = make_transactions(
        ["grocery"] * 6
    )

    features = build_merchant_features(
        transactions
    )

    score = get_score(features, "C1T6")

    # All five prior transactions are grocery purchases.
    #
    # Rarity = 1 - (5 / 5) = 0.0

    assert score == pytest.approx(0.0)


# ============================================================
# 3. COLD-START AND HISTORY ELIGIBILITY TESTS
# ============================================================

def test_first_transaction_cold_start(
    sample_transactions,
):
    """The first transaction must have an unavailable score."""

    features = build_merchant_features(
        sample_transactions
    )

    assert pd.isna(
        get_score(features, "C1T1")
    )


def test_insufficient_known_history():
    """Missing categories must not satisfy minimum history."""

    transactions = make_transactions([
        "grocery",
        None,
        "fuel",
        pd.NA,
        "grocery",
        np.nan,
        "electronics",
    ])

    features = build_merchant_features(
        transactions
    )

    # Six previous transactions exist,
    # but only three have known categories.

    assert pd.isna(
        get_score(features, "C1T7")
    )


def test_exact_minimum_history_boundary(
    sample_transactions,
):
    """Scores become available after five known prior records."""

    features = build_merchant_features(
        sample_transactions,
        min_history=5,
    )

    # The fifth transaction has four prior records.

    assert pd.isna(
        get_score(features, "C1T5")
    )

    # The sixth transaction has five prior records.

    assert pd.notna(
        get_score(features, "C1T6")
    )

    assert features[
        "merchant_category_risk"
    ].isna().sum() == 5


def test_configurable_minimum_history(
    sample_transactions,
):
    """The configured history requirement must be respected."""

    lower_requirement = build_merchant_features(
        sample_transactions,
        min_history=1,
    )

    higher_requirement = build_merchant_features(
        sample_transactions,
        min_history=6,
    )

    assert pd.notna(
        get_score(lower_requirement, "C1T2")
    )

    assert pd.isna(
        get_score(higher_requirement, "C1T6")
    )


# ============================================================
# 4. MISSING CATEGORY HANDLING TESTS
# ============================================================

def test_missing_current_category():
    """An unknown current category must remain unscored."""

    transactions = make_transactions([
        "grocery",
        "grocery",
        "grocery",
        "grocery",
        "fuel",
        None,
    ])

    features = build_merchant_features(
        transactions
    )

    # Five known historical records are available,
    # but the current category is missing.

    assert pd.isna(
        get_score(features, "C1T6")
    )


def test_missing_historical_categories():
    """Unknown categories must not enter the denominator."""

    transactions = make_transactions([
        "grocery",
        "grocery",
        "grocery",
        "grocery",
        "fuel",
        None,
        pd.NA,
        np.nan,
        "grocery",
    ])

    features = build_merchant_features(
        transactions
    )

    score = get_score(features, "C1T9")

    # Total previous transactions: 8
    # Known previous categories: 5
    # Historical grocery transactions: 4
    #
    # Correct rarity = 1 - (4 / 5) = 0.20
    # Incorrect rarity = 1 - (4 / 8) = 0.50

    assert score == pytest.approx(0.20)

    assert score != pytest.approx(0.50)


def test_missing_category_column(
    sample_transactions,
):
    """An absent category column must produce unavailable scores."""

    transactions = sample_transactions.drop(
        columns=["merchant_category"]
    )

    features = build_merchant_features(
        transactions
    )

    assert len(features) == len(transactions)

    assert features[
        "merchant_category_risk"
    ].isna().all()

    validate_merchant_features(
        transactions,
        features,
    )


# ============================================================
# 5. CATEGORY NORMALIZATION TESTS
# ============================================================

def test_case_insensitive_normalization():
    """Different letter cases must represent the same category."""

    transactions = make_transactions([
        "GROCERY",
        "Grocery",
        "grocery",
        "GrOcErY",
        "GROCERY",
        "grocery",
    ])

    features = build_merchant_features(
        transactions
    )

    # All historical records represent grocery purchases.

    assert get_score(
        features, "C1T6"
    ) == pytest.approx(0.0)


def test_whitespace_normalization():
    """Surrounding whitespace must not create new categories."""

    transactions = make_transactions([
        "grocery",
        " grocery",
        "grocery ",
        "  grocery  ",
        "\tgrocery\t",
        " grocery ",
    ])

    features = build_merchant_features(
        transactions
    )

    assert get_score(
        features, "C1T6"
    ) == pytest.approx(0.0)


def test_empty_and_blank_categories():
    """Empty and whitespace-only categories must remain unknown."""

    transactions = make_transactions([
        "grocery",
        "grocery",
        "grocery",
        "grocery",
        "",
        "   ",
        "grocery",
        "\t",
        "grocery",
    ])

    features = build_merchant_features(
        transactions
    )

    # Blank categories must remain unavailable.

    assert pd.isna(
        get_score(features, "C1T5")
    )

    assert pd.isna(
        get_score(features, "C1T6")
    )

    # Only four known prior records exist for T7.

    assert pd.isna(
        get_score(features, "C1T7")
    )

    assert pd.isna(
        get_score(features, "C1T8")
    )

    # T9 now has five known grocery records.
    # Blank categories were excluded from history.

    assert get_score(
        features, "C1T9"
    ) == pytest.approx(0.0)


# ============================================================
# 6. DATA LEAKAGE PREVENTION TESTS
# ============================================================

def test_current_transaction_leakage(
    sample_transactions,
):
    """The current transaction must not enter its own history."""

    features = build_merchant_features(
        sample_transactions
    )

    score = get_score(features, "C1T6")

    # Correct past-only calculation:
    # 1 - (0 / 5) = 1.0
    #
    # Incorrect calculation including current record:
    # 1 - (1 / 6) = approximately 0.8333

    assert score == pytest.approx(1.0)

    assert score != pytest.approx(
        1.0 - (1.0 / 6.0)
    )


def test_future_transaction_leakage(
    sample_transactions,
):
    """Adding or modifying future transactions must not change past scores."""

    original_features = build_merchant_features(
        sample_transactions
    )

    future_transactions = make_transactions(
        ["electronics", "electronics"],
        start_date="2026-02-01 10:00:00+05:30",
    )

    future_transactions["transaction_id"] = [
        "FUTURE1",
        "FUTURE2",
    ]

    extended = pd.concat(
        [
            sample_transactions,
            future_transactions,
        ],
        ignore_index=True,
    )

    extended_features = build_merchant_features(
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

    # Modify a future merchant category.

    extended.loc[
        extended["transaction_id"] == "FUTURE1",
        "merchant_category",
    ] = "grocery"

    modified_features = build_merchant_features(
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
    """Simultaneous transactions must not influence each other's history."""

    simultaneous = (
        sample_transactions.iloc[[-1]].copy()
    )

    simultaneous["transaction_id"] = (
        "SIMULTANEOUS"
    )

    later = simultaneous.copy()

    later["transaction_id"] = "LATER"

    later["transaction_timestamp"] = (
        later["transaction_timestamp"]
        + pd.Timedelta(seconds=1)
    )

    transactions = pd.concat(
        [
            sample_transactions,
            simultaneous,
            later,
        ],
        ignore_index=True,
    )

    features = build_merchant_features(
        transactions
    )

    # Both simultaneous electronics transactions
    # must see the same five historical records.

    assert get_score(
        features, "C1T6"
    ) == pytest.approx(1.0)

    assert get_score(
        features, "SIMULTANEOUS"
    ) == pytest.approx(1.0)

    # The later transaction sees both electronics records.
    #
    # Rarity = 1 - (2 / 7)

    assert get_score(
        features, "LATER"
    ) == pytest.approx(
        1.0 - (2.0 / 7.0)
    )


def test_cross_customer_isolation():
    """Every customer must have independent category history."""

    customer_one = make_transactions(
        ["grocery"] * 5 + ["electronics"],
        customer_id="C1",
    )

    customer_two = make_transactions(
        ["electronics"] * 6,
        customer_id="C2",
    )

    combined = pd.concat(
        [customer_one, customer_two],
        ignore_index=True,
    )

    features = build_merchant_features(
        combined
    )

    # Electronics is unseen for customer C1.

    assert get_score(
        features, "C1T6"
    ) == pytest.approx(1.0)

    # Electronics is fully familiar for customer C2.

    assert get_score(
        features, "C2T6"
    ) == pytest.approx(0.0)

    isolated_features = build_merchant_features(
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
    """Fraud labels must not influence category rarity scores."""

    original_features = build_merchant_features(
        sample_transactions
    )

    modified = sample_transactions.copy()

    modified["is_fraud"] = (
        1 - modified["is_fraud"]
    )

    modified_features = build_merchant_features(
        modified
    )

    pd.testing.assert_frame_equal(
        original_features,
        modified_features,
    )

    # The feature must also work without fraud labels.

    unlabelled = sample_transactions.drop(
        columns=["is_fraud"]
    )

    unlabelled_features = build_merchant_features(
        unlabelled
    )

    pd.testing.assert_frame_equal(
        original_features,
        unlabelled_features,
    )

    assert "is_fraud" not in original_features.columns


# ============================================================
# 7. INPUT ORDERING AND OUTPUT VALIDATION TESTS
# ============================================================

def test_unsorted_transaction_input(
    sample_transactions,
):
    """Shuffling input records must not change feature results."""

    original_features = build_merchant_features(
        sample_transactions
    )

    shuffled = sample_transactions.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    shuffled_features = build_merchant_features(
        shuffled
    )

    pd.testing.assert_frame_equal(
        original_features,
        shuffled_features,
    )


def test_configuration_and_output_validation(
    sample_transactions,
):
    """Validate configuration, schema, data types and score range."""

    # Reject invalid minimum history values.

    invalid_history_values = [
        0,
        -1,
        1.5,
        True,
        np.bool_(True),
        "5",
        None,
        np.nan,
        np.inf,
    ]

    for value in invalid_history_values:

        with pytest.raises(
            ValueError,
            match="Minimum history",
        ):

            build_merchant_features(
                sample_transactions,
                min_history=value,
            )

    # Generate a valid feature dataset.

    features = build_merchant_features(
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

    assert pd.api.types.is_float_dtype(
        features["merchant_category_risk"]
    )

    available_scores = features[
        "merchant_category_risk"
    ].dropna()

    assert np.isfinite(
        available_scores.to_numpy()
    ).all()

    assert available_scores.between(
        0.0,
        1.0,
    ).all()

    assert features[
        "merchant_category_risk"
    ].isna().sum() == 5

    assert "is_fraud" not in features.columns

    validate_merchant_features(
        sample_transactions,
        features,
    )

    # Deliberately corrupt the generated scores.
    # The output validator must reject them.

    for invalid_score in [-0.1, 1.1]:

        corrupted = features.copy()

        corrupted.loc[
            corrupted["transaction_id"] == "C1T6",
            "merchant_category_risk",
        ] = invalid_score

        with pytest.raises(
            ValueError,
            match="between 0 and 1",
        ):

            validate_merchant_features(
                sample_transactions,
                corrupted,
            )

    corrupted = features.copy()

    corrupted.loc[
        corrupted["transaction_id"] == "C1T6",
        "merchant_category_risk",
    ] = np.inf

    with pytest.raises(
        ValueError,
        match="Infinite",
    ):

        validate_merchant_features(
            sample_transactions,
            corrupted,
        )
