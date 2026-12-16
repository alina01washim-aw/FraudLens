
"""
FraudLens - Synthetic Transaction Data Generator.

Generates reproducible customer-specific banking transactions
with controlled anomaly scenarios for development and testing.

Synthetic labels do not represent verified real-world fraud.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. GENERATOR CONFIGURATION
# ============================================================

RANDOM_SEED = 42
N_TRANSACTIONS = 10_000
N_CUSTOMERS = 200
N_MERCHANTS = 100
N_DAYS = 90
ANOMALY_RATE = 0.02

START_DATE = pd.Timestamp(
    "2026-01-01",
    tz="Asia/Kolkata"
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic"

CITIES = {
    "Kolkata": (22.57, 88.36),
    "Mumbai": (19.08, 72.88),
    "Delhi": (28.61, 77.21),
    "Bengaluru": (12.97, 77.59),
    "Chennai": (13.08, 80.27),
}

MERCHANT_CATEGORIES = [
    "grocery",
    "restaurant",
    "electronics",
    "fuel",
    "healthcare",
    "entertainment",
    "shopping",
    "travel",
]


# ============================================================
# 2. CUSTOMER PROFILE GENERATION
# ============================================================

def generate_customers(rng):
    """Generate consistent customer behavioural profiles."""

    customers = []

    for i in range(N_CUSTOMERS):

        city = str(rng.choice(list(CITIES)))
        latitude, longitude = CITIES[city]

        customer = {
            "customer_id": f"CUST{i + 1:04d}",
            "city": city,
            "latitude": latitude + rng.normal(0, 0.025),
            "longitude": longitude + rng.normal(0, 0.025),
            "typical_amount": float(
                rng.uniform(300, 5000)
            ),
            "typical_hour": int(rng.integers(9, 21)),
            "start_day": (
                int(rng.integers(70, 85))
                if i >= int(N_CUSTOMERS * 0.9)
                else 0
            ),
        }

        customers.append(customer)

    return customers


# ============================================================
# 3. MERCHANT PROFILE GENERATION
# ============================================================

def generate_merchants(rng):
    """Generate merchants with stable categories and locations."""

    merchants = []
    city_names = list(CITIES)

    for i in range(N_MERCHANTS):

        city = city_names[i % len(city_names)]
        latitude, longitude = CITIES[city]

        merchant = {
            "merchant_id": f"MERCH{i + 1:04d}",
            "merchant_category": str(
                rng.choice(MERCHANT_CATEGORIES)
            ),
            "city": city,
            "latitude": latitude + rng.normal(0, 0.04),
            "longitude": longitude + rng.normal(0, 0.04),
        }

        merchants.append(merchant)

    return merchants


# ============================================================
# 4. NORMAL TRANSACTION GENERATION
# ============================================================

def generate_normal_transactions(customers, merchants, rng):
    """Generate baseline transactions using customer profiles."""

    transactions = []

    merchants_by_city = {
        city: [
            merchant
            for merchant in merchants
            if merchant["city"] == city
        ]
        for city in CITIES
    }

    for i in range(N_TRANSACTIONS):

        customer = customers[
            int(rng.integers(len(customers)))
        ]

        local_merchants = merchants_by_city[
            customer["city"]
        ]

        merchant = local_merchants[
            int(rng.integers(len(local_merchants)))
        ]

        day = int(
            rng.integers(customer["start_day"], N_DAYS)
        )

        hour = int(
            np.clip(
                customer["typical_hour"]
                + rng.integers(-2, 3),
                0,
                23,
            )
        )

        timestamp = START_DATE + pd.Timedelta(
            days=day,
            hours=hour,
            minutes=int(rng.integers(0, 60)),
            seconds=int(rng.integers(0, 60)),
        )

        amount = round(
            float(
                rng.lognormal(
                    mean=np.log(customer["typical_amount"]),
                    sigma=0.35,
                )
            ),
            2,
        )

        transaction = {
            "transaction_id": f"TXN{i + 1:06d}",
            "customer_id": customer["customer_id"],
            "transaction_timestamp": timestamp,
            "amount": amount,
            "merchant_id": merchant["merchant_id"],
            "merchant_category": merchant["merchant_category"],
            "customer_latitude": customer["latitude"],
            "customer_longitude": customer["longitude"],
            "merchant_latitude": merchant["latitude"],
            "merchant_longitude": merchant["longitude"],
            "city": merchant["city"],
            "transaction_type": "purchase",
            "currency": "INR",
            "is_fraud": 0,
        }

        transactions.append(transaction)

    return transactions


# ============================================================
# 5. CONTROLLED ANOMALY INJECTION
# ============================================================

def inject_anomalies(transactions, customers, merchants, rng):
    """Inject known anomaly scenarios into distinct transactions."""

    anomaly_count = int(N_TRANSACTIONS * ANOMALY_RATE)

    if anomaly_count < 20 or anomaly_count % 20 != 0:
        raise ValueError(
            "Anomaly count must be a positive multiple of 20."
        )

    selected = rng.choice(
        len(transactions),
        size=anomaly_count,
        replace=False,
    )

    groups = np.split(selected, 4)

    customer_lookup = {
        customer["customer_id"]: customer
        for customer in customers
    }

    scenarios = []

    def mark_anomaly(transaction, scenario):
        transaction["is_fraud"] = 1

        scenarios.append({
            "transaction_id": transaction["transaction_id"],
            "synthetic_scenario": scenario,
        })

    # 5.1 Amount anomalies

    for index in groups[0]:

        transaction = transactions[int(index)]

        customer = customer_lookup[
            transaction["customer_id"]
        ]

        transaction["amount"] = round(
            customer["typical_amount"]
            * float(rng.uniform(15, 30)),
            2,
        )

        mark_anomaly(transaction, "amount_anomaly")

    # 5.2 Velocity anomalies
    # Five transactions from the same customer within 80 seconds.

    for start in range(0, len(groups[1]), 5):

        burst_indices = groups[1][start:start + 5]

        anchor = transactions[int(burst_indices[0])].copy()

        burst_start = anchor[
            "transaction_timestamp"
        ].replace(
            hour=12,
            minute=0,
            second=0,
        )

        for position, index in enumerate(burst_indices):

            transaction = transactions[int(index)]

            transaction_id = transaction["transaction_id"]

            transaction.update(anchor)

            transaction["transaction_id"] = transaction_id

            transaction["transaction_timestamp"] = (
                burst_start
                + pd.Timedelta(seconds=position * 20)
            )

            transaction["amount"] = round(
                anchor["amount"]
                * float(rng.uniform(0.8, 1.2)),
                2,
            )

            mark_anomaly(transaction, "velocity_anomaly")

    # 5.3 Time anomalies

    for index in groups[2]:

        transaction = transactions[int(index)]

        transaction["transaction_timestamp"] = (
            transaction["transaction_timestamp"].replace(
                hour=int(rng.integers(1, 5))
            )
        )

        mark_anomaly(transaction, "time_anomaly")

    # 5.4 Geographical anomalies

    for index in groups[3]:

        transaction = transactions[int(index)]

        customer = customer_lookup[
            transaction["customer_id"]
        ]

        distant_merchants = [
            merchant
            for merchant in merchants
            if merchant["city"] != customer["city"]
        ]

        merchant = distant_merchants[
            int(rng.integers(len(distant_merchants)))
        ]

        transaction.update({
            "merchant_id": merchant["merchant_id"],
            "merchant_category": merchant["merchant_category"],
            "merchant_latitude": merchant["latitude"],
            "merchant_longitude": merchant["longitude"],
            "city": merchant["city"],
        })

        mark_anomaly(transaction, "geographical_anomaly")

    return transactions, scenarios


# ============================================================
# 6. BASIC DATA VALIDATION
# ============================================================

def validate_dataset(df):
    """Validate essential synthetic dataset constraints."""

    mandatory_columns = [
        "transaction_id",
        "customer_id",
        "transaction_timestamp",
        "amount",
    ]

    assert len(df) == N_TRANSACTIONS

    assert not df[mandatory_columns].isna().any().any()

    assert df["transaction_id"].is_unique

    assert np.isfinite(df["amount"]).all()

    assert (df["amount"] > 0).all()

    assert df["customer_latitude"].between(-90, 90).all()

    assert df["customer_longitude"].between(-180, 180).all()

    assert df["merchant_latitude"].between(-90, 90).all()

    assert df["merchant_longitude"].between(-180, 180).all()

    assert df["is_fraud"].isin([0, 1]).all()

    assert df["is_fraud"].sum() == int(
        N_TRANSACTIONS * ANOMALY_RATE
    )

    assert df[
        "transaction_timestamp"
    ].is_monotonic_increasing

    print("Dataset validation passed.")


# ============================================================
# 7. MAIN DATA GENERATION PIPELINE
# ============================================================

def main():
    """Execute the complete synthetic data generation pipeline."""

    rng = np.random.default_rng(RANDOM_SEED)

    print("Starting FraudLens synthetic data generator...")

    customers = generate_customers(rng)

    merchants = generate_merchants(rng)

    transactions = generate_normal_transactions(
        customers,
        merchants,
        rng,
    )

    transactions, scenarios = inject_anomalies(
        transactions,
        customers,
        merchants,
        rng,
    )

    df = pd.DataFrame(transactions)

    df = df.sort_values(
        ["transaction_timestamp", "transaction_id"]
    ).reset_index(drop=True)

    validate_dataset(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transaction_path = (
        OUTPUT_DIR / "synthetic_transactions.csv"
    )

    scenario_path = (
        OUTPUT_DIR / "synthetic_scenarios.csv"
    )

    df.to_csv(transaction_path, index=False)

    scenario_df = pd.DataFrame(scenarios)

    scenario_df.to_csv(scenario_path, index=False)

    print("\nSynthetic dataset generated successfully!")

    print("-" * 50)

    print(f"Total transactions: {len(df):,}")

    print(
        f"Unique customers: "
        f"{df['customer_id'].nunique()}"
    )

    print(
        f"Unique merchants: "
        f"{df['merchant_id'].nunique()}"
    )

    print(
        f"Baseline transactions: "
        f"{(df['is_fraud'] == 0).sum():,}"
    )

    print(
        f"Injected anomalies: "
        f"{df['is_fraud'].sum():,}"
    )

    print(
        f"Anomaly rate: "
        f"{df['is_fraud'].mean():.2%}"
    )

    print("\nAnomaly scenario distribution:")

    print(
        scenario_df["synthetic_scenario"].value_counts()
    )

    print(f"\nTransaction dataset: {transaction_path}")

    print(f"Scenario metadata: {scenario_path}")

    print("-" * 50)


if __name__ == "__main__":
    main()
