
# FraudLens — Machine Learning Data Contract

## 1. Document Information

- Project: FraudLens
- Version: 0.1.0
- Status: Provisional — Pending Dataset Finalization
- Owner: Member 2 — Machine Learning & Feature Engineering
- Stakeholders: Data Engineering and Risk Intelligence
- Python Version: 3.12
- Database: MySQL

## 2. Purpose

This document defines the expected input schema, engineered
features, model output schema, validation requirements, and
integration standards for the FraudLens machine learning engine.

The objective is to enable independent module development,
reproducibility, and reliable integration across team members.

## 3. Input Data Contract

| Column | Data Type | Requirement |
|---|---|---|
| transaction_id | String | Mandatory |
| customer_id | String | Mandatory |
| transaction_timestamp | Datetime | Mandatory |
| amount | Decimal | Mandatory |
| merchant_id | String | Preferred |
| merchant_category | String | Preferred |
| customer_latitude | Float | Preferred |
| customer_longitude | Float | Preferred |
| merchant_latitude | Float | Preferred |
| merchant_longitude | Float | Preferred |
| city | String | Optional |
| transaction_type | String | Optional |
| currency | String | Conditional |
| is_fraud | Integer (0/1) | Labelled evaluation |

A single currency will be assumed only after confirmation
from the selected dataset.

Missing preferred or optional columns must not be fabricated.

## 4. Input Validation Rules

- Transaction IDs must be unique and non-null.
- Customer IDs must be non-null.
- Transaction timestamps must be valid and non-null.
- Timestamp timezone assumptions must be documented.
- Transaction amounts must be finite and non-null.
- Refunds and reversals require explicit handling.
- Latitude must be between -90 and 90 degrees.
- Longitude must be between -180 and 180 degrees.
- Fraud labels must contain 0, 1, or null when unavailable.
- Invalid mandatory records must be quarantined and logged.
- Duplicate transactions must not be processed twice.
- Data must be processed chronologically.

## 5. Customer Behavioural Profiling

Customer profiles will be constructed using historical
transactions available before the current transaction.

Proposed profile attributes:

- Historical transaction count
- Historical average transaction amount
- Historical transaction amount standard deviation
- Historical transaction frequency
- Typical transaction hours
- Frequently visited merchant categories
- Historical geographical behaviour

Customers with insufficient history must be identified
through a cold-start indicator.

## 6. Engineered Feature Contract

| Feature | Description |
|---|---|
| customer_txn_count | Number of prior transactions |
| customer_avg_amount | Mean historical transaction amount |
| customer_std_amount | Historical amount standard deviation |
| amount_zscore | Standardized deviation from historical amount |
| amount_ratio | Current amount relative to historical mean |
| txn_count_1h | Prior transactions within one hour |
| txn_count_24h | Prior transactions within 24 hours |
| txn_amount_24h | Prior transaction amount within 24 hours |
| time_since_last_txn_sec | Seconds since the previous transaction |
| transaction_hour | Hour in the documented timezone |
| is_unusual_hour | Deviation from historical time behaviour |
| distance_from_home_km | Customer home-to-merchant distance |
| merchant_category_risk | Historical category risk indicator |
| is_new_merchant | Previously unseen merchant for the customer |
| is_cold_start | Insufficient customer transaction history |

Feature names and availability remain provisional until
the final dataset has been reviewed.

Location-based features require meaningful customer
and merchant location information.

## 7. Missing Data and Cold-Start Policy

- Missing mandatory fields must trigger validation failure.
- Missing optional fields must not automatically become zero.
- Undefined statistical features must be handled explicitly.
- Zero denominators must not produce infinite values.
- Cold-start customers must receive documented fallback
  values or unavailable-feature indicators.
- Imputation parameters must be learned from training data.
- Unavailable features must not generate false evidence.
- Features unavailable across the dataset may be disabled
  through configuration.

## 8. Data Leakage Prevention

The following rules are mandatory:

1. Historical features must use past transactions only.
2. The current transaction must not enter its own baseline.
3. Future transactions must never influence earlier features.
4. Equal-timestamp transactions must not influence one another
   unless a reliable event sequence is available.
5. Training, validation, and testing must be chronological.
6. Preprocessing parameters must be fitted on training data.
7. The fraud label must never be used as an inference feature.
8. Label-dependent historical features require labels known
   at the relevant point in time.
9. Test data must not influence model fitting or tuning.
10. Model training and inference must remain separate.

## 9. Anomaly Detection Strategy

The proposed detection methods are:

### 9.1 Statistical Detection

- Transaction amount deviations
- Transaction velocity anomalies
- Unusual transaction time
- Geographical deviations

### 9.2 Isolation Forest

- Library: scikit-learn
- Learning type: Unsupervised
- Native normal prediction: 1
- Native anomaly prediction: -1

### 9.3 Histogram-Based Outlier Score (HBOS)

- Library: PyOD
- Learning type: Unsupervised
- Native normal prediction: 0
- Native anomaly prediction: 1

### 9.4 Optional Supervised Baseline

Logistic Regression may be evaluated if the selected
dataset provides suitable fraud labels.

The hybrid approach must be evaluated empirically rather
than assumed to outperform individual models.

## 10. ML Output Data Contract

| Column | Data Type | Description |
|---|---|---|
| transaction_id | String | Transaction identifier |
| run_id | String | Pipeline execution identifier |
| feature_version | String | Feature configuration version |
| model_version | String | Model artifact version |
| statistical_score | Float | Statistical anomaly score |
| isolation_forest_score | Float | Isolation Forest anomaly score |
| isolation_forest_flag | Integer | Standardized anomaly flag |
| hbos_score | Float | HBOS anomaly score |
| hbos_flag | Integer | Standardized anomaly flag |
| is_cold_start | Boolean | Insufficient customer history |
| evidence_codes | List[String] | Supporting anomaly indicators |
| scoring_status | String | Scoring execution status |
| scored_at | Datetime | Scoring timestamp |

All standardized model flags must follow:

- 0 = Normal observation
- 1 = Anomalous observation

All exported anomaly scores must follow a consistent
direction: higher score indicates greater abnormality.

Raw scores from different algorithms are not directly
comparable without an explicit normalization method.

Unavailable scores must remain null rather than zero.

The final normalized risk score (0–100), risk classification,
alert prioritization, and publication are coordinated with
Member 3.

A risk score is not a calibrated fraud probability.

An anomaly is not confirmed fraud.

## 11. Supporting Evidence Codes

Proposed evidence codes:

- HIGH_AMOUNT_DEVIATION
- HIGH_TRANSACTION_VELOCITY
- UNUSUAL_TRANSACTION_HOUR
- LARGE_GEOGRAPHICAL_DISTANCE
- HIGH_RISK_MERCHANT_CATEGORY
- NEW_MERCHANT
- INSUFFICIENT_CUSTOMER_HISTORY

Evidence codes must correspond to observable feature
conditions and must not be represented as verified causal
explanations of model predictions.

## 12. Model Evaluation Requirements

The evaluation framework will include:

- Chronological train-validation-test splitting
- Confusion matrix
- Precision
- Recall
- F1-score
- PR-AUC
- ROC-AUC
- Precision@K
- Recall@K
- False positive rate

K represents the available investigator review capacity.

Threshold selection must use validation data rather
than the final test dataset.

Label-dependent metrics will only be calculated when
valid ground-truth labels are available.

## 13. Reproducibility Requirements

- Fixed random seeds where supported
- Version-controlled source code
- Pinned Python dependencies
- Versioned model configurations
- Dataset version tracking
- Versioned feature definitions
- Documented training periods
- Joblib-based model persistence
- Automated unit and integration tests

## 14. Synthetic Data Development Policy

Synthetic transactions may be used for:

- Feature engineering development
- Boundary-condition testing
- Model functionality testing
- Integration testing
- Missing-value and cold-start testing

Synthetic test results must not be presented as evidence
of real-world fraud detection performance.

Final performance claims must be based on evaluation
using the selected dataset, with its provenance disclosed.

## 15. Integration Responsibilities

### Member 1 — Data Engineering

- Provide validated transaction records.
- Document source columns and data transformations.
- Maintain transaction identifiers and chronological integrity.
- Coordinate database interfaces and schema mapping.

### Member 2 — Machine Learning

- Generate customer behavioural profiles.
- Calculate point-in-time-correct features.
- Develop and evaluate anomaly detection methods.
- Produce standardized scores and supporting evidence.
- Maintain ML artifacts and automated tests.

### Member 3 — Risk Intelligence

- Coordinate anomaly score integration.
- Normalize and combine eligible scores.
- Generate risk classifications and alerts.
- Implement capacity-aware investigation prioritization.
- Coordinate safe pipeline execution and publication.

Final detector ownership and integration interfaces must
be agreed between Members 2 and 3.

## 16. Contract Finalization

This contract is provisional.

It must be reviewed and updated after:

1. Dataset selection
2. Source schema inspection
3. Exploratory data analysis
4. Feature availability assessment
5. Team integration review

Schema changes must be documented and communicated
to all affected team members before implementation.

## 17. Acceptance Criteria

- Input and output schemas are agreed by stakeholders.
- Mandatory input fields pass validation.
- Historical features contain no future-data leakage.
- Model scores and flags follow consistent conventions.
- Missing values and cold-start cases are handled safely.
- Model functionality and unit tests pass.
- Evaluation is reproducible.
- ML outputs are compatible with the risk intelligence engine.
