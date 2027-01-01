# PaySim data dictionary

The input is the [Kaggle PaySim CSV](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset). One row is one simulated payment event, not one customer. [The generator](../module5/generate_synthetic.py) preserves the 11 original columns and adds 12 columns. The resulting `working/data_synthetic.csv.gz` has **6,362,620 rows and 23 columns**, ordered by `step` with ties kept in input order. Types below are logical types; CSV readers must preserve category labels such as `0` as strings.

## Original 11 columns

| Column | Type | Unit / valid values | Meaning and use |
|---|---|---|---|
| `step` | int32 | simulated hour, 1–743 | Time split, time of day and recipient history. Not an absolute timestamp. |
| `type` | category | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` | Transaction channel. DEBIT is the one-hot reference. |
| `amount` | float64 | PaySim currency units (CU), ≥ 0 | Payment value. Keep the 16 zero-amount frauds; use uncapped amounts for costs. |
| `nameOrig` | string | `C` followed by digits | Sender ID. Groups synthetic sender effects, not a predictor. |
| `oldbalanceOrg` | float64 | CU, ≥ 0 | Sender balance before the transaction. Diagnostic only. |
| `newbalanceOrig` | float64 | CU, ≥ 0 | Sender balance after the transaction. Diagnostic only. |
| `nameDest` | string | `C` or `M` followed by digits | Recipient ID. Groups recipient effects and earlier activity; the ID is not a predictor. |
| `oldbalanceDest` | float64 | CU, ≥ 0 | Recipient balance before payment. A merchant zero need not mean an empty account. Diagnostic only. |
| `newbalanceDest` | float64 | CU, ≥ 0 | Recipient balance after payment. Diagnostic only. |
| `isFraud` | int8 | 0 legitimate, 1 fraud | Simulator target; used in context generation, training and evaluation, never sent to the scoring API. |
| `isFlaggedFraud` | int8 | 0 not flagged, 1 flagged | Simulator rule flag, not a fraud label. Removed during cleaning. |

## Context generation: 5 sampled categories, 5 audit probabilities, 2 derived fields

The categories are **simulated, not observed at checkout**. For each field, the generator samples a category from softmax probabilities. Its logit is `log(base) + isFraud × fraud_weight + 0.25 × (1 − consistent) × inconsistency_weight + entity_effect`. Each entity has a separate normal effect per category (mean 0, standard deviation 0.5). The default seed is 42. See [SPEC](../module5/generate_synthetic.py) for the exact coefficients and draw order, [design notes](synthetic_data.md) for assumptions and `working/data_synthetic_meta.json` for the run settings.

| Column | Type | Unit / valid values | Generation logic or business assumption |
|---|---|---|---|
| `consistent` | int8 | 0 or 1 | 1 if `abs(oldbalanceOrg − newbalanceOrig)` is close to `amount` (NumPy `isclose`, rtol 1e-5, atol 1e-8). Uses settlement information; never a model input. |
| `account_age` | category | tenure band in days/years: `<30d`, `30-180d`, `180-365d`, `>1y` | Sender effect. New accounts receive more weight among frauds. Bands are labels, not measurements. |
| `account_age_p` | float32 | probability, [0, 1] | Probability assigned to the sampled tenure band, rounded to four decimal places. |
| `device_status` | category | `known`, `new`, `suspicious` | Sender effect. A new or suspicious device is more likely during account takeover. |
| `device_status_p` | float32 | probability, [0, 1] | Probability of the sampled device status, rounded to four decimal places. |
| `failed_attempts` | category | attempt count band: `0`, `1`, `2-3`, `4+` | Sender effect. More failed attempts are more likely for fraud. Sampled per event, not a measured 24-hour count. |
| `failed_attempts_p` | float32 | probability, [0, 1] | Probability of the sampled attempt band, rounded to four decimal places. |
| `addr_mismatch` | category | `match`, `mismatch` | Recipient effect. Shipping and billing addresses disagree more often on simulated frauds. |
| `addr_mismatch_p` | float32 | probability, [0, 1] | Probability of the sampled match status, rounded to four decimal places. |
| `ip_billing_dist` | category | relative location: `same_city`, `same_country`, `foreign_near`, `foreign_far` | Recipient effect. Greater IP-to-billing separation receives more weight among frauds; no coordinates or distances in km are generated. |
| `ip_billing_dist_p` | float32 | probability, [0, 1] | Probability of the sampled location category, rounded to four decimal places. |
| `hour_of_day` | int8 | hour, 0–23 | `(step − 1) % 24`; step 1 is midnight. Derived from PaySim, not sampled. |

**Interpretation:** `*_p` is not a predicted fraud probability. Dropping these fields and balance columns does not remove the information that `isFraud` and post-payment balances put into the five categories. Compare against the nine-feature PaySim-only model; the difference is not evidence of real-world lift.

## Cleaning and model inputs

Module 3 drops `isFlaggedFraud` and all five `*_p` columns, retaining 17 fields in `working/cleaning/data_cleaned_v2_pre_fe.parquet`. It keeps balances and `consistent` for diagnostics only. [Feature preparation](../module5/prepare_modelling_data.py) exports `step`, `amount`, `type`, `isFraud` and the 15 predictors below. The exact column order, category codes and fitted constants are in [metadata.json](../data_ready/metadata.json).

| Predictors | Type / range | Definition |
|---|---|---|
| `log_amount`, `amount_to_type_median` | float32, ≥ 0 | `log1p(amount)` and amount divided by the training median for its type. |
| `is_amount_outlier` | int8, 0/1 | Above the training type's Q3 + 3 × IQR; no rows removed. |
| `hour_of_day` | int8, 0–23 | Derived as above. |
| `type_CASH_IN`, `type_CASH_OUT`, `type_PAYMENT`, `type_TRANSFER` | int8, 0/1 | One indicator per non-reference type. |
| `dest_prior_tx_count` | int32, ≥ 0 events | Number of events for the same `nameDest` at **strictly earlier** steps. Same-step events do not count. |
| `account_age_ord` | int8, 0–3 | `>1y`, `180-365d`, `30-180d`, `<30d`, in order from 0. |
| `device_status_ord`, `failed_attempts_ord`, `addr_mismatch_ord`, `ip_billing_dist_ord` | int8, 0–2, 0–3, 0–1, 0–3 respectively | Zero-based codes in each field's listed order above. |
| `n_risk_flags` | int8, 0–5 flags | Count of age code ≥ 3, device ≥ 1, attempts ≥ 2, mismatch ≥ 1 and distance ≥ 2. |

Only steps 1–504 determine training medians and fences. Steps 505–624 are validation; 625–743 are test. Only the training set is resampled.
