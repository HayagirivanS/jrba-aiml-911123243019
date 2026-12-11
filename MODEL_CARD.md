# Model Card – MFN Churn Model (logistic_balanced)

## 1. What the model does
This model predicts which Malligai Fibernet customers are likely to leave next month.
The support team can use the list to call these customers with an offer before they go.

## 2. Data
The model uses 600 customers after cleaning (621 raw rows), and 26.3% of them left.
The data was split into 450 training rows and 150 test rows (40 churners in the test set).
It uses 8 features: tenure, monthly fee, average speed, outages, support calls, late payments,
plan and payment mode. customer_id, area and area_type are not used, because offers must not
depend on where a customer lives. final_bill_raised is not used, because it is only created
after a customer leaves, so it would leak the answer.

## 3. Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 |
| logistic_balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| tree | 0.747 | 0.571 | 0.200 | 0.296 |
| leakage run (not for use) | 0.993 | 1.000 | 0.975 | 0.987 |

5-fold CV F1 of logistic_balanced on the training rows: 0.527 ± 0.055.

I chose logistic_balanced. It finds 24 of the 40 customers who leave, while logistic finds
only 15. A missed customer costs about ₹8,388 a year, but an extra call costs only ₹50, so
finding more leavers matters more than a high accuracy.

## 4. Fairness check
Rural and urban customers leave at almost the same rate (26.5% and 26.8% in the test set),
but the model finds only half of the rural leavers (recall 0.500) compared with 0.682 for urban.
A possible reason: rural customers have slower speed and more outages even when they stay,
so these warning signs do not separate rural leavers well. The rural test group is also small
(68 customers). MFN should check recall by area every month, collect more rural data, and
review rural customers by hand until the gap is smaller.

## 5. Limitations and safe use
The data is small (600 customers) and comes from one time period, so results may change.
The model should only be used to decide who gets a friendly retention call.
It must not be used to raise prices, refuse service, or treat customers differently
because of where they live.