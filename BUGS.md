# Bugs fixed in ml_utils.py

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | encode_labels | "Yes" and " no " raise KeyError | looked up the raw value; LABELS only has lowercase keys | `v.strip().lower()` before the lookup | My test with "Yes" and " no " failed and pytest showed KeyError: 'Yes' |
| 2 | split_and_scale | test rows influence the scaling (leakage), no error | scaler fitted on all of X before the split | split first, then `fit(X_train)` | No error appeared, but my test showed the training mean was 0.0318 instead of 0 |
| 3 | apply_threshold | probability equal to threshold gives 0 | used `>` | changed to `>=` | The starter test failed with assert [0] == [1] for a probability of 0.5 |
| 4 | confusion_counts | FP and FN counts swapped | actual 1 / predicted 0 was counted as fp | actual 1 / predicted 0 is fn, else fp | My test expected (3, 1, 2, 2) but the fp and fn numbers came back swapped |
| 5 | precision_recall | ZeroDivisionError when nothing is predicted 1 | divided without checking the bottom | return 0.0 when the bottom is 0 | My test with all predictions 0 crashed with ZeroDivisionError at line 45 |
| 6 | f1 | f1(1.0, 0.5) gives 0.75 instead of 0.667 | used the normal average (P + R) / 2 | `2 * P * R / (P + R)` | My test expected 0.667 and failed; I saw the code used (P + R) / 2, which is the normal average |