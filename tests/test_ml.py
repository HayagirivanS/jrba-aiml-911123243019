import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----


def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_unknown_raises_keyerror():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_fits_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    X_train, X_test, y_train, y_test, scaler = ml_utils.split_and_scale(X, y)
    assert len(X_train) == 30 and len(X_test) == 10 and sum(y_test) == 3
    assert abs(X_train.mean(axis=0)).max() < 1e-6      

def test_confusion_counts_fp_and_fn():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


def test_precision_recall_values():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)

def test_precision_recall_no_zero_division():
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)

def test_f1_is_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0   

def test_apply_threshold_custom_threshold():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


# prep.py

def test_clean_customers_does_not_change_input():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_clean_customers_types_and_values(customers):
    assert customers["churned"].sum() == 158
    assert set(customers["plan"]) == {"Basic", "Plus", "Pro"}
    assert customers["monthly_fee"].dtype.kind == "i"
    assert customers["tenure_months"].min() >= 1
    assert customers["avg_speed_mbps"].isna().sum() == 31
    assert list(customers.index) == list(range(600))


def test_clean_customers_small_messy_file(tmp_path):
    csv = tmp_path / "mini.csv"
    csv.write_text(
        "customer_id,area,area_type,plan,monthly_fee,tenure_months,avg_speed_mbps,"
        "outages_last_3m,support_calls_last_3m,late_payments_last_6m,payment_mode,"
        "final_bill_raised,churned\n"
        "MFN1, Melur ,rural, PLUS ,\"Rs 1,099\",5,,1,2,0,UPI,No,YES\n"
        "MFN1,Melur,Rural,Plus,699,5,60,1,2,0,UPI,No,No\n"
        "MFN2,Melur,Rural,Basic,499,0,60,1,2,0,UPI,No,No\n"
        "MFN3,Melur,Rural,Basic,499,7,60,1,2,0,UPI,No,\n"
    )
    clean = prep.clean_customers(prep.load_raw(csv))
    assert len(clean) == 1
    row = clean.loc[0]
    assert (row["area"], row["area_type"], row["plan"]) == ("Melur", "Rural", "Plus")
    assert row["monthly_fee"] == 1099 and row["churned"] == 1
    assert pd.isna(row["avg_speed_mbps"])


def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_prep_main_prints_and_writes_files(tmp_path, capsys, monkeypatch):
    data = pd.read_csv("data/customers.csv", dtype=str, keep_default_na=False)
    src = tmp_path / "customers.csv"
    data.to_csv(src, index=False)
    monkeypatch.chdir(tmp_path)
    assert prep.main([str(src)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["Raw rows: 621", "Clean rows: 600",
                   "Churn rate: 26.3%", "Missing avg_speed_mbps: 31"]
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


# train.py

def test_features_have_no_leakage_or_location():
    for col in ["customer_id", "area", "area_type", "final_bill_raised"]:
        assert col not in train.FEATURES


def test_split_sizes(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert len(X_train) == 450 and len(X_test) == 150 and y_test.sum() == 40


def test_logistic_balanced_results(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.LogisticRegression(max_iter=1000, class_weight="balanced")
    m = train.evaluate(train.build_pipeline(model).fit(X_train, y_train), X_test, y_test)
    assert m["confusion"] == [[78, 32], [16, 24]]
    assert m["recall"] == 0.6


def test_group_report_small_case():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert list(report.index) == ["A", "B"]
    assert report.loc["A"].tolist() == [2, 0.0, 50.0, 0.0]
    assert report.loc["B"].tolist() == [3, 100.0, 66.7, 0.667]


# tickets.py

@pytest.fixture(scope="module")
def ticket_model():
    return tickets.train_and_evaluate(pd.read_csv("data/tickets.csv"))


def test_clean_text_punctuation_and_numbers():
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"


def test_ticket_metrics(ticket_model):
    model, metrics, X_test, y_test = ticket_model
    assert len(X_test) == 60
    assert metrics == {"accuracy": 0.967, "macro_f1": 0.963}


def test_top_words(ticket_model):
    model = ticket_model[0]
    assert tickets.top_words(model, "no_connection", 3) == ["internet", "no", "no internet"]


def test_predict_ticket_and_needs_human(ticket_model):
    model = ticket_model[0]
    category, p = tickets.predict_ticket(model, "bill amount double this month")
    assert category == "billing" and isinstance(category, str)
    assert tickets.predict_ticket(model, "hello")[0] == "needs_human"


def test_tickets_main_without_text_shows_usage(capsys):
    assert tickets.main([]) == 1
    captured = capsys.readouterr()
    assert 'Usage: python tickets.py "<ticket text>"' in captured.err
    assert captured.out == ""    

