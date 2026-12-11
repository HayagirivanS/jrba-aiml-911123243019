# Malligai Fibernet – Churn model and ticket classifier (JRBA AI/ML)

Trainee AI/ML Developer project for Malligai Fibernet (fictional): cleans customer data,
builds and checks a churn model, sorts WhatsApp support tickets with NLP, and fixes a
buggy ML helper module with automated tests.

## How to run

    python -m venv .venv
    .venv\Scripts\activate        (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt

Run every command from the top folder of the repository.

| Command | What it does | Output |
|---|---|---|
| `python prep.py [path]` | Loads and cleans `data/customers.csv` (8 rules), prints row counts and churn rate | `out/customers_clean.csv`, `out/eda.png` |
| `python train.py` | Trains baseline, logistic, logistic_balanced and tree; 5-fold CV; leakage run; fairness report by area_type | `out/metrics.json` |
| `python tickets.py "<ticket text>"` | Sorts one support ticket with TF-IDF + Naive Bayes (unsure → `needs_human`) | printed category and probability |

