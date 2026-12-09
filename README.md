# BankCX ML: customer-service ML for a retail bank (case study)

[![CI](https://github.com/Muskaanmahadik10/bank-cx-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Muskaanmahadik10/bank-cx-ml/actions/workflows/ci.yml)

A portfolio project set up like a small client engagement: a retail bank wants to (1) send incoming customer
messages to the right service team automatically, with a person handling the uncertain ones, and (2) find
customers who are likely to leave and decide whom to call within a fixed retention budget.

It is built on two **public datasets**. There is no real bank or client behind it, and all money figures
come from placeholder assumptions in `configs/retention_campaign.toml`. Every number in the results section
below is written by `python -m bankcx report` from the metrics the training code produces.

**Deliverables:** batch scoring CLI, FastAPI service (`/route`, `/churn-score`), Streamlit dashboard for a
business user, [model card](MODEL_CARD.md), [one-page client report](CLIENT_REPORT.md), Docker image,
tests and CI.

## Results

<!-- RESULTS:START -->
### 1. Query routing (Banking77 official test split, 3,080 queries, 77 intents)

| Model | Macro-F1 | Accuracy | Accuracy at 7-queue level | Hand-off threshold | Routed automatically | Accuracy of automatic routes |
|---|---|---|---|---|---|---|
| TF-IDF + LinearSVC | 0.912 | 0.911 | 0.969 | 0.495 | 91.5 % | 95.2 % |

The hand-off threshold is the lowest confidence at which the automatically routed queries reach 95 % accuracy, chosen on training data only (out-of-fold for TF-IDF) and then applied to the test split. Queries below it go to a human. For TF-IDF, the queries it hands off would have been right only 47 % of the time.

Most frequent confusions (TF-IDF, test split):

| True intent | Predicted as | Count | Share of that intent |
|---|---|---|---|
| verify_my_identity | why_verify_identity | 5 | 12 % |
| card_acceptance | card_not_working | 4 | 10 % |
| why_verify_identity | unable_to_verify_identity | 4 | 10 % |
| pending_transfer | failed_transfer | 4 | 10 % |
| top_up_failed | top_up_reverted | 4 | 10 % |
| card_arrival | card_delivery_estimate | 3 | 8 % |

Figures: `reports/figures/routing_coverage_accuracy.png`, `reports/figures/routing_queue_confusion.png`.

### 2. Churn prediction (10,000 customers, churn rate 20.4 %; 8,000 for 5-fold CV, 2,000 hold-out)

| Model / calibration | CV ROC-AUC | CV PR-AUC | CV Brier | CV ECE | Hold-out ROC-AUC | Hold-out PR-AUC | Hold-out Brier |
|---|---|---|---|---|---|---|---|
| logreg / no calibration | 0.846 ± 0.011 | 0.669 ± 0.016 | 0.1084 | 0.0185 | 0.847 | 0.682 | 0.1066 |
| logreg / Platt (sigmoid) | 0.846 ± 0.011 | 0.667 ± 0.016 | 0.1087 | 0.0222 | 0.847 | 0.682 | 0.1066 |
| logreg / isotonic | 0.844 ± 0.010 | 0.636 ± 0.016 | 0.1099 | 0.0267 | 0.845 | 0.657 | 0.1054 |
| lightgbm / no calibration **(shipped)** | 0.863 ± 0.009 | 0.700 ± 0.023 | 0.1023 | 0.0194 | 0.863 | 0.714 | 0.1002 |
| lightgbm / Platt (sigmoid) | 0.860 ± 0.009 | 0.697 ± 0.021 | 0.1032 | 0.0183 | 0.858 | 0.706 | 0.1022 |
| lightgbm / isotonic | 0.859 ± 0.010 | 0.667 ± 0.018 | 0.1040 | 0.0228 | 0.857 | 0.677 | 0.1022 |

Selection rule: model family by CV PR-AUC, then calibration method by CV Brier score. Gender is not a model input. On the hold-out set, the 10 % of customers with the highest score contain 42 % of all leavers (lift 4.2x); the top 20 % contain 63 %.

Largest drivers by mean |SHAP| (hold-out): NumOfProducts (0.78), Age (0.78), IsActiveMember (0.37), Balance (0.24), Geography (0.22).

### 3. Retention campaign on the hold-out set (budget EUR 20,000, placeholder assumptions)

Assumptions (all editable in `configs/retention_campaign.toml`): contact EUR 15, offer EUR 100 accepted by 60 %, save rate 20 %, customer value over 2 years = EUR 50 + 0.5 % of balance + EUR 15 per product, per year.

| Who gets contacted | Contacted | Leavers reached | Cost | Net benefit | ROI |
|---|---|---|---|---|---|
| model: expected net value | 266 | 179 | EUR 19,950 | EUR 30,741 | 1.54 |
| model: churn probability only | 266 | 203 | EUR 19,950 | EUR 24,252 | 1.22 |
| rule: inactive members, highest balance first | 266 | 80 | EUR 19,950 | EUR 6,522 | 0.33 |
| upper bound: knows who will leave | 266 | 266 | EUR 19,950 | EUR 56,680 | 2.84 |
| random contact (mean of 200 draws) | 266 | 54 | EUR 19,950 | -EUR 8,595 | -0.43 |

Break-even save rate for the model's plan: 3 %. Net benefit as the save rate changes (same budget):

| Save rate | Model plan | Random contact |
|---|---|---|
| 5 % | EUR 67 | -EUR 17,111 |
| 10 % | EUR 7,374 | -EUR 14,272 |
| 20 % | EUR 30,741 | -EUR 8,595 |
| 30 % | EUR 56,087 | -EUR 2,917 |

Figures: `reports/figures/churn_reliability.png`, `reports/figures/churn_campaign_budget.png`, `reports/figures/churn_shap_importance.png`, `reports/figures/churn_shap_beeswarm.png`.
<!-- RESULTS:END -->

## How it fits together

```
 customer message ──► /route ──► TF-IDF + LinearSVC (or DistilBERT) ──► intent + confidence
                                         │ confidence ≥ threshold ──► one of 7 service queues
                                         └ confidence < threshold ──► human triage

 customer table  ──► /churn-score or `score-churn` ──► LightGBM ──► churn probability, risk band,
                                                         │            top-3 reasons (TreeSHAP)
                                                         └──► campaign plan: value, expected net, call list within budget
```

| Piece | Where |
|---|---|
| Data download (SHA-256 pinned) and loading | `src/bankcx/data.py` |
| Router training, threshold choice, confusion analysis | `src/bankcx/routing/` |
| Intent to queue mapping (our own, illustrative) | `src/bankcx/routing/queues.py` |
| Churn models, calibration choice, reason codes | `src/bankcx/churn/model.py`, `train.py` |
| SHAP figures | `src/bankcx/churn/explain.py` |
| Campaign economics | `src/bankcx/churn/roi.py`, `configs/retention_campaign.toml` |
| Batch scoring / API / dashboard | `src/bankcx/batch.py`, `src/bankcx/api.py`, `app/dashboard.py` |
| Results tables in the docs | `src/bankcx/report.py` |

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
$env:PYTHONPATH = "src"
.venv\Scripts\python -m bankcx train-all        # download data, train router (~4 min) and churn models (~30 s)
.venv\Scripts\python -m bankcx explain-churn    # SHAP figures
.venv\Scripts\python -m bankcx report           # rewrite the results tables in README / CLIENT_REPORT / MODEL_CARD
.venv\Scripts\python -m pytest --cov=bankcx     # tests use small synthetic fixtures, no download needed
```

(On Linux/macOS use `.venv/bin/...` and `export PYTHONPATH=src`.)

Batch scoring:

```powershell
.venv\Scripts\python -m bankcx route-batch --input data/samples/queries_sample.csv --output routed.csv
.venv\Scripts\python -m bankcx score-churn --input data/samples/customers_sample.csv --output scored.csv --budget 5000
```

API and dashboard:

```powershell
.venv\Scripts\uvicorn bankcx.api:app --port 8000     # docs at http://localhost:8000/docs
.venv\Scripts\streamlit run app/dashboard.py          # http://localhost:8501
```

```bash
curl -X POST localhost:8000/route -H "Content-Type: application/json" -d '{"queries": ["my card still has not arrived"]}'
curl -X POST localhost:8000/churn-score -H "Content-Type: application/json" -d '{"customers": [{"CreditScore": 600, "Geography": "Germany", "Age": 52, "Tenure": 3, "Balance": 120000, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 90000}]}'
```

Docker (the build downloads the data and trains the models, about 5 minutes):

```powershell
docker compose up --build      # API on :8000, dashboard on :8501
# ports in use? $env:API_PORT=8010; $env:DASHBOARD_PORT=8510; docker compose up --build
docker compose exec api python -m bankcx report --check   # are the README numbers reproduced inside the image?
```

### Optional: DistilBERT run (CPU)

```powershell
.venv\Scripts\pip install -r requirements-transformer.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m bankcx train-transformer      # settings in configs/transformer.toml
$env:BANKCX_ROUTER = "distilbert"; .venv\Scripts\uvicorn bankcx.api:app   # serve it instead of TF-IDF
```

The reported DistilBERT row comes from one such run on a 4-core laptop CPU (no GPU). The fine-tuned weights
(about 260 MB) are not in the repository or the Docker image; its metrics file is committed so the table can
show it, and the CI/Docker check does not re-run it.

## Method notes

- **No test-set tuning.** Banking77's official test split is scored once. The LinearSVC `C` is picked by
  5-fold CV macro-F1 on the training split; the hand-off threshold is picked on out-of-fold training
  predictions (DistilBERT: on a 10 % validation slice of the training split, which also picks the epoch).
- **Hand-off rule.** A query is routed automatically only if the model's top probability is at least the
  threshold; the threshold is the lowest one at which the automatic slice reached 95 % accuracy on
  held-out training data. The test split then shows whether that holds.
- **Churn protocol.** Stratified 80/20 split. On the 80 %, 5-fold stratified CV compares logistic
  regression (spline on age, one-hot products) with LightGBM, each with no calibration, Platt scaling or
  isotonic regression (fitted on a held-back 20 % of the training rows). The family is chosen by CV PR-AUC
  and the calibration by CV Brier score; the 20 % hold-out is scored once.
- **Gender is not a model input.** It is kept only to check how the model and the campaign treat each
  group (see the model card).
- **Campaign value.** For customer *i*: value = years × (base margin + balance margin × balance + product
  margin × products); expected net = p(churn) × save rate × value − (contact cost + acceptance × offer cost).
  Customers are called in order of expected net while it is positive and the budget lasts. On the hold-out
  set the realised benefit uses the true label in place of p(churn). The save rate is an assumption: the data
  contains no campaign, so no uplift was measured.

## Limitations

- **Banking77 is not a bank's inbox.** The queries are short, single-intent, English and evenly spread over
  77 classes. Real messages are longer, mix several requests, contain account details, and arrive with a very
  uneven class mix. Expect lower accuracy and re-check the threshold on the client's own data.
- **The 7 service queues are our own grouping**, not part of the dataset.
- **The churn data is small (10,000 rows), anonymous and of unclear origin.** It is widely used for teaching,
  has no dates (so no time-based validation is possible), and its three countries may not match any real
  portfolio. The model learns associations, not causes; the SHAP reasons explain the model's score, not why
  a customer really leaves.
- **The ROI numbers are illustrative.** Costs, margins and especially the save rate are placeholders. A real
  engagement would measure the save rate with a randomised control group before scaling the campaign.
- **Probabilities were checked for calibration on one hold-out set of 2,000 customers;** small groups (for
  example one country) have wide uncertainty.
- Not built: monitoring, drift detection, authentication, PII handling, or multilingual support.

## Data and licences

| Dataset | Source | Licence |
|---|---|---|
| Banking77 (13,083 queries, 77 intents) | [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets), also [Hugging Face `PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77). Casanueva et al., 2020, *Efficient Intent Detection with Dual Sentence Encoders* | CC BY 4.0 |
| Churn for Bank Customers (10,000 customers) | [OpenML dataset 43390](https://www.openml.org/d/43390) (originally shared on Kaggle) | listed as CC0: Public Domain on OpenML |
| DistilBERT base uncased (optional run) | [Hugging Face `distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased) | Apache 2.0 |

The data files are not committed; `python -m bankcx download` fetches them and checks their SHA-256 hashes.
The `customer_id`, row number and surname columns of the churn file are dropped on load. The example
messages in `data/samples/queries_sample.csv` were written for this project.

Code: MIT licence (see `LICENSE`).
