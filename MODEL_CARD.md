# Model card

Two models, one case study. Both are portfolio models trained on public data; neither has been used on real
bank customers. Numbers in the generated block below are written by `python -m bankcx report`; the main
results tables are in the [README](README.md#results).

## 1. Query router

| | |
|---|---|
| Task | Classify a short English customer message into 1 of 77 Banking77 intents, then map it to 1 of 7 service queues |
| Shipped model | TF-IDF (word 1-2-grams + character 2-5-grams) + LinearSVC, sigmoid-calibrated confidences; `models/router_tfidf_svc.joblib` |
| Alternative | DistilBERT (`distilbert-base-uncased`) fine-tuned on CPU; optional, not in the Docker image |
| Training data | Banking77 official training split (10,003 queries), CC BY 4.0 |
| Evaluation data | Banking77 official test split (3,080 queries, 40 per intent), scored once |
| Decision rule | Route automatically if top confidence ≥ threshold; otherwise send to human triage. Threshold chosen on held-out training predictions for 95 % accuracy on the automatic slice |
| Intended use | Suggest a team for incoming chat / e-mail messages, with an agent able to override |
| Out of scope | Non-English text; messages with several requests; deciding anything about the customer (fees, refunds, fraud) |

Known weaknesses: intents that differ by one detail (pending vs failed transfer, verify identity vs why
verify identity, card arrival vs delivery estimate) are confused most. Most of these mix-ups stay inside the
same queue, which is why queue-level accuracy is higher than intent accuracy. The test set is balanced
(40 per intent); a real inbox is not, so per-intent precision will change.

## 2. Churn model

| | |
|---|---|
| Task | Probability that a customer closes their account (dataset label `Exited`) |
| Shipped model | LightGBM, 300 trees, chosen by 5-fold CV against logistic regression; calibration method chosen by CV Brier score; `models/churn_model.joblib` |
| Inputs | CreditScore, Geography, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary |
| Not used | Gender (deliberately excluded), surname, customer id, row number |
| Data | Churn for Bank Customers, OpenML 43390 (listed as CC0); 10,000 customers, 20.4 % churn; stratified 80/20 split |
| Explanations | Per-customer top-3 reasons from LightGBM TreeSHAP contributions (checked to equal the `shap` package values); global SHAP figures in `reports/figures/` |
| Intended use | Rank customers for a voluntary retention offer, with a person making the call |
| Out of scope | Credit, pricing or any decision that withdraws or worsens a service; use on another bank's data without re-validation |

### Group checks (generated)

<!-- CARDMETRICS:START -->
Weakest intents for the TF-IDF router (test split, F1):

| Intent | Precision | Recall | F1 | Test queries |
|---|---|---|---|---|
| balance_not_updated_after_bank_transfer | 0.74 | 0.80 | 0.77 | 40 |
| top_up_failed | 0.79 | 0.78 | 0.78 | 40 |
| pending_transfer | 0.79 | 0.78 | 0.78 | 40 |
| failed_transfer | 0.74 | 0.88 | 0.80 | 40 |
| card_not_working | 0.72 | 0.95 | 0.82 | 40 |
| verify_my_identity | 0.85 | 0.82 | 0.84 | 40 |

Churn model (lightgbm/none) by group on the hold-out set. Contact rate = share of the group selected by the campaign plan at the configured budget.

| Attribute | Group | Customers | Actual churn rate | Mean predicted | ROC-AUC | Contact rate |
|---|---|---|---|---|---|---|
| Gender (not a model input) | Female | 930 | 25.1 % | 21.6 % | 0.867 | 14.4 % |
| Gender (not a model input) | Male | 1,070 | 16.3 % | 19.2 % | 0.862 | 12.3 % |
| Geography | France | 1,021 | 17.1 % | 16.0 % | 0.853 | 7.1 % |
| Geography | Germany | 504 | 30.0 % | 31.7 % | 0.864 | 31.0 % |
| Geography | Spain | 475 | 17.1 % | 17.6 % | 0.863 | 7.8 % |
<!-- CARDMETRICS:END -->

How to read this: Gender is not an input, so the model cannot treat men and women differently *directly*, but
it can still give the groups different average scores through correlated inputs. The model under-predicts the
group with the higher actual churn rate and over-predicts the other. Germany has a much higher contact rate
than France or Spain because German customers in this dataset both leave more often and hold larger balances,
which raises the expected value of a call. Before live use, a bank would decide with its compliance team
whether such differences are acceptable for a *voluntary* retention offer, and could cap the share of the
budget spent on any one group.

## Ethical considerations

- Age and country are strong drivers of the score. Using them to target a goodwill offer is different from
  using them to deny a service; this model is only meant for the former.
- The reasons shown to agents are model explanations, not facts about the customer. Agents should not
  read them out as such.
- The campaign maths values customers by balance and products. That favours wealthier customers by design;
  a bank may want a different objective (for example, number of customers kept).

## Maintenance

Re-train and re-check the threshold and calibration when the message mix or product range changes. Monitor
the share of messages handed to people, agent override rates, the distribution of churn scores, and realised
retention against a control group.
