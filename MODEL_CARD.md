# Model card

Two models, one case study. Both are portfolio models trained on public data. Neither has been used on real
bank customers. The numbers in the generated block below are written by `python -m bankcx report` from
`results/*.json`. The full results tables, with paired tests, are in the [README](README.md#results). The
data is described in [docs/DATASET_CARD.md](docs/DATASET_CARD.md) and the ship criteria in
[docs/PROBLEM.md](docs/PROBLEM.md).

## 1. Query router

| | |
|---|---|
| Task | Classify a short English customer message into 1 of 77 Banking77 intents, then map it to 1 of 7 service queues |
| Shipped model | TF-IDF (word 1-2-grams + character 2-5-grams) + multinomial logistic regression (C = 30 by 5-fold CV); `models/router_tfidf.joblib` with a `.meta.json` sidecar (version, git commit, data hashes, settings, metrics) |
| Why this model | It beats the keyword rule by a wide margin. No difference from a calibrated LinearSVC was detected (paired bootstrap and McNemar), and when no difference is detected the plan says to ship the simpler model. Logistic regression gives probabilities directly |
| Alternative tested | DistilBERT, 5 seeds on a Colab T4 (`notebooks/finetune_colab.ipynb`). No difference from the shipped model was detected for any seed (paired bootstrap and McNemar; seed 4, picked on validation, is the one shown and served) and it is much slower on CPU (p95 69 ms vs 5 ms per message on the i3 laptop), so it is not adopted (ship criterion R5) |
| Training data | Banking77 official training split (10,003 queries), CC BY 4.0 |
| Evaluation data | Banking77 official test split (3,080 queries, 40 per intent), scored once. Also reported without the 256 test queries that nearly duplicate a training query |
| Decision rule | Route automatically if top probability ≥ 0.52, otherwise send to human triage. 0.52 minimises expected agent minutes (misroute 6 min, hand-off 2 min, `configs/costs.toml`) on out-of-fold training predictions |
| Intended use | Suggest a team for incoming chat / e-mail messages, with an agent able to override |
| Out of scope | Non-English text; messages with several requests; deciding anything about the customer (fees, refunds, fraud) |

Known weaknesses ([docs/ERROR_ANALYSIS.md](docs/ERROR_ANALYSIS.md)):
- Sibling intents that differ by one detail are confused most (pending vs failed transfer, verify identity vs why
  verify identity). 70 % of errors still reach the right queue; of the automatic routes, 95.6 % have the right intent and 99.2 % the right team.
- Negation ("non-virtual card") is invisible to the bag of n-grams.
- A few test labels contradict near-identical training queries.
- The test set is balanced (40 per intent). A real inbox is not, so per-intent precision will change.

## 2. Churn model

| | |
|---|---|
| Task | Probability that a customer closes their account (dataset label `Exited`) |
| Selected model (demo only, see C5) | LightGBM, 300 trees. Chosen over logistic regression because its out-of-fold PR-AUC is higher outside the CI. Calibration options were compared by CV Brier score, and "none" was kept. `models/churn_model.joblib` + `.meta.json` |
| Inputs | CreditScore, Geography, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary |
| Not used | Gender (deliberately excluded), surname, customer id, row number (leakage audit in the dataset card) |
| Data | Churn for Bank Customers, OpenML 43390 (listed as CC0); 10,000 customers, 20.4 % churn; stratified 80/20 split |
| Explanations | Per-customer top-3 reasons from LightGBM TreeSHAP contributions (checked to equal the `shap` package values); global SHAP figures in `reports/figures/` |
| Intended use | Rank customers for a voluntary retention offer, with a person making the call |
| Out of scope | Credit, pricing or any decision that withdraws or worsens a service; use on another bank's data without re-validation |

**Caveat on timing.** Balance, NumOfProducts and IsActiveMember have no timestamp and may describe the account
after the customer decided to leave. Without them, PR-AUC drops by about a third (README ablation). A real
deployment must build these features from data that comes before the prediction date. Until then this model
fails ship criterion C5 and should not be used for real retention decisions; "shipped" in the generated tables
means the model the selection rules picked and the demo API serves.

### Metrics and group checks (generated)

<!-- CARDMETRICS:START -->
Headline metrics (95 % bootstrap CIs, 1,000 resamples):

| Model | Metric | Value [95 % CI] |
|---|---|---|
| Router | Test macro-F1 (official / deduplicated split) | 0.915 [0.904, 0.924] / 0.908 [0.897, 0.917] |
| Router | Share routed automatically at threshold 0.52 | 91.2 % [90.1, 92.2] |
| Router | Automatic routes with the right intent / right service team | 95.6 % [94.9, 96.4] / 99.2 % [98.9, 99.5] |
| Churn | Hold-out PR-AUC / ROC-AUC | 0.714 [0.675, 0.750] / 0.863 [0.841, 0.884] |
| Churn | Brier score / expected calibration error | 0.1002 [0.0932, 0.1074] / 0.012 [0.012, 0.030] |
| Churn | Recall at 10 % false-alarm rate | 0.634 [0.587, 0.686] |

Weakest intents for the shipped router (test split, F1):

| Intent | Precision | Recall | F1 | Test queries |
|---|---|---|---|---|
| balance_not_updated_after_bank_transfer | 0.69 | 0.78 | 0.73 | 40 |
| top_up_failed | 0.80 | 0.80 | 0.80 | 40 |
| pending_transfer | 0.82 | 0.82 | 0.82 | 40 |
| card_not_working | 0.73 | 0.95 | 0.83 | 40 |
| failed_transfer | 0.78 | 0.90 | 0.84 | 40 |
| wrong_exchange_rate_for_cash_withdrawal | 0.83 | 0.85 | 0.84 | 40 |

Router accuracy by slice (test split, 95 % CI):

| Slice | Group | Queries | Accuracy |
|---|---|---|---|
| queue | account_and_identity | 320 | 94.7 % [92.2, 96.9] |
| queue | cards | 840 | 91.3 % [89.3, 93.1] |
| queue | fraud_and_security | 240 | 92.9 % [90.0, 95.8] |
| queue | fx_and_currencies | 240 | 92.5 % [88.8, 95.8] |
| queue | payments_and_disputes | 560 | 91.8 % [89.3, 94.1] |
| queue | top_ups | 440 | 91.1 % [88.4, 93.6] |
| queue | transfers | 440 | 88.0 % [84.5, 90.7] |
| length | <= 8 words | 1,303 | 90.4 % [88.8, 91.9] |
| length | 9-15 words | 1,371 | 92.1 % [90.7, 93.4] |
| length | > 15 words | 406 | 92.6 % [90.1, 95.1] |
| near duplicate | near-duplicate of a training query | 256 | 98.4 % [96.9, 100.0] |
| near duplicate | no near-duplicate | 2,824 | 90.8 % [89.8, 91.8] |

Churn model (lightgbm/none) by group on the hold-out set. Contact rate = share of the group selected by the campaign plan at the configured budget.

| Attribute | Group | Customers | Actual churn | Mean predicted | ROC-AUC [95 % CI] | Contact rate |
|---|---|---|---|---|---|---|
| Geography | France | 1,021 | 17.1 % | 16.0 % | 0.853 [0.819, 0.883] | 7.1 % |
| Geography | Germany | 504 | 30.0 % | 31.7 % | 0.864 [0.830, 0.898] | 31.0 % |
| Geography | Spain | 475 | 17.1 % | 17.6 % | 0.863 [0.818, 0.905] | 7.8 % |
| Gender (not a model input) | Female | 930 | 25.1 % | 21.6 % | 0.867 [0.840, 0.893] | 14.4 % |
| Gender (not a model input) | Male | 1,070 | 16.3 % | 19.2 % | 0.862 [0.829, 0.892] | 12.3 % |
| Age band | 18-34 | 744 | 6.7 % | 8.1 % | 0.751 [0.683, 0.818] | 1.9 % |
| Age band | 35-44 | 776 | 18.6 % | 17.7 % | 0.807 [0.765, 0.848] | 9.3 % |
| Age band | 45-54 | 308 | 46.8 % | 46.9 % | 0.854 [0.810, 0.893] | 45.1 % |
| Age band | 55+ | 172 | 40.1 % | 37.2 % | 0.885 [0.827, 0.934] | 23.8 % |
| Tenure | 0-2 years (newer) | 505 | 22.6 % | 20.8 % | 0.871 [0.833, 0.908] | 13.7 % |
| Tenure | 3+ years | 1,495 | 19.6 % | 20.1 % | 0.860 [0.836, 0.885] | 13.2 % |

Directional tests on the hold-out set: making an inactive customer active lowers the score for 98.6 % of 968 customers; going from one to two products lowers it for 97.6 % of 1,013; swapping gender changes no score (max change 0).
<!-- CARDMETRICS:END -->

How to read the group table: Gender is not an input, so the model cannot treat men and women differently
*directly*. It can still give the groups different average scores through correlated inputs. In the table it under-predicts churn for women and over-predicts it for men, while ranking both groups about equally well (similar ROC-AUC). Germany has a much
higher contact rate than France or Spain because German customers in this dataset both leave more often and
hold larger balances, which raises the expected value of a call. Before live use, a bank would decide with its
compliance team whether such differences are acceptable for a *voluntary* retention offer. It could also cap the
share of the budget spent on any one group. The 18-34 age band has the weakest ranking quality.

## Ethical considerations

- Age and country are strong drivers of the score. Using them to target a goodwill offer is different from
  using them to deny a service. This model is only meant for the former.
- The reasons shown to agents are model explanations, not facts about the customer. Agents should not
  read them out as such.
- The campaign maths values customers by balance and products. That favours wealthier customers by design.
  A bank may want a different objective (for example, number of customers kept).
- Routing errors cost customers time. The hand-off threshold trades automation against misroutes, and the
  costs behind it should be set with the service team, not by the modeller.

## Monitoring and retraining

- **Router:** track the hand-off share, agent overrides (corrected routes) and the confidence distribution.
  Retrain and re-pick the threshold if overrides rise or the hand-off share moves by more than 5 points.
- **Churn:** compute the population stability index (PSI) of every input and of the score each month against
  the training data. Retrain and re-validate when any PSI is above 0.2, or when realised churn in a scored month
  differs from the mean prediction by more than its 95 % interval. The country-shift test in the README shows the
  kind of failure this guards against: Balance PSI 1.90, and the predicted churn rate falls well short of the real one.
- Measure realised retention against a randomly held-out control group. The save rate in the campaign maths
  is an assumption until then.

## What I would do with production data

1. Build churn features as of a prediction date from transaction history, so no input can come after the
   outcome. Validate on later months (time-based split), not a random split.
2. Measure the save rate with a randomised control group before trusting any ROI figure. Then model uplift
   (who responds to the call), not just risk.
3. Train the router on the bank's own messages, labelled from agent re-routes. Handle multi-intent and
   non-English messages. Re-fit the threshold on real costs.
4. Add a shadow-mode period with agent overrides logged, then a monitoring dashboard with the PSI and
   hand-off triggers above.
