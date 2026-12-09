# Results (generated)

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
