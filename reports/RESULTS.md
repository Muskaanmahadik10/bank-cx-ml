# Results (generated)

### 1. Query routing: Banking77 official test split (3,080 queries, 77 intents)

| Rung | Model | CV macro-F1 (5 folds) | Test macro-F1 [95 % CI] | Test accuracy [95 % CI] | Macro-F1, deduplicated test (2,824) | vs rung below: Δ macro-F1 [CI], p (bootstrap / McNemar) |
|---|---|---|---|---|---|---|
| 1 | Majority class | 0.000 ± 0.000 | 0.000 [0.000, 0.000] | 0.013 [0.009, 0.017] | 0.000 [0.000, 0.000] | - |
| 2 | Keyword rule (6 words per intent) | 0.413 ± 0.016 | 0.413 [0.397, 0.425] | 0.383 [0.366, 0.400] | 0.404 [0.387, 0.415] | +0.413 [+0.397, +0.424], p 0.002 / < 0.001 |
| 3 | TF-IDF + LinearSVC (C=1, calibrated) | 0.900 ± 0.003 | 0.912 [0.901, 0.921] | 0.911 [0.902, 0.922] | 0.905 [0.894, 0.914] | +0.498 [+0.485, +0.514], p 0.002 / < 0.001 |
| 3 | TF-IDF + logistic regression (C=30) - shipped | 0.901 ± 0.003 | 0.915 [0.904, 0.924] | 0.915 [0.905, 0.925] | 0.908 [0.897, 0.917] | +0.003 [-0.003, +0.008], p 0.256 / 0.268 |
| 4 | Gradient boosting | - | not run | - | - | not run: boosted trees on ~150k sparse n-gram features x 77 classes are slow and not a standard choice for short-text intent detection |
| 5 | DistilBERT fine-tuned (5 seeds; seed 4, picked on validation, shown) | test over seeds 0.916 ± 0.003 | 0.918 [0.908, 0.927] | 0.919 [0.909, 0.928] | 0.913 [0.900, 0.923] | +0.004 [-0.006, +0.013], p 0.418 / 0.444 |

Deduplication: 256 test queries (8.3 %) are near-copies of a training query (character n-gram cosine ≥ 0.97, see `docs/DATASET_CARD.md`); 25 are identical after normalisation.

**Hand-off to a person** (shipped model, threshold 0.520 chosen on out-of-fold training predictions to minimise expected agent minutes with misroute = 6 min, hand-off = 2 min):

| Test split | Routed automatically | Right intent, of automatic routes | Right service team, of automatic routes | Expected minutes per message (wrong intent = misroute) | Same, charging only wrong-team routes |
|---|---|---|---|---|---|
| official (3,080) | 91.2 % [90.1, 92.2] (2,809) | 95.6 % [94.9, 96.4] (2,686) | 99.2 % [98.9, 99.5] (2,787) | 0.42 [0.37, 0.46] | 0.22 [0.19, 0.25] |
| deduplicated (2,824) | 90.4 % [89.3, 91.4] (2,554) | 95.3 % [94.5, 96.1] (2,435) | 99.1 % [98.8, 99.5] (2,532) | 0.44 [0.40, 0.49] | 0.24 [0.21, 0.27] |

All-manual triage is 2 min per message. The cost matrix in `docs/PROBLEM.md` charges every wrong intent as a misroute, even when the message reaches the right team, so the main figure is the cautious one.

**Ablation** (shipped classifier, one feature family removed; Δ vs full model on test macro-F1):

| Features | Macro-F1 [CI] | Δ vs full [CI] | p |
|---|---|---|---|
| word n-grams only | 0.893 [0.881, 0.903] | -0.022 [-0.029, -0.015] | 0.002 |
| character n-grams only | 0.910 [0.899, 0.920] | -0.005 [-0.011, +0.001] | 0.138 |
| word unigrams only | 0.896 [0.884, 0.905] | -0.019 [-0.027, -0.012] | 0.002 |
| full (word 1-2 + char 2-5) | 0.915 [0.904, 0.924] | - | - |

**Behavioural tests** (CheckList; 300 random test queries per perturbation; share whose predicted intent does not change, counted only over edits that actually change the text: typo 300, casing 293, punctuation 264, rewrite 300 effective edits). Invariance means the prediction did not change, not that it was right:

| Typo | Casing | Punctuation | Contraction / politeness rewrite | All | Minimum-functionality cases |
|---|---|---|---|---|---|
| 90.7 % [87.0, 94.0] | 100.0 % [100.0, 100.0] | 98.5 % [97.0, 99.6] | 99.3 % [98.3, 100.0] | 97.1 % [96.1, 98.0] | 28/30 |

**Negation check** (`docs/ERROR_ANALYSIS.md`, hypothesis C): on the 673 test queries with a negation or limiting word, the shipped router is right 89.5 % [87.1, 91.5] of the time and DistilBERT 91.2 % [89.0, 93.3] (seed 4, the served one; 90.6 % ± 0.5 over seeds); McNemar p 0.134 (all seeds: 0.134 to 0.603). No difference was detected. On the other 2,407 queries: 92.0 % [90.9, 93.1] vs 92.0 % [90.9, 93.1].

**Messy messages** (52 self-written, labelled before scoring; `docs/MESSY_SET.md`). Small set, so the intervals are wide:

| Messages | n | Handed off [CI] | Right when routed automatically [CI] |
|---|---|---|---|
| Typos | 12 | 17 % [0, 42] | 8/10 = 80 % [55, 100] |
| Two requests in one message | 12 | 17 % [0, 42] | 9/10 = 90 % [67, 100] |
| Out of scope (right answer: hand off) | 10 | 80 % [50, 100] | 0/2 |
| Singlish phrasing | 6 | 33 % [0, 67] | 4/4 |
| Indian-English phrasing | 6 | 33 % [0, 67] | 4/4 |
| Taiwan-English phrasing | 6 | 17 % [0, 50] | 5/5 |
| **All** | 52 | 33 % [21, 46] | 30/35 = 86 % [73, 97] |

### 2. Churn prediction (10,000 customers, 20.4 % churn; 8,000 for 5-fold CV, 2,000 hold-out scored once)

| Rung | Model | CV PR-AUC | Hold-out PR-AUC [95 % CI] | Hold-out ROC-AUC [CI] | Recall at 10 % false alarms [CI] | Brier [CI] | vs rung below: Δ PR-AUC [CI], p |
|---|---|---|---|---|---|---|---|
| 1 | Majority (base rate for everyone) | 0.204 ± 0.000 | 0.203 [0.203, 0.203] | 0.500 [0.500, 0.500] | 0.000 [0.000, 0.000] | 0.1621 [0.1621, 0.1621] | - |
| 2 | Hand-written rule (3 flags) | 0.422 ± 0.027 | 0.412 [0.377, 0.448] | 0.731 [0.706, 0.758] | 0.248 [0.209, 0.287] | n/a (score) | +0.208 [+0.174, +0.244], p 0.002 |
| 3 | Logistic regression (splines, one-hot) | 0.669 ± 0.016 | 0.682 [0.641, 0.720] | 0.847 [0.824, 0.869] | 0.622 [0.563, 0.678] | 0.1066 [0.0994, 0.1137] | +0.270 [+0.232, +0.306], p 0.002 |
| 4 | LightGBM (lightgbm/none) - shipped | 0.700 ± 0.023 | 0.714 [0.675, 0.750] | 0.863 [0.841, 0.884] | 0.634 [0.587, 0.686] | 0.1002 [0.0932, 0.1074] | +0.032 [+0.014, +0.051], p 0.002 |

Model choice (before the hold-out was scored): LightGBM minus logistic regression on out-of-fold PR-AUC +0.032 [+0.023, +0.040], p 0.002, so LightGBM ships. Five LightGBM seeds: hold-out PR-AUC 0.711 ± 0.002, ROC-AUC 0.862 ± 0.001. Calibration options (none / Platt / isotonic) were compared in CV; none of them improved the CV Brier score, so no calibrator is used (hold-out ECE 0.012 [0.012, 0.030]; bootstrap ECE is biased upward, hence the point estimate at the bottom of its interval).

Largest drivers by mean |SHAP| (hold-out): NumOfProducts (0.78), Age (0.78), IsActiveMember (0.37), Balance (0.24), Geography (0.22).

**Ablation** (LightGBM refitted without the listed inputs; Δ hold-out PR-AUC vs full model):

| Removed | PR-AUC [CI] | Δ vs full [CI] | p |
|---|---|---|---|
| Age | 0.561 [0.516, 0.606] | -0.153 [-0.186, -0.117] | 0.002 |
| Geography | 0.683 [0.645, 0.722] | -0.030 [-0.044, -0.017] | 0.002 |
| IsActiveMember | 0.670 [0.629, 0.711] | -0.044 [-0.062, -0.024] | 0.002 |
| NumOfProducts | 0.581 [0.538, 0.627] | -0.132 [-0.164, -0.101] | 0.002 |
| Balance | 0.682 [0.642, 0.721] | -0.032 [-0.045, -0.019] | 0.002 |
| weak features (CreditScore, Tenure, HasCrCard, EstimatedSalary) | 0.712 [0.673, 0.750] | -0.002 [-0.011, +0.008] | 0.750 |
| possibly post-event (Balance, NumOfProducts, IsActiveMember) | 0.475 [0.432, 0.523] | -0.239 [-0.277, -0.200] | 0.002 |

### 3. Retention campaign on the hold-out set (budget EUR 20,000, placeholder assumptions)

Assumptions (`configs/retention_campaign.toml`): contact EUR 15, offer EUR 100 accepted by 60 %, save rate 20 %, value = 2 years × (EUR 50 + 0.5 % of balance + EUR 15 per product).

| Who gets contacted | Contacted | Leavers reached | Cost | Net benefit |
|---|---|---|---|---|
| model: expected net value | 266 | 179 | EUR 19,950 | EUR 30,741 |
| model: churn probability only | 266 | 203 | EUR 19,950 | EUR 24,252 |
| rule: inactive members, highest balance first | 266 | 80 | EUR 19,950 | EUR 6,522 |
| upper bound: knows who will leave | 266 | 266 | EUR 19,950 | EUR 56,680 |
| random contact (mean of 200 draws) | 266 | 54 | EUR 19,950 | -EUR 8,595 |

**All money figures are a simulation**: the costs and the 20 % save rate are assumptions; no campaign was run.

Uncertainty (1,000 bootstrap resamples of the hold-out customers, plan re-made each time): model plan net benefit EUR 30,741 [EUR 25,275, EUR 35,990]; gain over random contact of the same size: point estimate EUR 39,336, bootstrap median EUR 39,372 [EUR 33,641, EUR 44,858]. Break-even save rate: 7.9 % for the plan shown above held fixed; 3 % if the call list is re-made for each save rate (1-point grid).

### 4. Leakage, drift and serving

- **Leakage audit:** identifiers carry no signal (single-feature ROC-AUC RowNumber 0.507, CustomerId 0.508, out-of-fold surname encoding 0.478). Balance, NumOfProducts and IsActiveMember have no timestamp and may be recorded after a customer decided to leave (all 60 customers with 4 products left). Without them PR-AUC is 0.475 [0.432, 0.523]: most of the model's strength depends on features whose timing cannot be checked in this dataset.
- **Drift stand-in** (no dates in the data): trained on France + Spain only, ROC-AUC 0.854 [0.827, 0.879] on France + Spain vs 0.784 [0.739, 0.825] on Germany, where it predicts 20.4 % churn against 30.0 % actual. Balance PSI 1.90 (> 0.2) would trigger the retraining rule in the model card.
- **Latency** on 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (4 logical CPUs), model only: routing one message p50 1.9 ms / p95 4.6 ms; churn score + reasons for one customer p50 18.1 ms / p95 25.6 ms. DistilBERT router on the same CPU: p50 52 ms / p95 69 ms.
- **HTTP under load** (Locust, 10 users for 60 s, uvicorn, 1 worker, same machine as the load generator): /churn-score (1 customer): p50 270 ms, p95 1300 ms, 9 req/s, 0 failures; /route (1 message): p50 37 ms, p95 230 ms, 24 req/s, 0 failures. These are end-to-end times with the load generator and one server worker on the same 2-core laptop. I did not measure where the extra time goes; queueing behind the single worker is a likely cause, not a measured one. Model-only times are in the line above.

### 5. Ship criteria

Written in `docs/PROBLEM.md` after a first exploratory pass (its headline numbers were already known) and before the final runs; not pre-registered in the strict sense. The R1 non-inferiority margin and C5 were added on 13 Dec 2026 after an external audit, and are marked as such.

| Criterion | Measured | Status |
|---|---|---|
| R1 beats keyword rule and the other linear model outside the CI, else ship the simpler | tfidf_linear_svc minus keyword rule +0.498 [+0.485, +0.514]; shipped minus tfidf_linear_svc +0.003 [-0.003, +0.008] (tie; the simpler model is kept; non-inferiority margin -0.01, added after the audit) | met |
| R2 expected minutes per message below all-manual (CI upper end) | 0.42 [0.37, 0.46] vs 2.0 | met |
| R3 accuracy of automatic routes, CI lower end >= 90 % | 95.6 % [94.9, 96.4] | met |
| R4 invariance >= 85 % and minimum functionality >= 90 % | invariance 97.1 % [96.1, 98.0]; MFT 28/30 | met |
| R5 transformer adopted only if better outside the CI and p95 CPU latency < 100 ms | DistilBERT minus shipped +0.004 [-0.006, +0.013], p 0.418 (McNemar 0.444); across all 5 seeds Δ -0.004 to +0.004, p 0.418 to 0.686, 0 of 5 better outside the CI; CPU p95 69 ms vs 5 ms | **not adopted** (rule applied: no difference detected; this is not a test of equivalence) |
| C1 beats majority and rule outside the CI; boosting over LR only if better outside the CI | vs rule +0.270 [+0.232, +0.306] (LR); LightGBM minus LR: out-of-fold +0.032 [+0.023, +0.040], hold-out +0.032 [+0.014, +0.051] | met |
| C2 calibration: hold-out ECE <= 0.03 | 0.012 [0.012, 0.030] | met |
| C3 campaign net benefit CI above 0 and above random contact | EUR 30,741 [EUR 25,275, EUR 35,990]; minus random EUR 39,372 [EUR 33,641, EUR 44,858] | met |
| C4 leakage audit: no identifier leaks; post-event suspects flagged and ablated | identifiers AUC <= 0.508, surname 0.478; 3 features flagged, removing them -0.239 [-0.277, -0.200] PR-AUC | met |
| C5 (added after the 13 Dec 2026 audit) features known before the prediction date, needed for any real use | not checkable: the data has no dates, and the three flagged features carry most of the signal | **not met** |
