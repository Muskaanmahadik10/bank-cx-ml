# Dataset card

Both datasets are public. `python -m bankcx download` fetches them and checks each file's SHA-256 hash, so every run
uses the same bytes. `src/bankcx/schema.py` checks the schema on every load, and `tests/test_data.py` runs those checks in CI.
Files were downloaded on 2026-12-10.

| File | Source | Licence | Rows | SHA-256 |
|---|---|---|---|---|
| `banking77_train.csv` | [PolyAI task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets) (`banking_data/train.csv`) | CC BY 4.0 | 10,003 | `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b` |
| `banking77_test.csv` | same repository (`banking_data/test.csv`) | CC BY 4.0 | 3,080 | `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d` |
| `bank_churn.arff` | [OpenML 43390, "Churn for Bank Customers"](https://www.openml.org/d/43390) | listed as CC0 (Public Domain) | 10,000 | `0d103266beb51581ba7d960f0e554933b0a71dff684159cc19c2394dbe71fe5a` |

Banking77 citation: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, NLP4ConvAI 2020.
The churn data carries no paper. Its origin before OpenML is not documented, and it looks synthetic or anonymised
(see the limitations below).

## 1. Banking77 (query routing)

- **Content:** English customer-service questions for a digital bank, each labelled with one of 77 intents
  (for example `card_arrival`, `exchange_rate`, `terminate_account`). Columns: `text`, `intent` (renamed from `category`).
- **Split:** the official split is used unchanged. Train has 35-187 queries per intent; test has exactly 40 per intent.
  Model choices (C, threshold) use cross-validation on train only. The test split is scored once per model.
- **Length:** median 10 words (IQR 7-13, max 79) in train.
- **Schema checks:** non-empty text, intent is one of the 77 known labels, test has every intent.
- **Queues:** `src/bankcx/routing/queues.py` maps the 77 intents to 7 queues (cards 21, payments and disputes 14,
  transfers 11, top-ups 11, account and identity 8, fraud and security 6, FX and currencies 6). I made this grouping
  up for the demo. It is not part of the dataset.

### Near-duplicates between train and test

Text is normalised (lower case, punctuation and extra spaces removed). Each test query is then compared with every
training query using cosine similarity on character 3-5-gram TF-IDF vectors (`src/bankcx/routing/dedup.py`).

| Check | Result |
|---|---|
| Test queries identical to a training query after normalisation | 25 |
| Test queries with a training query at cosine ≥ 0.97 (near-duplicates) | 256 (8.3 % of test) |
| ... of which the training copy has the same label | 97.7 % |
| Duplicates inside the training split | 31 |
| Deduplicated test set | 2,824 queries |

Macro-F1 for every ladder rung and the hand-off metrics of the shipped router are reported on both the official test split and the deduplicated one; accuracy, the slices, the behavioural tests and the negation check use the official split only. The router is
98 % accurate on near-duplicates against 91 % on the rest, so the official test score is a little optimistic.

## 2. Churn for Bank Customers (churn prediction)

- **Content:** 10,000 customers of a European bank. The target is `Exited` (1 = left), with 20.4 % positives. There is
  one row per customer and no dates.
- **Columns used as inputs:** CreditScore (350-850), Geography (France 5,014 / Germany 2,509 / Spain 2,477),
  Age (18-92), Tenure (0-10 years), Balance (0-250,898), NumOfProducts (1-4), HasCrCard, IsActiveMember, EstimatedSalary.
- **Split:** stratified 80/20 split (seed 42). The 8,000 training rows are used for 5-fold stratified CV and model choice.
  The 2,000 hold-out rows are scored once.
- **Schema checks:** all 14 columns present, no nulls, value ranges as above (CreditScore 300-900, Age 18-100),
  integer and 0/1 columns, the three known countries, two gender values, unique CustomerId.

### Leakage audit and rejected features

| Column | Decision | Evidence (training split) |
|---|---|---|
| RowNumber | **rejected** (identifier) | single-feature ROC-AUC 0.507 |
| CustomerId | **rejected** (identifier) | single-feature ROC-AUC 0.508 |
| Surname | **rejected** (identifier, personal data) | out-of-fold target encoding ROC-AUC 0.478 |
| Gender | **rejected as an input** (fairness). It is kept only to check outcomes by group | swapping it changes no score (max change 0) |
| Balance, NumOfProducts, IsActiveMember | **kept but flagged:** possibly recorded after the decision to leave | the data has no timestamps. All 60 customers with 4 products left, and 82.7 % of the 266 with 3 left. Removing all three cuts hold-out PR-AUC by 0.24 (see README ablation) |
| Other columns | kept | single-feature AUCs 0.50-0.73 (Age highest) |

No duplicate customer IDs and no duplicate feature rows. 36.2 % of customers have a zero balance, and they churn
less (13.8 % vs 24.1 %).

## Limitations

- Banking77 queries were written for a benchmark, not taken from a live bank channel. Real messages are longer and
  messier, contain several requests at once, and are not in English only.
- The churn data has no time axis. Drift is simulated with a country shift (train on France + Spain, score Germany),
  not measured over time.
- The churn data looks synthetic or anonymised (round value ranges, no history). The results show the method works on
  this data. They do not show how a real bank's customers behave.
