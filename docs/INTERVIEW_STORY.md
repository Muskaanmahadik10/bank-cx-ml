# Interview story: BankCX ML

A solo portfolio project on public data, set up like a client engagement. Every number below is in
`results/*.json` and the README. The intervals are 95 % bootstrap CIs.

## 1. Problem / client requirement

A retail bank (hypothetical) has two questions:

1. Can incoming customer messages go to the right service team automatically, with a person handling the ones
   the model is unsure about?
2. Which customers are likely to leave, and whom should we call with a fixed retention budget?

Success was defined before modelling in `docs/PROBLEM.md`: a cost matrix (misroute 6 agent-minutes, hand-off 2)
and pass/fail ship criteria.

## 2. Technology, and why

| Choice | Why |
|---|---|
| TF-IDF (word + character n-grams) + logistic regression for routing | Strong, fast baseline for short text. Gives probabilities for a hand-off rule. 3 ms per message on a laptop CPU |
| DistilBERT on a Colab GPU, 5 seeds | The fair "is a transformer worth it?" test. My laptop has no GPU, so it ran in a notebook and reported back as JSON |
| LightGBM vs logistic regression for churn | Tabular data. Boosting is the usual strong baseline, and LR is the interpretable one it has to beat |
| TreeSHAP reason codes | Gives agents three reasons per customer, and checks the model behaves as expected |
| Bootstrap CIs, paired bootstrap, McNemar | A 0.3-point gain on 3,080 queries can be noise. Paired tests say whether it is |
| FastAPI + pydantic, Streamlit, Docker, GitHub Actions | What a client team would run. Inputs are validated, and the build reproduces the numbers |

## 3. Approach, step by step

1. Wrote the problem statement, cost matrix and ship criteria.
2. Pinned the data by SHA-256 and wrote schema checks.
   - Found that 8.3 % of Banking77 test queries nearly duplicate a training query, and reported scores with and
     without them.
3. Churn leakage audit:
   - Dropped identifiers (their AUC was about 0.5).
   - Excluded gender as an input.
   - Flagged three features that may be recorded after the customer leaves.
4. Built a baseline ladder for each model, where each rung has to beat the one below with a paired test:
   - Routing: majority → keyword rule → TF-IDF + linear models → DistilBERT (5 seeds on a Colab T4).
   - Churn: majority → 3-flag rule → LR → LightGBM.
5. Tuned only on training data (5-fold CV) and scored each test set once.
   - The hand-off threshold minimises expected agent minutes on out-of-fold predictions.
6. Robustness and diagnosis:
   - Ablations.
   - Slices (queue, length, country, age).
   - CheckList behavioural tests.
   - 20-query error analysis.
   - A simulated drift test (train on France + Spain, score Germany).
7. Turned churn scores into a call list under budget, with every cost and rate an editable parameter.

## 4. My role

Solo, end to end: framing, data checks, modelling, statistics, API, dashboard, Docker, CI and the documents.
It is a portfolio project on public data, not client work. The bank and the money assumptions are placeholders.

## 5. Delivery

- **Interfaces:** batch CLI; FastAPI `/route` and `/churn-score` (pydantic validation, model version at `/health`);
  Streamlit dashboard; one-page client report; model card.
- **CI checks:** ruff, mypy, pytest with coverage, data-contract tests, behavioural tests on freshly trained models,
  a smoke training run, and a Docker build that checks the trained models reproduce the committed results.
- **Reproducibility:** README tables are generated from `results/*.json`, and CI fails if they disagree.
  `python -m bankcx reproduce` rebuilds everything from raw data.

## 6. Results

- **Routing:**
  - Test macro-F1 0.915 [0.904, 0.924], against 0.413 for the keyword rule. On the deduplicated test set it is 0.908.
  - LinearSVC vs LR: +0.003 [-0.003, +0.008] in LR's favour (p 0.26, McNemar p 0.27), a tie. I shipped the
    simpler, natively probabilistic LR.
- **Messy messages (52, self-written):** typos, two requests in one, out-of-scope, Singlish and Indian/Taiwan
  English. Hand-off rises to 33 % [21, 46] and 30 of the 35 automatic routes are right (86 % [73, 97]). 8 of 10
  out-of-scope messages were handed off. Small set, so I present it as a stress test, not a benchmark.
- **DistilBERT (5 seeds):** test macro-F1 0.916 ± 0.003 across seeds. Against the shipped model it is +0.004
  [-0.006, +0.014] (p 0.45, McNemar p 0.46), another tie, and it is slower on CPU (p95 69 ms vs 5 ms). Not adopted.
  It also did not fix the negation errors the error analysis pointed to (McNemar p 0.50 on those queries).
- **Hand-off at threshold 0.52:**
  - 91.2 % [90.1, 92.2] of messages are routed automatically, at 95.6 % [94.9, 96.4] accuracy.
  - Expected triage time is 0.42 [0.37, 0.46] min per message, against 2.0 for all-manual.
- **Churn:**
  - LightGBM hold-out PR-AUC 0.714 [0.675, 0.750] and ROC-AUC 0.863 [0.841, 0.884].
  - LightGBM beats LR by +0.032 [+0.014, +0.051] (p 0.002).
  - Calibration error (ECE) 0.012.
- **Campaign (placeholder assumptions):**
  - Net value €30,741 [25,275, 35,990].
  - €39,372 [33,641, 44,858] more than calling the same number of customers at random.
  - Breaks even at a 3 % save rate.
- **Honest caveat:** without the three possibly post-event features, PR-AUC drops by 0.239. On real data I would
  rebuild them as of a prediction date.

## 7. Three hooks (with ready answers)

**Confidence-based hand-off.** The router sends a message on automatically only when its top probability is at least
0.52. I picked that threshold by minimising expected agent minutes on out-of-fold training data, not by eye. It
routes 91 % of messages at 96 % accuracy and cuts triage from 2 to about 0.4 minutes per message.

**McNemar / paired bootstrap.** Logistic regression scored 0.3 points higher than LinearSVC, but a paired bootstrap
on the same test queries gave p = 0.26 and McNemar gave p = 0.27, so it was a tie. My pre-written rule says ship the
simpler model on a tie, so the decision came from evidence, not from the bigger number. The same rule kept a fine-tuned
DistilBERT out: +0.4 points, p = 0.45, and 15 times slower at p95 on a laptop CPU.

**ROI under a budget.** Each customer's expected net is churn probability × save rate × customer value, minus the
contact and offer cost. Calling the best customers until the budget runs out beats random calls by about €39k on the
hold-out set. The plan breaks even at a 3 % save rate, which is the number a real campaign has to measure with a
control group.
