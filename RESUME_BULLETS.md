# Résumé bullets (portfolio project, public data)

Use under "Projects", not "Experience". All numbers are from `results/*.json`, with 95 % bootstrap CIs where shown.
`tests/test_claims.py` checks these numbers against the results files.

- Built an intent router for bank customer messages (Banking77, 77 intents) with TF-IDF and logistic regression:
  test macro-F1 0.915 [0.904, 0.924], against 0.413 for a keyword rule. A cost-based confidence threshold routes 91 %
  of messages automatically; 96 % of those get the exact intent and 99 % reach the right team. Expected triage time
  falls from 2.0 to 0.42 agent-minutes per message under placeholder costs.
- Compared models with paired bootstrap and McNemar tests against ship criteria written before the final runs. Kept
  the simpler model when neither LinearSVC (p = 0.26) nor a 5-seed fine-tuned DistilBERT (no seed better outside the
  CI; p95 69 ms vs 5 ms on CPU) showed a detectable gain. Found and reported 8.3 % train/test near-duplicates. Added
  CheckList behavioural tests (prediction unchanged for 97 % of perturbed queries overall, 91 % under typos).
- Built a churn model (LightGBM, hold-out PR-AUC 0.714 [0.675, 0.750]; 0.475 without three features whose timing
  cannot be verified) with TreeSHAP reason codes, a leakage audit and ablations. Simulated a budget-constrained
  retention plan: €39k [34k, 45k] more than random calls under placeholder costs and an assumed save rate.
- Delivered as a FastAPI service with pydantic validation, Streamlit dashboard, batch CLI, Docker image, model card and
  one-page client report. CI runs ruff, mypy, pytest, data-contract and behavioural tests, a smoke training run, and a
  check that the generated README tables match the results files.
