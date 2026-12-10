# Résumé bullets (portfolio project, public data)

Use under "Projects", not "Experience". All numbers are from `results/*.json`, with 95 % bootstrap CIs.

- Built an intent router for bank customer messages (Banking77, 77 intents) with TF-IDF and logistic regression:
  test macro-F1 0.915 [0.904, 0.924], against 0.413 for a keyword rule. A cost-based confidence threshold routes 91 %
  of messages automatically at 96 % accuracy and cuts expected triage time from 2.0 to 0.42 agent-minutes per message.
- Compared models with paired bootstrap and McNemar tests against pre-registered ship criteria. Kept the simpler model
  when LinearSVC (p = 0.26) and a 5-seed fine-tuned DistilBERT (p = 0.45; p95 69 ms vs 5 ms on CPU) tied with it.
  Found and reported 8.3 % train/test near-duplicates. Added CheckList behavioural tests (97 % invariance to typos,
  casing and rewrites).
- Built a churn model (LightGBM, hold-out PR-AUC 0.714 [0.675, 0.750]; ECE 0.012) with TreeSHAP reason codes, a
  leakage audit and ablations. Built a budget-constrained retention plan worth €39k [34k, 45k] more than random calls
  under editable placeholder assumptions.
- Delivered as a FastAPI service with pydantic validation, Streamlit dashboard, batch CLI, Docker image, model card and
  one-page client report. CI runs ruff, mypy, pytest, data-contract and behavioural tests, a smoke training run, and a
  check that the README tables match the results files.
