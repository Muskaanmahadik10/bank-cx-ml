# Problem framing, costs and ship criteria

**When this was written.** The first version of the code (commit `8f595e5`) was built without this document.
This framing was written at the start of the rigor pass, *before* the experiments in `results/` were re-run,
and the ship criteria below have not been changed after seeing those results. The first-pass headline numbers
(TF-IDF macro-F1 about 0.91, LightGBM hold-out ROC-AUC about 0.86) were already known when it was written.
That is a limitation, and this note states it rather than hiding it.

All costs are **placeholders** for a portfolio case study. They live in `configs/costs.toml` and
`configs/retention_campaign.toml` and every result is recomputed from them.

## A. Message routing

| | |
|---|---|
| Business decision | For each incoming message: send it straight to a service team, or to a person for triage (today every message is triaged by a person) |
| ML task | 77-class intent classification (Banking77), mapped to 7 team queues |
| Primary metric | Macro-F1 over intents (classes are balanced in the test set; macro-F1 weights rare intents equally in a real inbox) |
| Decision metric | Expected agent minutes per message under the cost matrix below |
| Decision rule | Route automatically if the top-class probability ≥ threshold *t*; *t* minimises expected minutes on **out-of-fold training predictions**; the test split is scored once |

Cost matrix (minutes per message, `configs/costs.toml`):

| Outcome | Cost |
|---|---|
| Routed automatically, right intent | `correct_minutes` = 0 |
| Routed automatically, wrong intent | `misroute_minutes` = 6 |
| Sent to a person (hand-off) | `handoff_minutes` = 2 (= today's process) |

With calibrated probabilities the cost-optimal threshold is near 1 − handoff/misroute = 0.67; it is chosen
empirically on out-of-fold predictions because calibration is not perfect.

**Ship criteria (fixed before the re-run):**
1. The router beats the keyword-rule baseline and TF-IDF + logistic regression on test macro-F1, with the
   paired-bootstrap 95 % CI of the difference excluding 0. Otherwise ship the simpler model.
2. Expected minutes per message at the chosen threshold: the upper end of the 95 % bootstrap CI is below
   `handoff_minutes` (that is, cheaper than triaging everything by hand).
3. Accuracy on the automatically routed messages: lower end of the 95 % CI ≥ 0.90.
4. CheckList invariance (typos, casing, punctuation, synonyms): at least 85 % of perturbed queries keep their
   predicted intent; minimum-functionality cases: at least 90 % correct.
5. A transformer is only adopted if it beats the shipped linear model outside the CI *and* its p95 CPU latency
   per message stays under 100 ms on the stated laptop.

## B. Churn and retention

| | |
|---|---|
| Business decision | Which customers to call with a retention offer, within a fixed budget |
| ML task | Binary classification of `Exited` (20.4 % positive), probabilities used in an expected-value rule |
| Primary metric | PR-AUC (imbalanced target); also ROC-AUC, recall at a 10 % false-alarm rate |
| Probability quality | Brier score, ECE, reliability plot (the expected-value rule multiplies probabilities by money) |
| Decision rule | Call customer *i* if p_i × save_rate × value_i > contact cost + acceptance × offer cost, highest expected net first, until the budget is spent |

Cost matrix per customer (`configs/retention_campaign.toml`):

| | Customer would leave | Customer would stay |
|---|---|---|
| Called | cost − save_rate × value (net gain if saved) | cost (false alarm: 15 + 0.6 × 100 = EUR 75) |
| Not called | value lost (miss; no cost to the campaign) | 0 |

**Ship criteria (fixed before the re-run):**
1. The shipped model beats the majority baseline and the hand-written rule on hold-out PR-AUC outside the
   paired-bootstrap 95 % CI; gradient boosting is shipped over logistic regression only if it beats it outside
   the CI, otherwise the simpler model ships.
2. Calibration: hold-out ECE ≤ 0.03 (an expected-value rule needs usable probabilities).
3. The campaign plan's realised net benefit on the hold-out set at the configured assumptions has a 95 %
   bootstrap CI above 0 and above random contact.
4. No feature fails the leakage audit (`docs/DATASET_CARD.md`); features that cannot be shown to be known
   before the churn event are flagged, and their removal is reported as an ablation.

## Added after the external audit (13 Dec 2026)

These were added after the results were known, and are marked as such wherever they appear:

- **R1 tie margin.** The original R1 has no margin, so any confidence interval that contains 0 counted as a tie,
  however wide. The report now calls it a tie only if the lower end is above −0.01 macro-F1; a wider interval is
  shown as "tie, wide" and fails R1. (The measured interval, [−0.003, +0.008], passes either way.)
- **C4 is computed.** It used to be marked as met by hand. It is now computed: every identifier has a
  single-feature AUC within 0.05 of 0.5, and the post-event ablation exists.
- **C5 (new): features known before the prediction date.** Needed for any real use of the churn model. It is
  **not met**: the data has no dates.
- **Wording of R4.** The perturbations are typos, casing, punctuation and a contraction / politeness rewrite (not
  synonyms, as the list above says). Only edits that change the text are counted.

## What "good enough" does not mean here

Meeting these criteria means the approach is worth a **pilot** with the bank's own data: routing in suggest
mode with agent overrides logged, and a retention campaign with a randomised hold-out group to measure the
save rate. It does not mean the models are ready to act on real customers.
