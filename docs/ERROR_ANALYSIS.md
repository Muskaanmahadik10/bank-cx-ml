# Error analysis: the shipped router (TF-IDF + logistic regression, C = 30)

Source: `reports/predictions/routing_tfidf_logreg_test.csv`, which holds the official test split (3,080 queries) scored
once. The nearest training query is found by character n-gram cosine (`src/bankcx/routing/dedup.py`).

## Where the errors are

- **263 of 3,080 test queries (8.5 %) get the wrong intent.**
- **140 of them (53 %) fall below the 0.52 confidence threshold and go to a person.** The other **123** are routed
  automatically to a wrong intent.
- **70 % of all errors stay in the right queue** (82 % of the automatically routed ones). The intent is wrong, but the
  message still reaches the right team (cards, transfers, top-ups and so on). Most errors are mix-ups between
  sibling intents, not between unrelated topics.

Most frequent confusions (true → predicted, count):

| True intent | Predicted | n |
|---|---|---|
| virtual_card_not_working | get_disposable_virtual_card | 5 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 4 |
| pending_top_up | top_up_failed | 4 |
| top_up_failed | top_up_reverted | 4 |
| verify_my_identity | why_verify_identity | 4 |
| balance_not_updated_after_bank_transfer | pending_transfer | 3 |
| card_arrival | card_delivery_estimate | 3 |
| unable_to_verify_identity | why_verify_identity / verify_my_identity | 3 + 3 |

## 20 misrouted test queries

"Auto" means confidence ≥ 0.52, so the wrong intent is sent with no human check. "NN" is the most similar training
query and its label.

| # | Test query | True | Predicted (conf.) | Handled | Nearest training query (cosine): label | Hypothesis |
|---|---|---|---|---|---|---|
| 1 | My transfer is pending. | balance_not_updated_after_bank_transfer | pending_transfer (1.00) | auto | "Is my transfer pending?" (1.00): pending_transfer | **A. Conflicting labels.** The same text has the other label in train, so no text model can get this right |
| 2 | how many transactions can i make with a disposable card | get_disposable_virtual_card | disposable_card_limits (1.00) | auto | "How many transactions can I make on my disposable card?" (0.96): disposable_card_limits | A. The test label looks wrong. The prediction is the sensible answer |
| 3 | How do I top up my card? | transfer_into_account | topping_up_by_card (0.99) | auto | "How do I top up on my card?" (0.94): topping_up_by_card | A. Same as above. It is also the only one of these that crosses queues |
| 4 | How long does a card delivery take? | card_arrival | card_delivery_estimate (0.97) | auto | "how long does delivery take?" (0.98): card_delivery_estimate | **B. Overlapping intents.** "Where is my card" and "how long will it take" are close in meaning |
| 5 | I need to verify my identity | verify_my_identity | why_verify_identity (0.90) | auto | "Why do I need to verify my identity?" (0.96): why_verify_identity | B. Only the word "why" separates the two intents, and both share the rest of the vocabulary |
| 6 | can I have a non virtual card? | order_physical_card | getting_virtual_card (0.99) | auto | "Can i have a virtual card?" (0.80): getting_virtual_card | **C. Negation is invisible.** The bag of n-grams sees "virtual card"; "non" carries almost no weight |
| 7 | My non-physical card will not work | virtual_card_not_working | card_not_working (0.96) | auto | "My physical card is not working" (0.70): card_not_working | C. Same failure: "non-physical" is read as "physical" |
| 8 | Is a non-electronic card available as well | order_physical_card | country_support (0.12) | hand-off | - | C. A rare paraphrase of "physical". Correctly unsure, so it goes to a person |
| 9 | whats your exchange rate | exchange_charge | exchange_rate (0.98) | auto | "What exchange rate is it?" (0.66): exchange_rate | A/B. The query asks for the rate, so the label looks wrong or the intents overlap |
| 10 | What are the fees for top-ups? | top_up_by_bank_transfer_charge | top_up_by_card_charge (0.91) | auto | "What fees to you have for top ups?" (0.81): top_up_by_card_charge | **D. Missing information.** The query does not say card or bank transfer, so the label can't be recovered from the text |
| 11 | how long dies it take for transfers to reflect on my balance | transfer_timing | balance_not_updated_after_bank_transfer (0.99) | auto | top-up query (0.80) | B, plus a typo ("dies") on a key word |
| 12 | When will my transfer be available in my account. | balance_not_updated_after_bank_transfer | transfer_timing (0.92) | auto | "When will the money from a transfer be made available on my account?" (0.85): transfer_timing | A/B. The mirror image of #11: the two intents are used for the same question |
| 13 | I transferred some money but it is yet to arrive. | balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient (0.93) | auto | - | B/D. It is unclear whether the money should arrive for me or for the recipient |
| 14 | transaction failed? | transfer_not_received_by_recipient | failed_transfer (0.94) | auto | "My transfer failed" (0.71): failed_transfer | D. Two words. The label needs context the query does not have |
| 15 | Why was I unable to do a transfer? | declined_transfer | failed_transfer (0.91) | auto | "I was unable to transfer money from my account." (0.75): failed_transfer | B. "Declined" vs "failed" is a back-office distinction, not one customers make |
| 16 | Why didn`t my topup go through? | top_up_failed | top_up_reverted (0.89) | auto | "Tell me why my topup wouldn't go through?" (0.75): top_up_failed | **E. Tokenisation.** The backtick in "didn`t" breaks the word n-gram; only the char n-grams see it |
| 17 | My cash withdrawal was partly declined | wrong_amount_of_cash_received | declined_cash_withdrawal (0.93) | auto | "My cash withdrawal was declined. Why?" (0.84): declined_cash_withdrawal | C-like. "partly" changes the meaning but adds little weight |
| 18 | I was double charged, and the second charge is showing as "pending"... (34 words) | pending_card_payment | transaction_charged_twice (0.97) | auto | long double-charge query (0.54): transaction_charged_twice | **F. Several issues in one message.** One label cannot describe it |
| 19 | I wasn't charged the correct amount for an item I purchased, how can I fix this? | request_refund | card_payment_wrong_exchange_rate (0.90) | auto | "I wasn't charged the correct exchange rate for an item I purchased." (0.77): card_payment_wrong_exchange_rate | Surface overlap with a training query that has a different meaning (amount vs exchange rate) |
| 20 | Is a copy of the police report necessary for completing the report process? | lost_or_stolen_card | transaction_charged_twice (0.06) | hand-off | - | Vocabulary not seen with this intent. Correctly unsure, so it goes to a person |

## What the hypotheses suggest, and what was tried

| Hypothesis | Share of the 20 | Tried | Result |
|---|---|---|---|
| A. Conflicting or doubtful labels (near-identical training query with the other label) | 5-6 | Measured near-duplicates between train and test (cosine ≥ 0.97) and reported macro-F1 and the hand-off metrics with them removed | 2.3 % of near-duplicates have a different label from their training copy. Removing all near-duplicates lowers macro-F1 from 0.915 to 0.908 (README table). Not fixed: relabelling would mean changing the benchmark |
| B. Overlapping intents | 7-8 | Confidence threshold chosen by cost | Mostly not fixable by the model. 70 % of errors stay inside the right queue, so the cost is a wrong sub-intent, not a wrong team |
| C. Negation / modifiers ("non-virtual", "partly") | 4 | Word bigrams (catch "non virtual" only as a pair). See the ablation in the README | Not solved. TF-IDF has no notion of scope. Tested DistilBERT (5 seeds) on the queries with a negation word (README, "Negation check"): slightly higher accuracy, not significant (McNemar), and it fails #6, #7 and #17 in every seed. Contextual embeddings alone do not fix this on 10k training queries |
| D. Missing information | 3 | Hand-off threshold (0.52, chosen on out-of-fold training predictions) | Only some of these reach a person. Some are confident and wrong (#10, #14). A clarifying question would be the right product fix |
| E. Typos / odd characters | 2 | Character 2-5-grams next to word n-grams | Behavioural tests: 90 % [87, 93] of predictions survive a random typo (README). Word-only features lose 0.022 macro-F1 (p 0.002); char-only is not significantly worse (-0.005, p 0.14) |
| F. Several issues in one message | 1 | Nothing | Needs a multi-label design. Out of scope for a single-intent benchmark |

Also tried:
- a LinearSVC in place of logistic regression;
- a fine-tuned DistilBERT (5 seeds, Colab T4).

Neither differs detectably from the shipped model (paired bootstrap and McNemar, README; for DistilBERT, none of the 5 seeds). That is not proof they are equal. The simpler, faster, natively
probabilistic model was kept.

## What I would do next with a real bank's data

1. Review the conflicting near-duplicate labels with the operations team. Merge or clarify the sibling intents that
   staff can't tell apart either (declined vs failed transfer, verify vs why-verify identity).
2. Add a "clarify" action for short or under-specified messages (#10, #14) next to the hand-off.
3. Negation needs data, not just a bigger model. DistilBERT did not fix it (see above). Collect or write labelled
   contrast pairs ("virtual card" / "non-virtual card"), and add them as CheckList tests before retraining.
