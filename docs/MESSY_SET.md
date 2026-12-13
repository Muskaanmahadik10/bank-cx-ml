# Data card: messy-message stress set

`data/messy/messy_messages.csv`, 52 rows. Scored by `python -m bankcx messy-check`, results in
`results/routing_messy.json` and the README ("Messy messages").

## Why it exists

Banking77 queries are clean, single-request English sentences. A real bank inbox is not. This set asks one
question: **does the confidence-based hand-off still protect customers when the messages get messy?** It is a
stress test, not a benchmark.

## What it is, honestly

- **Self-written.** I wrote these 52 messages for this project, with help from an AI assistant. They are not
  customer messages, and they are not a random sample of anything.
- **Small.** 52 rows, 6 to 12 per category. Confidence intervals are wide; per-category numbers are anecdotes.
- **Labelled before scoring.** The acceptable intents were written into the CSV before the router was run on it,
  and were not changed after seeing the predictions.
- **One author's view of each dialect.** The regional phrasing is my approximation of common patterns, not
  checked by native speakers of each variety.

## Columns

| Column | Meaning |
|---|---|
| `id` | 1 to 52 |
| `category` | `typo`, `multi_intent`, `out_of_scope`, `singlish`, `indian_english`, `taiwan_english` |
| `text` | The message |
| `acceptable_intents` | Banking77 intents that count as a correct route, separated by `\|`. Empty for out-of-scope |

## Categories and labelling rules

| Category | n | What it tests | Rule |
|---|---|---|---|
| Typos | 12 | Misspellings, missing apostrophes, "u", "pls" | One intent, sometimes two near-synonyms (`card_arrival` / `card_delivery_estimate`) |
| Two requests in one message | 12 | "My card was stolen, also how long until a new one arrives?" | Either request counts as a correct route: one queue can take the first and pass the second on. The router has no multi-label output |
| Out of scope | 10 | Mortgages, loans, app crashes, complaints, "hello??" | No Banking77 intent fits, so the only right action is a hand-off. Any automatic route is counted wrong |
| Singlish | 6 | "leh", "liao", "kena", "cannot ... one" | Same as typos |
| Indian English | 6 | "do the needful", "please revert", "KYC" | Same as typos |
| Taiwan English | 6 | "how to do?", "is it support?", dropped verb forms | Same as typos |

## How it is scored

With the shipped router and threshold (`configs/routing.toml`):

- **Hand-off rate**: share of messages with top confidence below the threshold.
- **Accuracy when routed automatically**: of the messages not handed off, the share whose predicted intent is in
  `acceptable_intents`.
- 95 % bootstrap CIs over the 52 messages (1,000 resamples, seed 2026), the same as the main results.

## What it showed (details in `results/routing_messy.json`)

- The hand-off rate rises from about 9 % on Banking77 to about a third, which is the intended behaviour: the model
  is less sure, so a person sees more messages. This is 52 messages I wrote, chosen to be hard, so the third is
  not an estimate of the hand-off rate on a real inbox.
- 8 of 10 out-of-scope messages were handed off. The two that were not: "Your app keeps crashing on my Android
  phone" (sent to `lost_or_stolen_phone`, because of "phone") and "Can you increase my credit limit?" (sent to
  `top_up_limits`, because of "limit"). Both show the model has no "none of the above" class.
- Confident mistakes on typos: "chnage my pin numbr" went to `get_physical_card` and "aktivate the new card" to
  `card_linking`. Character n-grams help with typos, but not when the misspelt word is the key one.
- Two-request messages are mostly routed to one of the two requests, which is acceptable for triage but means the
  second request needs the agent to notice it.

## What I would do with real data

Replace this set with a labelled sample of real inbox messages (stratified by channel and language), add an
explicit out-of-scope class trained on real off-topic messages, and re-tune the threshold on that sample.
