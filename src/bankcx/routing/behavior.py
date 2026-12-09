"""CheckList-style behavioural tests for the router (Ribeiro et al., 2020).

* Invariance (INV): a small edit that does not change the meaning should not change the predicted intent.
  Perturbations: one typo, casing, punctuation, contraction / politeness rewrites.
* Minimum functionality (MFT): hand-written messages (not from Banking77) with the intent a bank agent
  would expect. Written for this project before the router's answers on them were looked at.
"""

from __future__ import annotations

import random
import re

import numpy as np

CONTRACTIONS = {
    "can't": "cannot", "cannot": "can't", "isn't": "is not", "hasn't": "has not", "haven't": "have not",
    "didn't": "did not", "doesn't": "does not", "won't": "will not", "i'm": "i am", "it's": "it is",
    "don't": "do not", "wasn't": "was not",
}
POLITE_PREFIX = ["Hi, ", "Hello, ", "Hey there. "]
POLITE_SUFFIX = [" Thanks.", " Thank you!", " Please help."]


def typo(text: str, rng: random.Random) -> str:
    """Swap two adjacent letters inside one word of at least 4 letters."""
    words = text.split()
    idx = [i for i, w in enumerate(words) if len(re.sub(r"[^A-Za-z]", "", w)) >= 4]
    if not idx:
        return text
    i = rng.choice(idx)
    w = words[i]
    letters = [j for j in range(len(w) - 1) if w[j].isalpha() and w[j + 1].isalpha()]
    j = rng.choice(letters)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def casing(text: str, rng: random.Random) -> str:
    return text.lower() if rng.random() < 0.5 else text.upper()


def punctuation(text: str, rng: random.Random) -> str:
    stripped = re.sub(r"[?!.,]+", "", text).strip()
    return stripped if rng.random() < 0.5 else stripped + rng.choice(["?", "!!", " ?", "..."])


def rewrite(text: str, rng: random.Random) -> str:
    """Expand / contract one contraction if present, otherwise add a politeness phrase."""
    low = text.lower()
    for a, b in CONTRACTIONS.items():
        m = re.search(rf"\b{re.escape(a)}\b", low)
        if m:
            return text[: m.start()] + b + text[m.end() :]
    return rng.choice(POLITE_PREFIX) + text if rng.random() < 0.5 else text.rstrip() + rng.choice(POLITE_SUFFIX)


PERTURBATIONS = {"typo": typo, "casing": casing, "punctuation": punctuation, "rewrite": rewrite}

# (message, expected intent). Written by hand for this project; not taken from Banking77.
MFT_CASES = [
    ("I ordered a card ten days ago and it still isn't here", "card_arrival"),
    ("When will my new card be delivered?", "card_delivery_estimate"),
    ("How do I activate the card you sent me?", "activate_my_card"),
    ("My card was stolen on the train this morning", "lost_or_stolen_card"),
    ("I lost my phone and the app is on it", "lost_or_stolen_phone"),
    ("There is a payment on my card that I did not make", "card_payment_not_recognised"),
    ("I think someone has copied my card details", "compromised_card"),
    ("The ATM kept my card", "card_swallowed"),
    ("I typed the wrong PIN too many times and now it's blocked", "pin_blocked"),
    ("How do I change my PIN?", "change_pin"),
    ("Why was I charged twice for the same purchase?", "transaction_charged_twice"),
    ("I asked for a refund but it hasn't appeared yet", "Refund_not_showing_up"),
    ("The cash machine gave me less money than I asked for", "wrong_amount_of_cash_received"),
    ("Why did I pay a fee for withdrawing cash?", "cash_withdrawal_charge"),
    ("My transfer to my landlord hasn't arrived", "transfer_not_received_by_recipient"),
    ("How long does a bank transfer usually take?", "transfer_timing"),
    ("Can I cancel the transfer I just made?", "cancel_transfer"),
    ("Why is there a fee on my transfer?", "transfer_fee_charged"),
    ("My top-up failed", "top_up_failed"),
    ("What is the maximum I can top up?", "top_up_limits"),
    ("Can I top up with cash?", "top_up_by_cash_or_cheque"),
    ("What exchange rate do you use?", "exchange_rate"),
    ("Which currencies can I hold in my account?", "fiat_currency_support"),
    ("I want to close my account", "terminate_account"),
    ("I forgot my passcode for the app", "passcode_forgotten"),
    ("How old do I have to be to open an account?", "age_limit"),
    ("I need to change my address", "edit_personal_details"),
    ("Why do you need to verify my identity?", "why_verify_identity"),
    ("Can I use Apple Pay with this card?", "apple_pay_or_google_pay"),
    ("How do I get a virtual card?", "getting_virtual_card"),
]


def invariance(predict, texts, n_per_type: int = 300, seed: int = 7) -> dict:
    """Share of queries whose predicted intent is unchanged by each perturbation (bootstrap CIs added by caller)."""
    rng_sample = np.random.default_rng(seed)
    texts = list(texts)
    sample = [texts[i] for i in rng_sample.choice(len(texts), size=min(n_per_type, len(texts)), replace=False)]
    base = np.asarray(predict(sample))
    out = {}
    for name, fn in PERTURBATIONS.items():
        rng = random.Random(seed)
        edited = [fn(t, rng) for t in sample]
        new = np.asarray(predict(edited))
        same = base == new
        flips = [{"original": o, "edited": e, "before": str(b), "after": str(a)}
                 for o, e, b, a, s in zip(sample, edited, base, new, same, strict=True) if not s][:5]
        out[name] = {"unchanged": same.astype(int).tolist(), "examples_of_flips": flips}
    return out


def minimum_functionality(predict) -> dict:
    texts, expected = zip(*MFT_CASES, strict=True)
    got = np.asarray(predict(list(texts)))
    ok = got == np.asarray(expected)
    return {
        "n": len(ok),
        "passed": int(ok.sum()),
        "pass_rate": float(ok.mean()),
        "failures": [{"message": t, "expected": e, "got": str(g)} for t, e, g, k in zip(texts, expected, got, ok, strict=True) if not k],
    }
