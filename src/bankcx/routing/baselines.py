"""Simple rungs of the routing baseline ladder: majority class and a keyword rule."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN = re.compile(r"[a-z]+")


def tokens(text: str) -> set[str]:
    return {t for t in TOKEN.findall(str(text).lower()) if t not in ENGLISH_STOP_WORDS and len(t) > 2}


class MajorityClass:
    """Always predicts the most frequent training intent."""

    def fit(self, texts, intents):
        self.label_ = Counter(intents).most_common(1)[0][0]
        return self

    def predict(self, texts) -> np.ndarray:
        return np.array([self.label_] * len(texts))


class KeywordRule:
    """A keyword list per intent; predict the intent whose keywords appear most often.

    The lists are not hand-written (77 intents is too many to do honestly by hand): for each intent we
    keep the `k` words with the highest smoothed log-odds of appearing in that intent's training queries
    versus all others. Prediction is pure counting, like a rule engine an operations team might maintain.
    Ties go to the intent whose matched keywords have the larger total log-odds; no match -> majority intent.
    """

    def __init__(self, k: int = 6):
        self.k = k

    def fit(self, texts, intents):
        intents = list(intents)
        docs = [tokens(t) for t in texts]
        self.majority_ = Counter(intents).most_common(1)[0][0]
        per_class: dict[str, Counter] = {}
        total: Counter = Counter()
        n_class = Counter(intents)
        for d, c in zip(docs, intents, strict=True):
            per_class.setdefault(c, Counter()).update(d)
            total.update(d)
        n = len(docs)
        self.keywords_: dict[str, dict[str, float]] = {}
        for c, counts in per_class.items():
            scores = {}
            for w, in_c in counts.items():
                out_c = total[w] - in_c
                p_in = (in_c + 1) / (n_class[c] + 2)
                p_out = (out_c + 1) / (n - n_class[c] + 2)
                scores[w] = float(np.log(p_in / (1 - p_in)) - np.log(p_out / (1 - p_out)))
            top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.k]  # ties by word: same lists in every process
            self.keywords_[c] = dict(top)
        return self

    def predict(self, texts) -> np.ndarray:
        out = []
        for t in texts:
            toks = tokens(t)
            best, best_key = self.majority_, (0, 0.0)
            for c, kw in sorted(self.keywords_.items()):
                hits = [kw[w] for w in toks if w in kw]
                key = (len(hits), sum(hits))
                if key > best_key:
                    best, best_key = c, key
            out.append(best)
        return np.array(out)
