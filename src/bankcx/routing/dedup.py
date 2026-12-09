"""Train/test near-duplicate detection for Banking77 (the AI4Bharat benchmark-dedup idea).

Texts are normalised (lower case, punctuation removed, spaces collapsed) and compared with character
3-5-gram TF-IDF cosine similarity. A test query counts as a near-duplicate if its most similar training
query scores at least `NEAR_DUP_COSINE`. The 0.97 cut was set by reading sampled pairs: at >= 0.97 the
pairs differ by an article, a pronoun or punctuation ("How do I link a new card?" vs "How do I link my
new card?"); between 0.90 and 0.95 they are genuine paraphrases, which a model *should* generalise to.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

NEAR_DUP_COSINE = 0.97


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()


def nearest_train_similarity(train_texts, test_texts) -> tuple[np.ndarray, np.ndarray]:
    """For every test text: cosine similarity to, and index of, its closest training text."""
    tr = [normalise(t) for t in train_texts]
    te = [normalise(t) for t in test_texts]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(tr)
    sim = vec.transform(te) @ vec.transform(tr).T
    best = np.asarray(sim.argmax(axis=1)).ravel()
    return sim.max(axis=1).toarray().ravel(), best


def dedup_report(train: pd.DataFrame, test: pd.DataFrame, cut: float = NEAR_DUP_COSINE) -> tuple[np.ndarray, dict]:
    """Boolean mask of test rows to KEEP, plus counts for the dataset card."""
    sim, best = nearest_train_similarity(train.text, test.text)
    exact = test.text.map(normalise).isin(set(train.text.map(normalise))).to_numpy()
    near = sim >= cut
    label_agree = test.intent.to_numpy()[near] == train.intent.to_numpy()[best[near]]
    info = {
        "cosine_cut": cut,
        "test_rows": int(len(test)),
        "exact_duplicates_after_normalisation": int(exact.sum()),
        "near_duplicates": int(near.sum()),
        "near_duplicate_share": float(near.mean()),
        "near_duplicates_with_same_label": float(label_agree.mean()) if near.any() else float("nan"),
        "deduplicated_test_rows": int((~near).sum()),
        "duplicates_within_train": int(train.text.map(normalise).duplicated().sum()),
    }
    return ~near, info
