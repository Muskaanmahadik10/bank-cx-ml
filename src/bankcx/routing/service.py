"""Turn a probabilistic intent model into routing decisions (intent, queue, confidence, hand-off)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from bankcx.routing.queues import HUMAN_QUEUE, queue_for


class ProbaModel(Protocol):
    classes_: np.ndarray

    def predict_proba(self, texts) -> np.ndarray: ...


@dataclass
class RoutingService:
    model: ProbaModel
    threshold: float
    name: str = "tfidf_linear_svc"

    @property
    def labels(self) -> list[str]:
        return [str(c) for c in self.model.classes_]

    def route(self, texts: list[str], top_k: int = 3) -> list[dict]:
        if not texts:
            return []
        proba = np.asarray(self.model.predict_proba(list(texts)))
        labels = np.asarray(self.labels)
        out = []
        for row in proba:
            order = np.argsort(row)[::-1][:top_k]
            intent, conf = str(labels[order[0]]), float(row[order[0]])
            handoff = conf < self.threshold
            out.append(
                {
                    "intent": intent,
                    "confidence": round(conf, 4),
                    "suggested_queue": queue_for(intent),
                    "route_to": HUMAN_QUEUE if handoff else queue_for(intent),
                    "handoff_to_human": bool(handoff),
                    "top_intents": [
                        {"intent": str(labels[j]), "confidence": round(float(row[j]), 4)} for j in order
                    ],
                }
            )
        return out
