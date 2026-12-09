"""Optional: fine-tune DistilBERT on Banking77 (CPU-feasible, about an hour on 4 cores).

Needs the extra dependencies: `pip install -r requirements-transformer.txt`.
Run: `python -m bankcx train-transformer` (settings in configs/transformer.toml).

Protocol: 90 % of the official training split is used for fine-tuning, 10 % (stratified) is the
validation slice that picks the best epoch AND the hand-off threshold. The official test split is
scored once at the end, exactly like the TF-IDF baseline.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from bankcx import config
from bankcx.data import load_banking77
from bankcx.paths import MODELS, ensure_dirs
from bankcx.routing import evaluate as ev

MODEL_DIR = MODELS / "router_distilbert"
NAME = "distilbert"


class TransformerIntentModel:
    """sklearn-like wrapper (classes_, predict_proba) so RoutingService can use it."""

    def __init__(self, model_dir: Path = MODEL_DIR, batch_size: int = 64, max_length: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        id2label = self.model.config.id2label
        self.classes_ = np.array([id2label[i] for i in range(len(id2label))])
        self.batch_size, self.max_length = batch_size, max_length

    def predict_proba(self, texts) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tokenizer(list(texts[i : i + self.batch_size]), truncation=True,
                                     max_length=self.max_length, padding=True, return_tensors="pt")
                out.append(self.torch.softmax(self.model(**enc).logits, -1).numpy())
        return np.concatenate(out)


def train(cfg: dict | None = None, verbose: bool = True) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from bankcx.routing.baseline import write_routing_metrics

    cfg = cfg or config.load("transformer")
    ensure_dirs()
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["cpu_threads"])

    train_df, test_df = load_banking77()
    fit_df, val_df = train_test_split(train_df, test_size=cfg["val_share"], stratify=train_df.intent, random_state=seed)
    labels = sorted(train_df.intent.unique())
    l2i = {lab: i for i, lab in enumerate(labels)}

    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["base_model"], num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i
    )

    def collate(batch):
        texts, ys = zip(*batch, strict=True)
        enc = tok(list(texts), truncation=True, max_length=cfg["max_length"], padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(ys)
        return enc

    fit_pairs = list(zip(fit_df.text, fit_df.intent.map(l2i), strict=True))
    loader = DataLoader(fit_pairs, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    steps = cfg["epochs"] * len(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, math.ceil(cfg["warmup_share"] * steps), steps)

    def predict(texts):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 128):
                enc = tok(list(texts[i : i + 128]), truncation=True, max_length=cfg["max_length"], padding=True,
                          return_tensors="pt")
                out.append(torch.softmax(model(**enc).logits, -1).numpy())
        model.train()
        return np.concatenate(out)

    t0 = time.time()
    history, best_state, best_f1 = [], None, -1.0
    model.train()
    for epoch in range(1, cfg["epochs"] + 1):
        for step, batch in enumerate(loader, 1):
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            if verbose and step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(loader)} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
        vp = predict(val_df.text.to_numpy())
        vpred = np.array(labels)[vp.argmax(1)]
        s = ev.classification_summary(val_df.intent, vpred)
        history.append({"epoch": epoch, "val_macro_f1": s["macro_f1"], "val_accuracy": s["accuracy"],
                        "elapsed_seconds": round(time.time() - t0, 1)})
        if verbose:
            print(f"  epoch {epoch}: val macro-F1 {s['macro_f1']:.4f}", flush=True)
        if s["macro_f1"] > best_f1:
            best_f1 = s["macro_f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    vp = predict(val_df.text.to_numpy())
    vpred = np.array(labels)[vp.argmax(1)]
    threshold = ev.pick_threshold(vp.max(1), vpred == val_df.intent.to_numpy(), cfg["target_automated_accuracy"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)
    (MODEL_DIR / "routing.json").write_text(json.dumps({"threshold": threshold}), encoding="utf-8")

    tp = predict(test_df.text.to_numpy())
    pred = np.array(labels)[tp.argmax(1)]
    extra = {
        "model": f"{cfg['base_model']} fine-tuned, {cfg['epochs']} epochs (best epoch by validation macro-F1), CPU",
        "history": history,
        "best_epoch": int(max(history, key=lambda h: h["val_macro_f1"])["epoch"]),
        "train_size": int(len(fit_df)),
        "val_size": int(len(val_df)),
        "train_seconds": round(time.time() - t0, 1),
        "threshold_source": "10 % validation slice of the training split",
        "settings": cfg,
    }
    out = write_routing_metrics(NAME, test_df.intent, pred, tp.max(1), threshold, extra)
    if verbose:
        print(f"  test macro-F1 {out['test']['macro_f1']:.4f}, accuracy {out['test']['accuracy']:.4f}")
    return out


def load_service():
    from bankcx.routing.service import RoutingService

    threshold = json.loads((MODEL_DIR / "routing.json").read_text(encoding="utf-8"))["threshold"]
    return RoutingService(TransformerIntentModel(MODEL_DIR), threshold, NAME)
