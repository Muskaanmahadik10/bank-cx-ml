"""Optional DistilBERT rung of the routing ladder. Meant for a GPU (Colab T4: notebooks/finetune_colab.ipynb);
on the 2-core laptop CPU used for this project one epoch takes roughly 40 minutes, so it is not run locally.

Needs the extra dependencies: `pip install -r requirements-transformer.txt`.

Protocol (same as the TF-IDF router): 90 % of the official training split is used for fine-tuning, a
stratified 10 % validation slice picks the best epoch AND the cost-minimising hand-off threshold, and the
official test split is scored once per seed. Several seeds -> mean +/- std; per-seed test predictions are
written so the local report can run paired tests against the TF-IDF model.

Outputs: results/routing_distilbert.json, reports/predictions/routing_distilbert_seed<k>_test.csv,
models/router_distilbert/ (the seed with the best validation macro-F1).
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from bankcx import config
from bankcx.data import load_banking77
from bankcx.paths import METRICS, MODELS, REPORTS
from bankcx.routing import evaluate as ev

MODEL_DIR = MODELS / "router_distilbert"
NAME = "distilbert"


class TransformerIntentModel:
    """sklearn-like wrapper (classes_, predict_proba) so RoutingService can serve it."""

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


def _hardware(torch) -> str:
    if torch.cuda.is_available():
        return f"GPU: {torch.cuda.get_device_name(0)}"
    import platform

    return f"CPU: {platform.processor() or platform.machine()}"


def _train_one(seed: int, cfg: dict, costs: dict, fit_df, val_df, test_df, labels, device, verbose: bool):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    l2i = {lab: i for i, lab in enumerate(labels)}
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["base_model"], num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i
    ).to(device)

    def collate(batch):
        texts, ys = zip(*batch, strict=True)
        enc = tok(list(texts), truncation=True, max_length=cfg["max_length"], padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(ys)
        return enc

    pairs: Any = list(zip(fit_df.text, fit_df.intent.map(l2i), strict=True))  # a list works as a map-style dataset
    loader: DataLoader = DataLoader(pairs, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate,
                                    generator=torch.Generator().manual_seed(seed))
    steps = cfg["epochs"] * len(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, math.ceil(cfg["warmup_share"] * steps), steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def predict(texts):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 128):
                enc = tok(list(texts[i : i + 128]), truncation=True, max_length=cfg["max_length"], padding=True,
                          return_tensors="pt").to(device)
                with torch.autocast(device.type, enabled=use_amp):
                    logits = model(**enc).logits
                out.append(torch.softmax(logits.float(), -1).cpu().numpy())
        model.train()
        return np.concatenate(out)

    t0 = time.time()
    history, best_state, best_f1 = [], None, -1.0
    model.train()
    for epoch in range(1, cfg["epochs"] + 1):
        for batch in loader:
            batch = batch.to(device)
            with torch.autocast(device.type, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()
        vp = predict(val_df.text.to_numpy())
        s = ev.classification_summary(val_df.intent, np.array(labels)[vp.argmax(1)])
        history.append({"epoch": epoch, "val_macro_f1": s["macro_f1"], "elapsed_seconds": round(time.time() - t0, 1)})
        if verbose:
            print(f"  seed {seed} epoch {epoch}: val macro-F1 {s['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if s["macro_f1"] > best_f1:
            best_f1 = s["macro_f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    vp = predict(val_df.text.to_numpy())
    threshold = ev.pick_threshold_cost(vp.max(1), np.array(labels)[vp.argmax(1)] == val_df.intent.to_numpy(), costs)
    tp = predict(test_df.text.to_numpy())
    return model, tok, history, threshold, tp, round(time.time() - t0, 1), best_f1


def train(cfg: dict | None = None, seeds: list[int] | None = None, smoke: bool = False, out_root: Path | None = None,
          verbose: bool = True) -> dict:
    import torch

    cfg = dict(cfg or config.load("transformer"))
    costs = config.load("costs")
    seeds = seeds if seeds is not None else ([0] if smoke else list(cfg["seeds"]))  # smoke: one seed is enough
    metrics_dir = (out_root / "results") if out_root else METRICS
    pred_dir = (out_root / "predictions") if out_root else REPORTS / "predictions"
    model_dir = (out_root / "model") if out_root else MODEL_DIR
    for d in (metrics_dir, pred_dir):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(cfg["cpu_threads"])
    train_df, test_df = load_banking77()
    if smoke:  # code-path check only: tiny data, 1 epoch, results go to out_root
        train_df = train_df.groupby("intent").head(8).reset_index(drop=True)
        test_df = test_df.groupby("intent").head(2).reset_index(drop=True)
        cfg.update(epochs=1, batch_size=16)
    # a stratified split needs at least one validation row per intent (matters only for the tiny smoke data)
    val_rows = max(int(round(cfg["val_share"] * len(train_df))), train_df.intent.nunique())
    fit_df, val_df = train_test_split(train_df, test_size=val_rows, stratify=train_df.intent,
                                      random_state=cfg["split_seed"])
    labels = sorted(train_df.intent.unique())

    per_seed, best = [], None
    for seed in seeds:
        model, tok, history, threshold, tp, secs, val_f1 = _train_one(seed, cfg, costs, fit_df, val_df, test_df, labels,
                                                                      device, verbose)
        pred = np.array(labels)[tp.argmax(1)]
        summary = ev.classification_summary(test_df.intent, pred)
        pd.DataFrame({"intent": test_df.intent, "predicted": pred, "confidence": np.round(tp.max(1), 4)}).to_csv(
            pred_dir / f"routing_distilbert_seed{seed}_test.csv", index=False)
        per_seed.append({"seed": seed, "test": summary, "threshold": threshold, "best_val_macro_f1": val_f1,
                         "history": history, "train_seconds": secs})
        if best is None or val_f1 > best[0]:
            best = (val_f1, seed, model, tok, threshold)
        if verbose:
            print(f"  seed {seed}: test macro-F1 {summary['macro_f1']:.4f}", flush=True)

    assert best is not None
    _, best_seed, model, tok, threshold = best
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    (model_dir / "routing.json").write_text(json.dumps({"threshold": threshold, "seed": best_seed}), encoding="utf-8")
    f1s = [r["test"]["macro_f1"] for r in per_seed]
    out = {
        "name": NAME, "smoke": smoke, "hardware": _hardware(torch), "settings": cfg, "seeds": seeds,
        "per_seed": per_seed,
        "test_macro_f1_mean": float(np.mean(f1s)), "test_macro_f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
        "threshold": threshold, "served_seed": best_seed,  # threshold of the served seed
        "train_seconds_per_seed": [r["train_seconds"] for r in per_seed],
        "threshold_source": "10 % validation slice of the training split, cost-minimising (configs/costs.toml)",
    }
    (metrics_dir / "routing_distilbert.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def load_service():
    from bankcx.routing.service import RoutingService

    threshold = json.loads((MODEL_DIR / "routing.json").read_text(encoding="utf-8"))["threshold"]
    return RoutingService(TransformerIntentModel(MODEL_DIR), threshold, NAME)
