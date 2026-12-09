"""Download and load the two public datasets.

* Banking77 (PolyAI, CC BY 4.0): 13,083 customer-service queries labelled with 77 intents.
  Source: https://github.com/PolyAI-LDN/task-specific-datasets (same data as Hugging Face `PolyAI/banking77`).
* Churn for Bank Customers (OpenML id 43390, listed as CC0: Public Domain): 10,000 bank customers
  with a binary `Exited` label. Source: https://www.openml.org/d/43390

Files are checked against SHA-256 hashes so every run uses the same bytes.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
from pathlib import Path

import pandas as pd

from bankcx.paths import DATA_RAW
from bankcx.schema import check_banking77, check_churn, validate

SOURCES = {
    "banking77_train.csv": (
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
        "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    ),
    "banking77_test.csv": (
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
        "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    ),
    "bank_churn.arff": (
        "https://openml.org/data/v1/download/22102215/Churn-for-Bank-Customers.arff",
        "0d103266beb51581ba7d960f0e554933b0a71dff684159cc19c2394dbe71fe5a",
    ),
}

CHURN_COLUMNS = [
    "RowNumber", "CustomerId", "Surname", "CreditScore", "Geography", "Gender", "Age", "Tenure",
    "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary", "Exited",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_dir: Path = DATA_RAW, force: bool = False) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in SOURCES.items():
        target = raw_dir / name
        if target.exists() and not force and sha256(target) == digest:
            print(f"ok       {name}")
            continue
        print(f"download {name}")
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https URLs)
            target.write_bytes(r.read())
        got = sha256(target)
        if got != digest:
            raise RuntimeError(f"{name}: checksum mismatch ({got}); the upstream file has changed")


def load_banking77(raw_dir: Path = DATA_RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) frames with columns `text` and `intent`."""
    out = []
    for split in ("train", "test"):
        df = pd.read_csv(raw_dir / f"banking77_{split}.csv")
        df = df.rename(columns={"category": "intent"})[["text", "intent"]]
        validate(check_banking77(df), f"banking77 {split}")
        out.append(df)
    return out[0], out[1]


def read_arff_rows(text: str, columns: list[str]) -> pd.DataFrame:
    """Minimal ARFF reader for this file (numeric + nominal attributes, no sparse rows)."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip().lower() == "@data") + 1
    body = "\n".join(ln for ln in lines[start:] if ln.strip() and not ln.startswith("%"))
    df = pd.read_csv(io.StringIO(body), header=None, names=columns, quotechar="'", skipinitialspace=True)
    return df


def load_churn_raw(raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Full table including identifiers (used only by the leakage audit), schema-checked."""
    df = read_arff_rows((raw_dir / "bank_churn.arff").read_text(encoding="utf-8"), CHURN_COLUMNS)
    validate(check_churn(df), "bank churn")
    return df


def load_churn(raw_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Return the churn table without the row number, customer id and surname columns."""
    return load_churn_raw(raw_dir).drop(columns=["RowNumber", "CustomerId", "Surname"])
