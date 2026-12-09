"""Data contract: schema checks on the fixtures always, and on the real downloaded files when present (CI downloads them)."""

import pandas as pd
import pytest

from bankcx import data
from bankcx.paths import DATA_RAW
from bankcx.schema import SchemaError, check_banking77, check_churn, validate
from tests.conftest import make_churn_df, make_text_df

HAVE_RAW = all((DATA_RAW / name).exists() for name in data.SOURCES)


def test_fixtures_meet_the_contract():
    assert check_churn(make_churn_df()) == []
    assert check_churn(make_churn_df().drop(columns="Exited"), require_target=False) == []
    assert check_banking77(make_text_df()) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.assign(Age=d.Age.where(d.index > 0, 7)), "Age: 1 values outside"),
        (lambda d: d.assign(Geography=d.Geography.where(d.index > 0, "Atlantis")), "unexpected categories"),
        (lambda d: d.assign(Balance=d.Balance.where(d.index > 0, None)), "Balance: 1 missing"),
        (lambda d: d.assign(NumOfProducts=d.NumOfProducts.astype(float).where(d.index > 0, 1.5)), "non-integer"),
        (lambda d: d.drop(columns="Tenure"), "missing columns"),
        (lambda d: d.assign(CustomerId=1), "CustomerId: duplicates"),
    ],
)
def test_churn_contract_catches_bad_rows(change, message):
    problems = check_churn(change(make_churn_df(50)))
    assert any(message in p for p in problems), problems
    with pytest.raises(SchemaError):
        validate(problems, "churn")


def test_banking77_contract_catches_bad_rows():
    df = make_text_df(1)
    assert any("unknown labels" in p for p in check_banking77(df.assign(intent="not_an_intent")))
    assert any("empty" in p for p in check_banking77(df.assign(text=" ")))
    assert any("columns" in p for p in check_banking77(df.rename(columns={"intent": "category"})))


@pytest.mark.skipif(not HAVE_RAW, reason="raw data not downloaded (python -m bankcx download)")
def test_real_files_match_hashes_and_contract():
    for name, (_, digest) in data.SOURCES.items():
        assert data.sha256(DATA_RAW / name) == digest, name
    train, test = data.load_banking77()  # loaders validate; they raise on any violation
    assert (len(train), len(test)) == (10_003, 3_080)
    assert train.intent.nunique() == test.intent.nunique() == 77
    assert (test.intent.value_counts() == 40).all()
    churn = data.load_churn_raw()
    assert churn.shape == (10_000, 14)
    assert churn.Exited.mean() == pytest.approx(0.2037)
    assert isinstance(data.load_churn(), pd.DataFrame)
    assert not {"RowNumber", "CustomerId", "Surname"} & set(data.load_churn().columns)  # identifiers dropped
