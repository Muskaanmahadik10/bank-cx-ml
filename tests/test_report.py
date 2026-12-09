import pytest

from bankcx import report
from bankcx.churn import train as ct
from bankcx.routing import baseline
from tests.conftest import CAMPAIGN, CHURN_CFG, make_text_df


def test_marker_replacement_keeps_surrounding_text():
    text = "intro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\noutro"
    new = report._replace(text, "RESULTS", "new table")
    assert new == "intro\n<!-- RESULTS:START -->\nnew table\n<!-- RESULTS:END -->\noutro"
    with pytest.raises(SystemExit):
        report._replace("no markers", "RESULTS", "x")


def test_tables_are_built_from_metrics(text_df, churn_df, tmp_path, isolated_outputs, monkeypatch):
    baseline.train({"seed": 0, "cv_folds": 3, "svc_c_grid": [1.0], "target_automated_accuracy": 0.9},
                   train_df=text_df, test_df=make_text_df(1, 1), model_path=tmp_path / "r.joblib", verbose=False)
    ct.train(CHURN_CFG, CAMPAIGN, df=churn_df, model_path=tmp_path / "c.joblib", make_plots=False, verbose=False)
    results, keyfig, card = report.build()
    assert "| TF-IDF + LinearSVC |" in results
    assert "| DistilBERT" not in results  # optional run absent -> no row, nothing invented
    assert "**(shipped)**" in results
    assert "Break-even save rate" in results
    assert "Message routing" in keyfig and "Campaign value" in keyfig
    assert "Gender (not a model input)" in card

    # --check passes on freshly written docs and fails on stale ones
    for name, tag in (("README.md", "RESULTS"), ("CLIENT_REPORT.md", "KEYFIGURES"), ("MODEL_CARD.md", "CARDMETRICS")):
        (tmp_path / name).write_text(f"x\n<!-- {tag}:START -->\nstale\n<!-- {tag}:END -->\n", encoding="utf-8")
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.main(check=True) == 1
    assert report.main(check=False) == 0
    assert report.main(check=True) == 0
    assert (isolated_outputs / "figures" / "routing_coverage_accuracy.png").exists()
