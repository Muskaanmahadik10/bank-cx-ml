from bankcx.data import CHURN_COLUMNS, SOURCES, read_arff_rows, sha256
from bankcx.routing.queues import HUMAN_QUEUE, INTENT_TO_QUEUE, QUEUES, queue_for

ARFF = """% comment
@RELATION test
@ATTRIBUTE RowNumber INTEGER
@DATA
1,15634602,Hargrave,619,France,Female,42,2,0.0,1,1,1,101348.88,1
2,15647311,'O''Brien, Jr',608,Spain,Female,41,1,83807.86,1,0,1,112542.58,0
"""


def test_arff_reader_parses_rows_and_quoted_names():
    df = read_arff_rows(ARFF, CHURN_COLUMNS)
    assert len(df) == 2
    assert list(df.columns) == CHURN_COLUMNS
    assert df.loc[0, "Geography"] == "France"
    assert df.loc[1, "Exited"] == 0
    assert df.loc[1, "Balance"] == 83807.86


def test_every_source_is_pinned_by_checksum():
    for url, digest in SOURCES.values():
        assert url.startswith("https://")
        assert len(digest) == 64


def test_sha256(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes(b"abc")
    assert sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_all_77_intents_map_to_exactly_one_of_7_queues():
    all_intents = [i for intents in QUEUES.values() for i in intents]
    assert len(all_intents) == 77
    assert len(set(all_intents)) == 77
    assert len(QUEUES) == 7
    assert queue_for("card_arrival") == "cards"
    assert queue_for("not_an_intent") == HUMAN_QUEUE
    assert set(INTENT_TO_QUEUE.values()) == set(QUEUES)
