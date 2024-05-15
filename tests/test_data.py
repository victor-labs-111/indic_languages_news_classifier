import re

import pandas as pd
import pytest

from indicclf.data import load_split, normalise, training_pool
from indicclf.labels import common_subset, to_common
from indicclf.tfidf import whitespace_tokens


def test_normalise_whitespace_and_nfc():
    # 'क' + nukta (U+093C) composes to 'क़' (U+0958)? NFC keeps U+0958 decomposed
    # by design, so just check whitespace + idempotence here
    t = "  दिल्ली   में\nबारिश  "
    assert normalise(t) == "दिल्ली में बारिश"
    assert normalise(normalise(t)) == normalise(t)


def test_default_regex_breaks_hindi_words():
    # the reason tfidf.py doesn't use sklearn's default token_pattern
    assert re.findall(r"(?u)\b\w\w+\b", "दिल्ली") != ["दिल्ली"]
    assert whitespace_tokens("दिल्ली में, बारिश।") == ["दिल्ली", "में", "बारिश"]
    assert whitespace_tokens("சென்னை: மழை") == ["சென்னை", "மழை"]


@pytest.fixture
def fake_data(tmp_path):
    d = tmp_path / "bbca.hi"
    d.mkdir()
    train = pd.DataFrame({"label": ["india", "sport", "india", "sport"],
                          "text": ["एक", "दो", "एक", "तीन  "]})
    test = pd.DataFrame({"label": ["sport"], "text": ["तीन"]})
    train.to_parquet(d / "train-00000-of-00001.parquet")
    test.to_parquet(d / "test-00000-of-00001.parquet")
    return tmp_path


def test_ids_are_stable(fake_data):
    df = load_split("hi", "train", fake_data)
    assert list(df["id"]) == ["hi-train-00000", "hi-train-00001", "hi-train-00002", "hi-train-00003"]


def test_pool_removes_test_overlap_and_repeats(fake_data):
    pool, audit = training_pool("hi", fake_data)
    assert list(pool["id"]) == ["hi-train-00000", "hi-train-00001"]
    assert audit["train_rows_also_in_test"] == 1  # "तीन  " == "तीन" after normalising
    assert audit["train_repeated_rows_dropped"] == 1


def test_unknown_split(fake_data):
    with pytest.raises(ValueError):
        load_split("hi", "validation", fake_data)
    with pytest.raises(ValueError):
        load_split("bn", "train", fake_data)


def test_common_mapping():
    assert to_common("ta", "tamil-cinema") == "entertainment"
    assert to_common("ta", "spirituality") is None
    df = pd.DataFrame({"label": ["india", "business", "entertainment"]})
    assert list(common_subset(df, "hi")["common"]) == ["business", "entertainment"]
