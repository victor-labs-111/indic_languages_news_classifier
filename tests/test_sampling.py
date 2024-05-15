import pandas as pd
import pytest

from indicclf.sampling import class_quotas, ids_digest, sample_ids


@pytest.fixture
def pool():
    labels = ["big"] * 80 + ["mid"] * 15 + ["tiny"] * 3 + ["one"] * 1
    return pd.DataFrame({"id": [f"hi-train-{i:05d}" for i in range(len(labels))], "label": labels})


def test_quotas_sum_to_budget():
    q = class_quotas({"a": 80, "b": 15, "c": 3, "d": 1}, 20)
    assert sum(q.values()) == 20
    assert all(v >= 1 for v in q.values())


def test_quotas_too_small_for_floor():
    q = class_quotas({"a": 80, "b": 15, "c": 3, "d": 1}, 3)
    assert sum(q.values()) == 3


def test_quota_never_exceeds_available():
    q = class_quotas({"a": 5, "b": 1}, 6)
    assert q == {"a": 5, "b": 1}


def test_same_seed_same_ids(pool):
    a = sample_ids(pool, 20, seed=1, lang="hi")
    b = sample_ids(pool, 20, seed=1, lang="hi")
    assert a == b
    assert ids_digest(a) == ids_digest(b)


def test_different_seed_or_language_differs(pool):
    base = sample_ids(pool, 20, seed=0, lang="hi")
    assert sample_ids(pool, 20, seed=1, lang="hi") != base
    assert sample_ids(pool, 20, seed=0, lang="ta") != base


def test_every_class_present(pool):
    ids = set(sample_ids(pool, 10, seed=0, lang="hi"))
    assert set(pool[pool["id"].isin(ids)]["label"]) == {"big", "mid", "tiny", "one"}


def test_budget_larger_than_pool(pool):
    assert sample_ids(pool, 10_000, seed=0, lang="hi") == sorted(pool["id"])


def test_bad_budget(pool):
    with pytest.raises(ValueError):
        sample_ids(pool, 0, seed=0, lang="hi")
