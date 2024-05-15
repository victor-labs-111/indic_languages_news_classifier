"""Budget sampling. The same (language, budget, seed) always gives the same ids,
whatever model is going to be trained on them.

Stratified by label with largest-remainder rounding, and at least one example
of every class when the budget allows it (otherwise rare Hindi classes like
'learningenglish' would vanish from every 100-example sample).
"""
import hashlib

import numpy as np

LANG_CODE = {"hi": 1, "ta": 2}


def class_quotas(counts, budget):
    """counts: dict label -> available rows. Returns dict label -> rows to take."""
    labels = sorted(counts)
    total = sum(counts.values())
    if budget >= total:
        return dict(counts)
    floor_one = budget >= len(labels)
    quota = {l: (1 if floor_one and counts[l] > 0 else 0) for l in labels}
    left = budget - sum(quota.values())
    avail = {l: counts[l] - quota[l] for l in labels}
    avail_total = sum(avail.values())
    raw = {l: left * avail[l] / avail_total for l in labels}
    extra = {l: int(np.floor(raw[l])) for l in labels}
    rest = left - sum(extra.values())
    # largest remainders first, label name breaks ties so it's deterministic
    order = sorted(labels, key=lambda l: (-(raw[l] - extra[l]), l))
    for l in order[:rest]:
        extra[l] += 1
    return {l: quota[l] + extra[l] for l in labels}


def sample_ids(pool, budget, seed, lang):
    """pool: DataFrame with id and label columns. Returns sorted list of ids."""
    if budget <= 0:
        raise ValueError("budget must be positive")
    if budget >= len(pool):
        return sorted(pool["id"])
    rng = np.random.default_rng([seed, budget, LANG_CODE[lang]])
    counts = pool["label"].value_counts().to_dict()
    quotas = class_quotas(counts, budget)
    chosen = []
    for label in sorted(quotas):
        ids = sorted(pool.loc[pool["label"] == label, "id"])
        chosen += list(rng.choice(ids, size=quotas[label], replace=False))
    return sorted(chosen)


def ids_digest(ids):
    """short fingerprint of a sample, stored with every run"""
    return hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest()[:16]
