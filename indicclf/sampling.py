import numpy as np
import pandas as pd


def class_quotas(counts, budget):
    """how many examples to take per class: proportional, at least 1 per class
    if the budget allows, rounding with largest remainders"""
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
    order = sorted(labels, key=lambda l: (-(raw[l] - extra[l]), l))
    for l in order[:rest]:
        extra[l] += 1
    return {l: quota[l] + extra[l] for l in labels}


def sample_budget(train, budget, seed):
    """stratified subset. random sampling lost 2 of the 14 hindi classes at
    budget 100 (they have <20 examples each)"""
    if budget >= len(train):
        return train
    rng = np.random.default_rng(seed)
    quotas = class_quotas(train.label.value_counts().to_dict(), budget)
    parts = []
    for label in sorted(quotas):
        rows = train[train.label == label]
        idx = rng.choice(len(rows), size=quotas[label], replace=False)
        parts.append(rows.iloc[np.sort(idx)])
    return pd.concat(parts)
