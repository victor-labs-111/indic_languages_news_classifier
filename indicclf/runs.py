"""budgets, seeds and the sample files every model reads from"""
import json
from pathlib import Path

from .data import load_split, training_pool
from .sampling import sample_ids

LANGS = ["hi", "ta"]
BUDGETS = [100, 400, 1600, "full"]
SEEDS = [0, 1, 2]
RESULTS = Path("results")
SAMPLE_DIR = RESULTS / "samples"


def sample_path(lang, budget, seed):
    return SAMPLE_DIR / f"{lang}_b{budget}_s{seed}.txt"


def seeds_for(budget):
    return [0] if budget == "full" else SEEDS


def make_samples():
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    audits = []
    for lang in LANGS:
        pool, audit = training_pool(lang)
        audits.append(audit)
        for budget in BUDGETS:
            n = len(pool) if budget == "full" else budget
            for seed in seeds_for(budget):
                ids = sample_ids(pool, n, seed, lang)
                sample_path(lang, budget, seed).write_text("\n".join(ids) + "\n")
    (RESULTS / "data_audit.json").write_text(json.dumps(audits, indent=2))
    return audits


def read_sample(lang, budget, seed):
    return sample_path(lang, budget, seed).read_text().split()


def train_frame(lang, budget, seed):
    pool, _ = training_pool(lang)
    ids = read_sample(lang, budget, seed)
    return pool.set_index("id").loc[ids].reset_index(), ids


def test_frame(lang):
    return load_split(lang, "test")
